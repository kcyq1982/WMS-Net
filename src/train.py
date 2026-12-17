"""
Train WMS-Net and the comparison baselines.

Usage:
    python src/train.py --model wmsnet_full --data_root data/ISIC2018 \
        --cache_dir cache --backbone resnet34 --pretrained --aug strong \
        --epochs 100 --batch 16 --amp bf16 --out outputs/wmsnet_full

Ablation switches: --no_wfe --no_msdc --no_lca ; loss --loss dice_bce removes boundary.
Smoke mode: --smoke runs 5 epochs x 20 batches; expect val_dice > 0.6.
"""

import os
import sys
import csv
import copy
import time
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from dataset import get_loader
from metrics import AverageMeter, dice_score, iou_score
from layers import BoundaryLoss


MODEL_NAMES_OFF = {"no_wfe": False, "no_msdc": False, "no_lca": False}
# Deep-supervision auxiliary-loss weights for the 1/16, 1/8 and 1/4 decoder outputs.
AUX_WEIGHTS = (0.4, 0.3, 0.2)


def build_model(name, args):
    if name.startswith("wmsnet") or name.startswith("ablate") or name == "baseline_unet":
        from wmsnet import WMSNet
        no_wfe = "no_wfe" in name or getattr(args, "no_wfe", False)
        no_msdc = "no_msdc" in name or getattr(args, "no_msdc", False)
        no_lca = "no_lca" in name or getattr(args, "no_lca", False)
        # ablate_all_off -> everything off
        if name == "ablate_all_off":
            no_wfe = no_msdc = no_lca = True
        return WMSNet(
            in_channels=3, out_channels=1, backbone=getattr(args, "backbone", "resnet18"),
            pretrained=getattr(args, "pretrained", False),
            use_wfe=not no_wfe, use_msdc=not no_msdc, use_lca=not no_lca,
            deep_sup=getattr(args, "deep_sup", False),
            wfe_stem=getattr(args, "wfe_stem", False),
        )
    else:
        from baselines import build_model as build_baseline
        return build_baseline(name, pretrained=getattr(args, "pretrained", False))


class SegLoss(nn.Module):
    def __init__(self, use_boundary=True, lam=0.5):
        super().__init__()
        self.use_boundary = use_boundary
        self.lam = lam
        self.boundary = BoundaryLoss()

    def forward(self, logits, target):
        p = torch.sigmoid(logits)
        inter = (p * target).sum(dim=(2, 3))
        denom = p.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
        dice = 1 - ((2 * inter + 1) / (denom + 1)).mean()
        bce = F.binary_cross_entropy_with_logits(logits, target)
        loss = dice + bce
        if self.use_boundary:
            loss = loss + self.lam * self.boundary(p, target)
        return loss


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, opt, scaler, criterion, device, amp_dtype, smoke=False, ema=None, ema_decay=0.999):
    model.train()
    t0 = time.time()
    # Accumulate the loss on the device and call .item() only once per epoch:
    # a per-step .item() forces a device sync and stops CPU/GPU overlap.
    run_sum = torch.zeros((), device=device, dtype=torch.float32)
    n = 0
    for i, (x, y) in enumerate(loader):
        if smoke and i >= 20:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype is not None)):
            out = model(x)
            if isinstance(out, tuple):          # deep supervision: (logits, aux list)
                out, aux = out
                loss = criterion(out, y)
                for w, a in zip(AUX_WEIGHTS, aux):
                    ya = F.interpolate(y, size=a.shape[-2:], mode="nearest")
                    loss = loss + w * criterion(a, ya)
            else:
                loss = criterion(out, y)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()
        if ema is not None:
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), model.parameters()):
                    pe.mul_(ema_decay).add_(p.detach(), alpha=1.0 - ema_decay)
                for be, b in zip(ema.buffers(), model.buffers()):
                    be.copy_(b)
        run_sum += loss.detach().float() * x.size(0)
        n += x.size(0)
    avg = (run_sum / max(n, 1)).item()
    return avg, time.time() - t0


@torch.no_grad()
def evaluate(model, loader, device, amp_dtype):
    model.eval()
    dice_m, iou_m = AverageMeter(), AverageMeter()
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype is not None)):
            out = model(x)
        if isinstance(out, tuple):
            out = out[0]
        p = torch.sigmoid(out)
        pred = (p > 0.5).float()
        dice_m.update(dice_score(pred, y), x.size(0))
        iou_m.update(iou_score(pred, y), x.size(0))
    return dice_m.avg, iou_m.avg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="wmsnet_full")
    ap.add_argument("--data_root", default="data/ISIC2018")
    ap.add_argument("--cache_dir", default=None)
    ap.add_argument("--out", default="outputs/wmsnet_full")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--backbone", default="resnet18")
    ap.add_argument("--pretrained", action="store_true",
                    help="initialise the encoder with ImageNet weights (same flag for every model)")
    ap.add_argument("--deep_sup", action="store_true",
                    help="add auxiliary losses on the 1/16, 1/8 and 1/4 decoder outputs")
    ap.add_argument("--wfe_stem", action="store_true",
                    help="apply WFE also to the 1/2-resolution stem skip")
    ap.add_argument("--aug", default="basic", choices=["basic", "strong"],
                    help="basic: flips+rot90 | strong: + scale-crop/rotation/colour jitter/blur/noise")
    ap.add_argument("--loss", default="dice_bce_boundary", choices=["dice_bce_boundary", "dice_bce"])
    ap.add_argument("--bnd_lam", type=float, default=0.5, help="weight of the boundary term")
    ap.add_argument("--ema", action="store_true", help="evaluate/save an EMA of the weights (decay 0.999)")
    ap.add_argument("--ema_decay", type=float, default=0.999)
    ap.add_argument("--amp", default="bf16", choices=["bf16", "fp16", "none"])
    ap.add_argument("--no_wfe", action="store_true")
    ap.add_argument("--no_msdc", action="store_true")
    ap.add_argument("--no_lca", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    seed_everything(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}[args.amp]
    if device.type == "cpu":
        amp_dtype = None
    print(f"[info] device={device} amp={args.amp} model={args.model}")

    train_loader = get_loader(args.data_root, "train", args.batch, args.size,
                              args.cache_dir, args.aug, args.workers)
    val_loader = get_loader(args.data_root, "val", args.batch, args.size,
                            args.cache_dir, False, args.workers)
    print(f"[info] train={len(train_loader.dataset)} val={len(val_loader.dataset)}")

    model = build_model(args.model, args).to(device)
    ema_model = copy.deepcopy(model).eval() if args.ema else None
    n = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"[info] params={n:.2f}M")

    criterion = SegLoss(use_boundary=(args.loss == "dice_bce_boundary"), lam=getattr(args, "bnd_lam", 0.5))
    opt = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler() if (amp_dtype == torch.float16) else None

    epochs = 5 if args.smoke else args.epochs
    best = 0.0
    log_path = os.path.join(args.out, "log.csv")
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_dice", "val_iou", "lr", "seconds"])

        d0, i0 = evaluate(ema_model if ema_model is not None else model, val_loader, device, amp_dtype)
        print(f"[epoch 0] init val_dice={d0:.4f} val_iou={i0:.4f} (expect ~0.0-0.1)")

        for ep in range(1, epochs + 1):
            loss, sec = train_one_epoch(model, train_loader, opt, scaler, criterion,
                                        device, amp_dtype, args.smoke,
                                        ema=ema_model, ema_decay=args.ema_decay)
            sched.step()
            eval_model = ema_model if ema_model is not None else model
            dice, iou = evaluate(eval_model, val_loader, device, amp_dtype)
            writer.writerow([ep, f"{loss:.5f}", f"{dice:.5f}", f"{iou:.5f}",
                             f"{opt.param_groups[0]['lr']:.2e}", f"{sec:.1f}"])
            f.flush()
            print(f"[epoch {ep:3d}/{epochs}] loss={loss:.4f} dice={dice:.4f} iou={iou:.4f} {sec:.0f}s")
            if dice > best:
                best = dice
                torch.save(eval_model.state_dict(), os.path.join(args.out, "best.pth"))

    print(f"[done] best_val_dice={best:.5f} log={log_path}")
    if args.smoke:
        print(f"[smoke] {'PASS' if best > 0.6 else 'CHECK: val_dice<=0.6, verify mask paths/channels'}")


if __name__ == "__main__":
    main()
