"""Evaluate trained checkpoints on an external dataset (PH2 / ISIC 2017 test).

The external dataset must follow the standard layout:
    <data_root>/<split>/images/*.jpg|bmp
    <data_root>/<split>/masks/*.bmp|png
and is resized to 512x512 exactly like the ISIC 2018 test split, so numbers are
comparable with the internal test table. All models use seed-42 checkpoints.

Example:
    python tools/eval_external.py --data_root data/PH2 --cache_dir cache/PH2 \
        --split test --out paper/external_ph2.md --json paper/external_ph2.json
"""
import os
import sys
import json
import argparse
from types import SimpleNamespace
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from dataset import get_loader, build_cache
from metrics import dice_score, iou_score, hd95
from train import build_model


DEFAULT_MODELS = [
    ("wmsnet_full", "WMS-Net (Ours)"),
    ("unet", "U-Net"),
    ("unetpp", "U-Net++"),
    ("manet", "MAnet"),
    ("deeplabv3plus", "DeepLabV3+"),
    ("fpn", "FPN"),
    ("pspnet", "PSPNet"),
    ("cmunext", "CMUNeXt"),
    ("transunet", "TransUNet"),
]


def build_args(model_name, backbone="resnet34"):
    a = SimpleNamespace(
        backbone=backbone, pretrained=False, no_wfe=False, no_msdc=False,
        no_lca=False, deep_sup=False, wfe_stem=False, ema=False,
    )
    return a


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--data_tag", default=None, help="name used in json/table (default: basename of data_root)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", default=None)
    ap.add_argument("--ckpt_root", default="outputs")
    ap.add_argument("--models", default=None,
                    help='comma list of run:Display or run (default: 9 main models)')
    ap.add_argument("--backbone", default="resnet34")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--tta_scales", default="0.75,1.0,1.25")
    ap.add_argument("--save_preds", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = args.data_tag or os.path.basename(os.path.normpath(args.data_root))

    # Build the 512x512 NPZ cache for the external split (same loader as internal test)
    cache_file = os.path.join(args.cache_dir, f"{args.split}.npz")
    if not os.path.exists(cache_file):
        os.makedirs(args.cache_dir, exist_ok=True)
        build_cache(args.data_root, args.cache_dir, size=args.size, splits=(args.split,))
    loader = get_loader(args.data_root, args.split, args.batch, args.size,
                        args.cache_dir, augment=False, num_workers=args.workers)
    n = len(loader.dataset)
    print(f"[external] data={tag} split={args.split} n={n}", flush=True)

    # Ground truth masks at 512x512 (from the cache) for per-image metrics
    z = np.load(cache_file)
    gts = (z["masks"] > 0).astype(np.uint8)

    if args.models:
        models = []
        for item in args.models.split(","):
            if ":" in item:
                r, dsp = item.split(":", 1)
            else:
                r, dsp = item, item
            models.append((r, dsp))
    else:
        models = DEFAULT_MODELS

    scales = [float(t) for t in args.tta_scales.split(",")] if args.tta else [1.0]

    def predict_with_tta(model, x_dev):
        if not args.tta:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(x_dev)
            if isinstance(out, (tuple, list)):
                out = out[0]
            return torch.sigmoid(out).float().cpu()
        acc = None
        for sc in scales:
            xs = x_dev if sc == 1.0 else torch.nn.functional.interpolate(
                x_dev, scale_factor=sc, mode="bilinear", align_corners=False)
            for flip_h in (False, True):
                for flip_v in (False, True):
                    v = xs
                    if flip_h:
                        v = torch.flip(v, dims=[3])
                    if flip_v:
                        v = torch.flip(v, dims=[2])
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        o = model(v)
                        if isinstance(o, (tuple, list)):
                            o = o[0]
                        p = torch.sigmoid(o.float())
                    if flip_h:
                        p = torch.flip(p, dims=[3])
                    if flip_v:
                        p = torch.flip(p, dims=[2])
                    if sc != 1.0:
                        p = torch.nn.functional.interpolate(
                            p, size=x_dev.shape[-2:], mode="bilinear", align_corners=False)
                    acc = p if acc is None else acc + p
        return (acc / (4 * len(scales))).cpu()

    results = {}
    order = []
    for run, disp in models:
        ckpt = os.path.join(args.ckpt_root, run, "best.pth")
        if not os.path.exists(ckpt):
            print(f"[skip] {run}: no {ckpt}", flush=True)
            continue
        model = build_model(run, build_args(run, args.backbone)).to(device)
        state = torch.load(ckpt, map_location=device)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state)
        model.eval()

        preds = np.zeros((n, args.size, args.size), dtype=bool)
        idx = 0
        for x, y in loader:
            x_dev = x.to(device, non_blocking=True)
            prob = predict_with_tta(model, x_dev)
            pred = (prob > 0.5).numpy()[:, 0]
            b = pred.shape[0]
            preds[idx:idx + b] = pred
            idx += b
        # Per-image metrics
        dcs = np.zeros(n)
        ious = np.zeros(n)
        hds = np.zeros(n)
        for i in range(n):
            p = preds[i].astype(np.uint8)
            g = gts[i]
            inter = float((p & g).sum())
            sp = float(p.sum())
            sg = float(g.sum())
            dcs[i] = (2 * inter + 1.0) / (sp + sg + 1.0)
            ious[i] = (inter + 1.0) / (sp + sg - inter + 1.0)
            hds[i] = hd95(p[None], g[None])
        # hd95 on a single image uses the same definition as metrics.hd95
        results[run] = {
            "display": disp,
            "dice": float(dcs.mean()),
            "dice_std": float(dcs.std(ddof=1)),
            "iou": float(ious.mean()),
            "hd95": float(np.nanmean(hds)),
            "n": n,
            "per_image_dice": dcs.tolist(),
            "per_image_iou": ious.tolist(),
            "per_image_hd95": hds.tolist(),
        }
        order.append(run)
        print(f"[{tag}] {disp:22s} Dice={dcs.mean():.4f}±{dcs.std(ddof=1):.4f} "
              f"IoU={ious.mean():.4f} HD95={np.nanmean(hds):.2f}", flush=True)
        if args.save_preds:
            pdir = os.path.join(args.ckpt_root, run, f"test_preds_{tag}")
            os.makedirs(pdir, exist_ok=True)
            for i in range(n):
                Image.fromarray((preds[i] * 255).astype(np.uint8)).save(
                    os.path.join(pdir, f"pred_{i:05d}.png"))

    # Markdown table
    lines = []
    lines.append(f"External evaluation: **{tag}** ({n} images, 512×512, seed-42 checkpoints)\n")
    if args.tta:
        lines.append("Protocol: 12-view TTA (scales " + args.tta_scales + ", identity/hflip/vflip/rot180).\n")
    else:
        lines.append("Protocol: single-scale inference, threshold 0.5.\n")
    lines.append("| Method | Dice (%) | Dice std | IoU (%) | HD95 (px) |")
    lines.append("|---|---:|---:|---:|---:|")
    for run in order:
        r = results[run]
        lines.append(f"| {r['display']} | {100*r['dice']:.2f} | {100*r['dice_std']:.2f} | "
                     f"{100*r['iou']:.2f} | {r['hd95']:.2f} |")
    md = "\n".join(lines) + "\n"
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"data_tag": tag, "n": n, "tta": bool(args.tta),
                       "tta_scales": args.tta_scales, "models": results}, f)
    print(f"[external] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
