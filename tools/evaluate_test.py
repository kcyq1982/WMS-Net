"""
Evaluate a trained checkpoint on the test split and save predicted masks.

    python tools/evaluate_test.py --model wmsnet_full --ckpt outputs/wmsnet_full/best.pth \
        --data_root data/ISIC2018 --cache_dir cache --out outputs/wmsnet_full

Prints test Dice / IoU / HD95 and saves per-image predictions to
<out>/test_preds/*.png so tools/draw_figures.py can build the qualitative figure.
"""

import os
import sys
import argparse
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from dataset import get_loader
from metrics import dice_score, iou_score, hd95
from train import build_model


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="wmsnet_full")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--data_root", default="data/ISIC2018")
    ap.add_argument("--cache_dir", default=None)
    ap.add_argument("--out", default="outputs/wmsnet_full")
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--backbone", default="resnet18", choices=["resnet18", "resnet34"])
    ap.add_argument("--save_preds", action="store_true")
    ap.add_argument("--no_wfe", action="store_true")
    ap.add_argument("--no_msdc", action="store_true")
    ap.add_argument("--no_lca", action="store_true")
    ap.add_argument("--tta", action="store_true",
                    help="flip TTA (identity / hflip / vflip / rot180), averaged probabilities")
    ap.add_argument("--tta_scales", default="1.0",
                    help="comma list of input scales for TTA, e.g. 0.75,1.0,1.25")
    ap.add_argument("--tag", default="", help="suffix for metrics file, e.g. _tta -> test_metrics_tta.txt")
    ap.add_argument("--deep_sup", action="store_true", help="model was trained with deep supervision (aux heads)")
    ap.add_argument("--wfe_stem", action="store_true", help="model has WFE on the 1/2-resolution stem skip")
    args = ap.parse_args()

    ckpt = args.ckpt or os.path.join(args.out, "best.pth")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loader = get_loader(args.data_root, args.split, args.batch, args.size,
                        args.cache_dir, augment=False, num_workers=args.workers)

    model = build_model(args.model, args).to(device)
    state = torch.load(ckpt, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    model.eval()

    if args.save_preds:
        pred_dir = os.path.join(args.out, "test_preds")
        os.makedirs(pred_dir, exist_ok=True)

    scales = [float(t) for t in args.tta_scales.split(",")] if args.tta else [1.0]

    def predict(x_dev):
        if not args.tta:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(x_dev)
            if isinstance(out, tuple):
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
                        if isinstance(o, tuple):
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

    dice_all, iou_all, hd_all = [], [], []
    idx = 0
    for x, y in loader:
        x_dev = x.to(device, non_blocking=True)
        prob = predict(x_dev)
        pred = (prob > 0.5).float()
        y_cpu = y.float().cpu()

        dice_all.append(dice_score(pred, y_cpu))
        iou_all.append(iou_score(pred, y_cpu))
        hd_all.append(hd95(pred.numpy(), y_cpu.numpy()))

        if args.save_preds:
            for j in range(pred.shape[0]):
                mask = (pred[j, 0].numpy() * 255).astype(np.uint8)
                Image.fromarray(mask).save(os.path.join(pred_dir, f"pred_{idx:05d}.png"))
                idx += 1

    dice = float(np.mean(dice_all))
    iou = float(np.mean(iou_all))
    hd = float(np.nanmean(hd_all)) if len(hd_all) else float("nan")
    print(f"[test] model={args.model} n_batches={len(dice_all)}")
    print(f"[test] Dice={dice:.4f}  IoU={iou:.4f}  HD95={hd:.2f}")
    mpath = os.path.join(args.out, f"test_metrics{args.tag}.txt")
    with open(mpath, "w") as f:
        f.write(f"model={args.model}\nDice={dice:.4f}\nIoU={iou:.4f}\nHD95={hd:.2f}\n")
    print(f"[test] wrote {mpath}")


if __name__ == "__main__":
    main()
