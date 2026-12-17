"""
Artifact-robustness stress test on the 1,000-image ISIC 2018 test split.

Three deterministic synthetic acquisition artifacts are overlaid on every test
image (identical images for every model, fixed RNG seeds):

    hair   : 6-12 dark curved hairs (polylines, hair-like Bezier curves)
    glare  : 2-5 soft specular highlights + small bright spots
    bubble : 4-10 gel bubbles (bright rim, translucent centre)
    all    : hair + glare + bubble at once

No retraining and no test-time augmentation: single-scale inference exactly as
in the main tables, so differences to the clean test set isolate robustness.

    python tools/robust_eval.py --out paper/robustness.md \
        --models wmsnet_full,ablate_no_wfe,ablate_no_msdc,ablate_no_lca,\
ablate_no_bnd,ablate_all_off,unet,unetpp,deeplabv3plus,fpn
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import cv2
import torch
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from metrics import dice_score, iou_score
from train import build_model

HEAVY = ["wmsnet_full", "ablate_no_wfe", "ablate_no_msdc", "ablate_no_lca",
         "ablate_no_bnd", "ablate_all_off"]
LABELS = {
    "wmsnet_full": "Ours (full)",
    "ablate_no_wfe": "w/o WFE",
    "ablate_no_msdc": "w/o MSDC",
    "ablate_no_lca": "w/o LCA",
    "ablate_no_bnd": "w/o Boundary",
    "ablate_all_off": "Baseline (all off)",
    "unet": "U-Net",
    "unetpp": "U-Net++",
    "deeplabv3plus": "DeepLabV3+",
    "fpn": "FPN",
    "pspnet": "PSPNet",
}


# --------------------------------------------------------------------------- #
# Synthetic artifacts
# --------------------------------------------------------------------------- #
def _hair(rgb, rng):
    h, w = rgb.shape[:2]
    n = int(rng.integers(6, 13))
    out = rgb.copy()
    for _ in range(n):
        # half of the hairs start near the image border, half anywhere
        if rng.random() < 0.5:
            side = int(rng.integers(0, 4))
            if side == 0:
                p0 = (0, int(rng.integers(0, w)))
            elif side == 1:
                p0 = (h - 1, int(rng.integers(0, w)))
            elif side == 2:
                p0 = (int(rng.integers(0, h)), 0)
            else:
                p0 = (int(rng.integers(0, h)), w - 1)
        else:
            p0 = (int(rng.integers(0, h)), int(rng.integers(0, w)))
        length = rng.uniform(60, 200)
        ang = rng.uniform(0, 2 * np.pi)
        p2 = (int(np.clip(p0[0] + length * np.sin(ang), 0, h - 1)),
              int(np.clip(p0[1] + length * np.cos(ang), 0, w - 1)))
        # control point bent perpendicular to the chord
        mx, my = (p0[0] + p2[0]) / 2, (p0[1] + p2[1]) / 2
        bend = rng.uniform(-0.35, 0.35) * length
        p1 = (int(np.clip(mx - bend * np.cos(ang), 0, h - 1)),
              int(np.clip(my + bend * np.sin(ang), 0, w - 1)))
        ts = np.linspace(0, 1, 24)[:, None]
        pts = ((1 - ts) ** 2 * np.array(p0) + 2 * (1 - ts) * ts * np.array(p1)
               + ts ** 2 * np.array(p2)).astype(np.int32)
        val = int(rng.integers(15, 65))
        color = (int(val + rng.integers(0, 25)), int(val * 0.8), int(val * 0.6))
        cv2.polylines(out, [pts], False, color, int(rng.integers(2, 6)), cv2.LINE_AA)
    return out


def _glare(rgb, rng):
    h, w = rgb.shape[:2]
    out = rgb.astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    n_blobs = int(rng.integers(2, 6))
    for _ in range(n_blobs):
        cy, cx = rng.integers(0, h), rng.integers(0, w)
        sx = rng.uniform(12, 45)
        sy = sx * rng.uniform(0.6, 1.4)
        a = rng.uniform(0.45, 0.8)
        g = np.exp(-(((yy - cy) / sy) ** 2 + ((xx - cx) / sx) ** 2) / 2.0)
        alpha = (a * g)[..., None]
        out = out * (1 - alpha) + 255.0 * alpha
    # tiny saturating specular spots
    for _ in range(int(rng.integers(3, 8))):
        cy, cx = rng.integers(0, h), rng.integers(0, w)
        r = rng.uniform(2, 6)
        y0, y1 = max(0, cy - 8), min(h, cy + 9)
        x0, x1 = max(0, cx - 8), min(w, cx + 9)
        gy, gx = np.mgrid[y0:y1, x0:x1]
        g = np.exp(-(((gy - cy) ** 2 + (gx - cx) ** 2) / (2 * r * r)))
        alpha = (0.7 * g)[..., None]
        out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1 - alpha) + 255.0 * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def _bubble(rgb, rng):
    h, w = rgb.shape[:2]
    out = rgb.copy()
    n = int(rng.integers(4, 11))
    for _ in range(n):
        cy, cx = rng.integers(0, h), rng.integers(0, w)
        r = int(rng.integers(7, 24))
        # translucent lighter interior
        overlay = out.copy()
        cv2.circle(overlay, (cx, cy), r, (235, 225, 200), -1, cv2.LINE_AA)
        out = cv2.addWeighted(overlay, 0.28, out, 0.72, 0)
        # bright double rim
        cv2.circle(out, (cx, cy), r, (250, 245, 220), 2, cv2.LINE_AA)
        cv2.circle(out, (cx, cy), max(2, r - 2), (235, 230, 210), 1, cv2.LINE_AA)
        # small highlight arc
        cv2.ellipse(out, (cx - r // 3, cy - r // 3), (max(2, r // 3), max(1, r // 4)),
                    30, 0, 150, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def apply_artifact(imgs, kind, seed=2026):
    """imgs: (N,H,W,3) uint8 -> perturbed copy (deterministic)."""
    out = imgs.copy()
    if kind == "clean":
        return out
    for i in range(len(imgs)):
        rng = np.random.default_rng(seed + i * 97 + {"hair": 1, "glare": 2, "bubble": 3,
                                                     "all": 4}[kind] * 100003)
        im = imgs[i]
        if kind == "all":
            im = _hair(im, rng)
            im = _glare(im, rng)
            im = _bubble(im, rng)
        elif kind == "hair":
            im = _hair(im, rng)
        elif kind == "glare":
            im = _glare(im, rng)
        elif kind == "bubble":
            im = _bubble(im, rng)
        out[i] = im
    return out


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def hd95_batch(pred, target):
    p = (pred > 0.5).astype(np.uint8)
    t = (target > 0.5).astype(np.uint8)
    vals = []
    for a, b in zip(p, t):
        if a.sum() == 0 or b.sum() == 0:
            continue
        dt_a = distance_transform_edt(1 - a)
        dt_b = distance_transform_edt(1 - b)
        d1 = np.sort(dt_b[a.astype(bool)])
        d2 = np.sort(dt_a[b.astype(bool)])
        h1 = d1[min(int(0.95 * len(d1)), len(d1) - 1)]
        h2 = d2[min(int(0.95 * len(d2)), len(d2) - 1)]
        vals.append(max(h1, h2))
    return float(np.mean(vals)) if vals else float("nan")


@torch.no_grad()
def evaluate_model(model, imgs, masks, device, batch=16):
    model.eval()
    n = len(imgs)
    dices, ious, hds = [], [], []
    for s in range(0, n, batch):
        x = torch.from_numpy(imgs[s:s + batch]).permute(0, 3, 1, 2).float().div_(255.0).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(x)
        if isinstance(out, tuple):
            out = out[0]
        pred = (torch.sigmoid(out).float() > 0.5)
        y = torch.from_numpy(masks[s:s + batch]).float()[:, None].to(device)
        dices.append(dice_score(pred.float(), y))
        ious.append(iou_score(pred.float(), y))
        hds.append(hd95_batch(pred[:, 0].cpu().numpy(), y[:, 0].cpu().numpy()))
    return float(np.mean(dices)), float(np.mean(ious)), float(np.nanmean(hds))


def load_model(name, device):
    from argparse import Namespace
    args = Namespace(backbone="resnet34", pretrained=False,
                     no_wfe=False, no_msdc=False, no_lca=False, deep_sup=False)
    m = build_model(name, args).to(device)
    ckpt = os.path.join("outputs", name, "best.pth")
    sd = torch.load(ckpt, map_location=device)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    m.load_state_dict(sd)
    return m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(HEAVY + ["unet", "unetpp", "deeplabv3plus", "fpn"]))
    ap.add_argument("--conds", default="clean,hair,glare,bubble,all")
    ap.add_argument("--out", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--cache_dir", default="cache")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    conds = [c.strip() for c in args.conds.split(",") if c.strip()]

    z = np.load(os.path.join(args.cache_dir, "test.npz"))
    base_imgs = z["images"]
    masks = (z["masks"] > 0).astype(np.uint8)
    if masks.ndim == 4:
        masks = masks[:, 0]
    print(f"[robust] {len(base_imgs)} test images, conds={conds}")

    t0 = time.time()
    cond_data = {}
    for c in conds:
        cond_data[c] = base_imgs if c == "clean" else apply_artifact(base_imgs, c)
    print(f"[robust] generated perturbed sets in {time.time() - t0:.1f}s")

    res = {}
    for name in models:
        model = load_model(name, device)
        res[name] = {}
        for c in conds:
            d, i, h = evaluate_model(model, cond_data[c], masks, device)
            res[name][c] = {"Dice": round(d, 4), "IoU": round(i, 4), "HD95": round(h, 2)}
            print(f"[robust] {name:16s} {c:7s} Dice={d:.4f} IoU={i:.4f} HD95={h:.2f}", flush=True)
        del model
        torch.cuda.empty_cache()

    lines = ["## Artifact robustness (single-scale, deterministic synthetic artifacts)", ""]
    lines.append("| Method | " + " | ".join(f"{c} Dice" for c in conds) + " | "
                 + " | ".join(f"{c} HD95" for c in conds) + " |")
    lines.append("|---|" + "---:|" * (2 * len(conds)))
    for name in models:
        r = res[name]
        lines.append(f"| {LABELS.get(name, name)} | "
                     + " | ".join(f"{r[c]['Dice']:.4f}" for c in conds) + " | "
                     + " | ".join(f"{r[c]['HD95']:.2f}" for c in conds) + " |")
    # relative Dice drop vs clean
    if "clean" in conds:
        lines += ["", "### Dice degradation relative to clean (percentage points)", "",
                  "| Method | " + " | ".join(f"Δ {c}" for c in conds if c != "clean")
                  + " | mean | worst |", "|---|" + "---:|" * (len(conds)) ]
        for name in models:
            r = res[name]
            drops = [100.0 * (r["clean"]["Dice"] - r[c]["Dice"]) for c in conds if c != "clean"]
            lines.append(f"| {LABELS.get(name, name)} | "
                         + " | ".join(f"{x:+.2f}" for x in drops)
                         + f" | {np.mean(drops):+.2f} | {np.max(drops):+.2f} |")
    txt = "\n".join(lines) + "\n"
    print(txt)
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            f.write(txt)
        print("wrote", args.out)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
