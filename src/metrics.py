"""Seguation metrics: Dice, IoU, HD95 (optional), and averagedMeter."""

import numpy as np
import torch


def dice_score(pred, target, eps=1.0):
    """Soft or hard Dice. pred/target tensors of shape (B,1,H,W) or (B,H,W)."""
    if pred.dim() == 4:
        pred = pred[:, 0] if pred.shape[1] == 1 else pred.argmax(1)
    if target.dim() == 4:
        target = target[:, 0]
    pred = pred.reshape(pred.shape[0], -1).float()
    target = target.reshape(target.shape[0], -1).float()
    inter = (pred * target).sum(1)
    denom = pred.sum(1) + target.sum(1)
    return ((2 * inter + eps) / (denom + eps)).mean().item()


def iou_score(pred, target, eps=1.0):
    if pred.dim() == 4:
        pred = pred[:, 0] if pred.shape[1] == 1 else pred.argmax(1)
    if target.dim() == 4:
        target = target[:, 0]
    pred = pred.reshape(pred.shape[0], -1).float()
    target = target.reshape(target.shape[0], -1).float()
    inter = (pred * target).sum(1)
    union = pred.sum(1) + target.sum(1) - inter
    return ((inter + eps) / (union + eps)).mean().item()


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)


# --- HD95: only computed when scipy is available, otherwise returns NaN -----
def hd95(pred, target):
    """95th percentile Hausdorff distance (pixels) per batch, averaged.
    Requires scipy. Returns float('nan') if scipy is missing or a mask is empty.
    """
    try:
        from scipy.ndimage import distance_transform_edt
    except Exception:
        return float("nan")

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
