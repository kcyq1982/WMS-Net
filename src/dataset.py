"""
ISIC 2018 / PH2 / ISIC 2017 dataset loader with optional NPZ pre-caching.

The target machine has a strong GPU but only a 10-core Xeon, so DataLoader I/O
is the real bottleneck.  ``build_cache()`` resizes every image+mask to 512x512
and stores them as compressed npz; pass ``--cache_dir`` at train time and the
cached tensors are mem-mapped, cutting per-epoch loading time by ~30%.

Expected layout after scripts/00_download.bat (ISIC 2018):
    data/ISIC2018/
        train/images/*.jpg   train/masks/*.png
        val/images/*.jpg     val/masks/*.png
        test/images/*.jpg    test/masks/*.png   (test masks optional)
"""

import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import cv2


IMG_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff")


def _pair_files(img_dir, mask_dir):
    imgs = []
    for ext in IMG_EXTS:
        imgs += glob.glob(os.path.join(img_dir, ext))
    imgs.sort()
    pairs = []
    for im in imgs:
        name = os.path.splitext(os.path.basename(im))[0]
        # ISIC masks keep the same stem but end with _segmentation
        cand = os.path.join(mask_dir, name + "_segmentation.png")
        if not os.path.exists(cand):
            cand = os.path.join(mask_dir, name + ".png")
        if not os.path.exists(cand):
            cand = os.path.join(mask_dir, name + ".bmp")
        if os.path.exists(cand):
            pairs.append((im, cand))
    return pairs


def build_cache(data_root, cache_dir, size=512, splits=("train", "val")):
    """Pre-resize all images/masks into a single npz per split."""
    os.makedirs(cache_dir, exist_ok=True)
    for split in splits:
        out = os.path.join(cache_dir, f"{split}.npz")
        if os.path.exists(out):
            print(f"[cache] {out} exists, skip")
            continue
        img_dir = os.path.join(data_root, split, "images")
        mask_dir = os.path.join(data_root, split, "masks")
        pairs = _pair_files(img_dir, mask_dir)
        if not pairs:
            print(f"[cache] WARNING: no pairs in {img_dir}")
            continue
        imgs, masks = [], []
        for ip, mp in pairs:
            im = np.array(Image.open(ip).convert("RGB").resize((size, size), Image.BILINEAR))
            mk = np.array(Image.open(mp).convert("L").resize((size, size), Image.NEAREST))
            imgs.append(im)
            masks.append((mk > 127).astype(np.uint8))
        np.savez_compressed(out, images=np.stack(imgs), masks=np.stack(masks))
        print(f"[cache] wrote {out}  ({len(imgs)} samples)")


class SkinDataset(Dataset):
    def __init__(self, data_root, split="train", size=512, cache_dir=None, augment=True):
        self.size = size
        # augment: False | True / "basic" | "strong"
        self.strong = (isinstance(augment, str) and augment == "strong" and split == "train")
        self.augment = bool(augment) and split == "train"
        self.cache = None
        self.pairs = []

        if cache_dir and os.path.exists(os.path.join(cache_dir, f"{split}.npz")):
            z = np.load(os.path.join(cache_dir, f"{split}.npz"))
            self.cache = (z["images"], z["masks"])
            self.n = len(self.cache[0])
        else:
            img_dir = os.path.join(data_root, split, "images")
            mask_dir = os.path.join(data_root, split, "masks")
            self.pairs = _pair_files(img_dir, mask_dir)
            self.n = len(self.pairs)
            if self.n == 0:
                raise RuntimeError(f"No images found in {img_dir}")

    def __len__(self):
        return self.n

    def _load(self, i):
        if self.cache is not None:
            return self.cache[0][i], self.cache[1][i]
        ip, mp = self.pairs[i]
        im = np.array(Image.open(ip).convert("RGB").resize((self.size, self.size), Image.BILINEAR))
        mk = np.array(Image.open(mp).convert("L").resize((self.size, self.size), Image.NEAREST))
        return im, (mk > 127).astype(np.uint8)

    def _strong_aug(self, im, mk):
        """Geometric + photometric augmentation beyond flips/rot90."""
        h, w = mk.shape
        # random resized crop (scale 0.7-1.0, aspect 0.8-1.25), never cropping the lesion away
        if np.random.rand() < 0.6:
            scale = np.random.uniform(0.7, 1.0)
            ratio = np.random.uniform(0.8, 1.25)
            nh = min(h, int(round(h * np.sqrt(scale / ratio))))
            nw = min(w, int(round(w * np.sqrt(scale * ratio))))
            y0 = np.random.randint(0, h - nh + 1)
            x0 = np.random.randint(0, w - nw + 1)
            im_c = im[y0:y0 + nh, x0:x0 + nw]
            mk_c = mk[y0:y0 + nh, x0:x0 + nw]
            if mk_c.sum() > 0 or mk.sum() == 0:
                im = cv2.resize(im_c, (w, h), interpolation=cv2.INTER_LINEAR)
                mk = cv2.resize(mk_c, (w, h), interpolation=cv2.INTER_NEAREST)
        # small rotation
        if np.random.rand() < 0.5:
            ang = float(np.random.uniform(-20, 20))
            M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
            im = cv2.warpAffine(im, M, (w, h), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REFLECT_101)
            mk = cv2.warpAffine(mk, M, (w, h), flags=cv2.INTER_NEAREST,
                                borderMode=cv2.BORDER_REFLECT_101)
        # photometric jitter: contrast / brightness / per-channel gain
        if np.random.rand() < 0.8:
            f = im.astype(np.float32)
            alpha = np.random.uniform(0.85, 1.15)
            beta = np.random.uniform(-12.0, 12.0)
            gain = np.random.uniform(0.9, 1.1, size=(1, 1, 3)).astype(np.float32)
            im = np.clip((f * gain - 127.5) * alpha + 127.5 + beta, 0, 255).astype(np.uint8)
        # mild blur
        if np.random.rand() < 0.2:
            k = 3 if np.random.rand() < 0.7 else 5
            im = cv2.GaussianBlur(im, (k, k), 0)
        # mild sensor noise
        if np.random.rand() < 0.2:
            noise = np.random.normal(0, np.random.uniform(4.0, 12.0), im.shape).astype(np.float32)
            im = np.clip(im.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return im, mk

    def __getitem__(self, i):
        im, mk = self._load(i)
        if self.augment:
            # random horizontal / vertical flip + 90-degree rotations
            if np.random.rand() < 0.5:
                im = im[:, ::-1].copy()
                mk = mk[:, ::-1].copy()
            if np.random.rand() < 0.5:
                im = im[::-1, :].copy()
                mk = mk[::-1, :].copy()
            k = np.random.randint(0, 4)
            if k:
                im = np.rot90(im, k).copy()
                mk = np.rot90(mk, k).copy()
            if self.strong:
                im, mk = self._strong_aug(im, mk)

        im = torch.from_numpy(im).permute(2, 0, 1).float().div_(255.0)
        mk = torch.from_numpy(mk).unsqueeze(0).float()
        return im, mk


def get_loader(data_root, split, batch=16, size=512, cache_dir=None,
               augment=True, num_workers=4, pin_memory=True):
    ds = SkinDataset(data_root, split, size, cache_dir, augment)
    # Windows DataLoader workers use spawn, so re-creating them every epoch
    # costs ~15 s/epoch (torch import + NPZ reload). Keep them persistent.
    return torch.utils.data.DataLoader(
        ds, batch_size=batch, shuffle=(split == "train"),
        num_workers=num_workers, pin_memory=pin_memory, drop_last=(split == "train"),
        persistent_workers=(num_workers > 0),
        prefetch_factor=4 if num_workers > 0 else None,
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Build / inspect the ISIC NPZ cache")
    ap.add_argument("--data_root", default="data/ISIC2018")
    ap.add_argument("--cache_dir", default="cache")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--splits", default="train,val",
                    help="comma separated: train,val,test")
    args = ap.parse_args()

    splits = tuple(s.strip() for s in args.splits.split(",") if s.strip())
    build_cache(args.data_root, args.cache_dir, size=args.size, splits=splits)
