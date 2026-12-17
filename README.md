# WMS-Net

Code for *WMS-Net: A Wavelet-Guided Multi-Scale Lightweight Network with External
Validation for Dermoscopic Skin Lesion Segmentation* (Teng Wen, Diagnostics,
under review).

WMS-Net is a U-shaped segmentation network for dermoscopic images. It uses a
ResNet-34 encoder and adds three modules: a Haar wavelet feature enhancement
block (WFE) after encoder stages 2-4, a multi-scale dilated context block (MSDC)
at the bottleneck, and a lightweight channel-spatial attention gate (LCA) on
each decoder skip. Training uses a composite Dice, BCE and 0.5 x boundary loss.

## Files

```
src/wmsnet.py         model definition (WMS-Net)
src/layers.py         WFE, MSDC, LCA, BoundaryLoss
src/train.py          training, 100 epochs by default
src/dataset.py        dataset loader and optional NPZ cache
src/metrics.py        Dice, IoU, HD95
src/baselines.py      comparison models (U-Net, U-Net++, FPN, ...)

tools/evaluate_test.py   evaluation on the ISIC 2018 test split, optional TTA
tools/eval_external.py   zero-shot evaluation on an external set (PH2)
tools/robust_eval.py     synthetic artifact stress test (hair, glare, bubble)
```

## Requirements

Python 3.10+ and one CUDA GPU. Install the dependencies with

```
pip install -r requirements.txt
```

The encoder weights are loaded from torchvision, so the first run needs network
access to download them.

## Data

The ISIC 2018 and PH2 images are not redistributed here; download them from
the sources below. The exact file lists and the per-image evaluation results
behind the reported numbers are included:

```
data/splits/isic2018_train.csv, isic2018_val.csv, isic2018_test.csv
data/splits/ph2_test.csv                the 200 PH2 test images
results/isic2018_test_per_image.csv     Dice, IoU and HD95 for each ISIC 2018 test image (WMS-Net, single scale)
results/ph2_per_image.csv               per-image Dice, IoU and HD95 for the ten models on PH2
results/leakage_isic2017_clean_ids.txt  71 ISIC 2017 test images that do not overlap the ISIC 2018 training set
```

Per-image metrics use the 512 x 512 masks at threshold 0.5. Averages in the
paper are taken over batches, so they can differ from the per-image means in
the last digit.

ISIC 2018 Task 1 (download from https://challenge.isic-archive.com/data/):

```
data/ISIC2018/
  train/images/*.jpg   train/masks/*_segmentation.png
  val/images/*.jpg     val/masks/*_segmentation.png
  test/images/*.jpg    test/masks/*.png
```

PH2 (https://www.fc.up.pt/addi/ph2%20database.html) uses the same layout with a
`test` split under `data/PH2/`.

Images and masks are resized to 512 x 512 at load time. Passing
`--cache_dir cache` stores the resized split as an NPZ file on first use and
reuses it afterwards.

## Training

```
python src/train.py --model wmsnet_full --data_root data/ISIC2018 --cache_dir cache \
    --out outputs/wmsnet_full --backbone resnet34 --pretrained --aug strong \
    --epochs 100 --batch 16 --amp bf16
```

The checkpoint is selected by validation Dice (`best.pth` in `--out`).
Ablation models share the same command line:

```
python src/train.py --model ablate_no_wfe ...        # or ablate_no_msdc, ablate_no_lca
python src/train.py --model ablate_no_bnd ... --loss dice_bce
python src/train.py --model ablate_all_off ...
```

## Evaluation

Single-scale evaluation on the ISIC 2018 test split:

```
python tools/evaluate_test.py --model wmsnet_full --ckpt outputs/wmsnet_full/best.pth \
    --data_root data/ISIC2018 --cache_dir cache --backbone resnet34 \
    --out outputs/wmsnet_full
```

Add `--tta --tta_scales 0.75,1.0,1.25 --tag _tta` for 12-view test-time
augmentation (three scales with horizontal and vertical flips).

Zero-shot evaluation on PH2 with a seed-42 checkpoint:

```
python tools/eval_external.py --data_root data/PH2 --cache_dir cache/PH2 \
    --split test --models wmsnet_full --out ph2.md --json ph2.json
```

The artifact stress test needs the cached test split (`cache/test.npz`):

```
python tools/robust_eval.py --models wmsnet_full --out robustness.md
```

## Results

Reported in the manuscript (ISIC 2018 test, 1,000 images; PH2, 200 images,
no retraining):

| Setting                  | Dice   | IoU    | HD95  |
|--------------------------|--------|--------|-------|
| ISIC 2018, single-scale  | 0.9010 | 0.8363 | 17.74 |
| ISIC 2018, 12-view TTA   | 0.9029 | 0.8393 | 16.70 |
| PH2, zero-shot           | 0.9359 | 0.8830 | 7.36  |

The model has 30.3M parameters. Three seeds give a test Dice of 0.8965 +/- 0.0040.

## Contact

Teng Wen, School of Information Engineering, Shaanxi University of International
Trade & Commerce, Xi'an, China. Email: 147937298@qq.com
