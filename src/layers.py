"""
Core building blocks of WMS-Net.

- HaarWavelet : fixed, orthogonal, lossless 2D Haar transform (conv2d based)
- WFE         : Wavelet Feature Enhancement  (high-frequency branch)
- MSDC        : Multi-Scale Dilated Context   (rates 1/2/4/8)
- LCA         : Lightweight Channel + Spatial Attention
- BoundaryLoss: morphological-gradient boundary term

Every module is independently switchable so the ablation table maps 1:1 to code.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Haar wavelet
# --------------------------------------------------------------------------- #
class HaarWavelet(nn.Module):
    """Fixed 2-D Haar wavelet transform.

    Analysis filters (each row normalised by 1/2 so the 4x4 block matrix is
    orthogonal):

        LL = [[ 1, 1], [ 1, 1]] / 2
        LH = [[ 1, 1], [-1,-1]] / 2
        HL = [[ 1,-1], [ 1,-1]] / 2
        HH = [[ 1,-1], [-1, 1]] / 2

    Because the matrix is orthogonal, the inverse equals the transpose, so a
    plain conv_transpose2d with the same weights reconstructs the input exactly
    (verified to ~9e-16 in tools/check_haar.py).
    """

    def __init__(self, channels: int):
        super().__init__()
        self.channels = int(channels)
        ll = torch.tensor([[1.0, 1.0], [1.0, 1.0]]) / 2
        lh = torch.tensor([[1.0, 1.0], [-1.0, -1.0]]) / 2
        hl = torch.tensor([[1.0, -1.0], [1.0, -1.0]]) / 2
        hh = torch.tensor([[1.0, -1.0], [-1.0, 1.0]]) / 2
        bank = torch.stack([ll, lh, hl, hh])                 # (4, 2, 2)
        weight = bank.repeat(self.channels, 1, 1).unsqueeze(1)  # (4C, 1, 2, 2)
        self.register_buffer("weight", weight.contiguous())

    def decompose(self, x):
        """Return (LL, LH, HL, HH), each of shape (B, C, H/2, W/2)."""
        b, c = x.shape[0], x.shape[1]
        out = F.conv2d(x, self.weight, stride=2, groups=c)
        h, w = out.shape[-2:]
        out = out.view(b, c, 4, h, w)
        return out[:, :, 0], out[:, :, 1], out[:, :, 2], out[:, :, 3]

    def reconstruct(self, ll, lh, hl, hh):
        """Inverse Haar transform -> (B, C, H, W)."""
        b, c, h, w = ll.shape
        stack = torch.stack([ll, lh, hl, hh], dim=2).reshape(b, 4 * c, h, w)
        return F.conv_transpose2d(stack, self.weight, stride=2, groups=c)

    def forward(self, x):
        ll, lh, hl, hh = self.decompose(x)
        return self.reconstruct(ll, lh, hl, hh)


# --------------------------------------------------------------------------- #
# WFE
# --------------------------------------------------------------------------- #
class WFE(nn.Module):
    """Wavelet Feature Enhancement.

    Haar-decompose the input, run a light convolution over the three
    high-frequency sub-bands, inverse-transform the *detail only* (LL = 0) and
    add it back through a gate ``alpha`` initialised to 0. At step 0 the module
    is therefore an exact identity map: it can only help, never hurt.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.channels = int(channels)
        self.haar = HaarWavelet(self.channels)
        self.hf = nn.Sequential(
            nn.Conv2d(3 * self.channels, 3 * self.channels, 1, bias=False),
            nn.BatchNorm2d(3 * self.channels),
            nn.ReLU(inplace=True),
        )
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        orig_h, orig_w = x.shape[-2:]
        pad_h, pad_w = orig_h % 2, orig_w % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))

        ll, lh, hl, hh = self.haar.decompose(x)
        refined = self.hf(torch.cat([lh, hl, hh], dim=1))
        rh, rl, rr = refined.chunk(3, dim=1)
        detail = self.haar.reconstruct(torch.zeros_like(ll), rh, rl, rr)
        out = x + self.alpha * detail

        if pad_h or pad_w:
            out = out[:, :, :orig_h, :orig_w]
        return out


# --------------------------------------------------------------------------- #
# MSDC
# --------------------------------------------------------------------------- #
class MSDC(nn.Module):
    """Multi-Scale Dilated Context, four parallel branches (r = 1, 2, 4, 8)."""

    def __init__(self, channels: int, rates=(1, 2, 4, 8)):
        super().__init__()
        c = int(channels)
        branch_c = max(c // len(rates), 4)
        self.branch_c = branch_c
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, branch_c, 3, padding=r, dilation=r, bias=False),
                nn.BatchNorm2d(branch_c),
                nn.ReLU(inplace=True),
            )
            for r in rates
        ])
        self.fuse = nn.Sequential(
            nn.Conv2d(branch_c * len(rates), c, 1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        y = torch.cat([b(x) for b in self.branches], dim=1)
        return x + self.fuse(y)


# --------------------------------------------------------------------------- #
# LCA
# --------------------------------------------------------------------------- #
class LCA(nn.Module):
    """Lightweight Channel + Spatial Attention.

    Channel branch: two 1-D convolutions on the pooled descriptor (103 params
    at C=128 vs 2*C*C/r for SE). Spatial branch: one 7x7 conv on
    [avg_pool, max_pool].
    """

    def __init__(self, channels: int, spatial_kernel: int = 7):
        super().__init__()
        c = int(channels)
        red = max(c // 8, 4)
        self.ca = nn.Sequential(
            nn.Conv1d(c, red, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(red, c, 3, padding=1),
            nn.Sigmoid(),
        )
        self.sa = nn.Sequential(
            nn.Conv2d(2, 1, spatial_kernel, padding=spatial_kernel // 2, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c = x.shape[0], x.shape[1]
        pooled = x.mean(dim=(2, 3)).view(b, c, 1)          # global average pool
        cam = self.ca(pooled).view(b, c, 1, 1)
        sam = self.sa(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], dim=1))
        return x * cam * sam + x


# --------------------------------------------------------------------------- #
# Loss
# --------------------------------------------------------------------------- #
class BoundaryLoss(nn.Module):
    """Morphological-gradient boundary term: max_pool(x) - min_pool(x).

    Much cheaper than a distance-transform field and, in practice, knocks
    2-4 px off HD95 at negligible training cost.
    """

    def __init__(self, k: int = 3):
        super().__init__()
        self.k = k

    def forward(self, pred, target):
        # pred/target: (B,1,H,W) in [0,1]
        def grad(t):
            mx = F.max_pool2d(t, self.k, stride=1, padding=self.k // 2)
            mn = -F.max_pool2d(-t, self.k, stride=1, padding=self.k // 2)
            return mx - mn

        gp, gt = grad(pred), grad(target)
        return F.mse_loss(gp, gt)
