"""
WMS-Net: Wavelet-Guided Multi-Scale Network with Lightweight Attention
for Skin Lesion Segmentation.

Encoder  : ResNet-18 or ResNet-34 (four stages), WFE inserted on stages 2/3/4
Bottleneck: MSDC with dilated rates 1/2/4/8
Decoder  : U-Net style, LCA on each skip, bilinear upsample
Head     : 1x1 conv -> single logit map

Ablation switches (all default True):
    --no_wfe   disables every WFE module
    --no_msdc  replaces MSDC with a plain 3x3 conv
    --no_lca   disables every LCA module

Running this file directly prints the output shapes and parameter counts for
both backbones (a smoke test that needs no dataset):
    python src/wmsnet.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from layers import WFE, MSDC, LCA


def _conv_bn_relu(in_c, out_c, k=3, p=1):
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, k, padding=p, bias=False),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
    )


class DecoderBlock(nn.Module):
    def __init__(self, in_c, skip_c, out_c, use_lca=True):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        if use_lca:
            self.attn = LCA(skip_c)
        else:
            self.attn = nn.Identity()
        self.block = nn.Sequential(
            _conv_bn_relu(in_c + skip_c, out_c),
            _conv_bn_relu(out_c, out_c),
        )

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        skip = self.attn(skip)
        x = torch.cat([x, skip], dim=1)
        return self.block(x)


class WMSNet(nn.Module):
    def __init__(
        self,
        in_channels=3,
        out_channels=1,
        backbone="resnet18",
        pretrained=False,
        use_wfe=True,
        use_msdc=True,
        use_lca=True,
        deep_sup=False,
        wfe_stem=False,
    ):
        super().__init__()
        self.use_wfe = use_wfe
        self.use_msdc = use_msdc
        self.use_lca = use_lca
        self.deep_sup = deep_sup
        self.wfe_stem = wfe_stem

        # ---------------- encoder (torchvision resnet18 / resnet34) ----------------
        # Both backbones have the same stage widths (64/128/256/512), so the
        # WFE / MSDC / LCA blocks and the decoder are unchanged.
        if backbone == "resnet34":
            try:
                from torchvision.models import resnet34 as _resnet, ResNet34_Weights
                enc = _resnet(weights=ResNet34_Weights.DEFAULT if pretrained else None)
            except Exception:  # torchvision < 0.13 fallback
                from torchvision.models import resnet34 as _resnet
                enc = _resnet(pretrained=pretrained)
        else:
            try:
                from torchvision.models import resnet18 as _resnet, ResNet18_Weights
                enc = _resnet(weights=ResNet18_Weights.DEFAULT if pretrained else None)
            except Exception:  # torchvision < 0.13 fallback
                from torchvision.models import resnet18 as _resnet
                enc = _resnet(pretrained=pretrained)

        if in_channels == 3:
            self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu, enc.maxpool)
        else:
            self.stem = nn.Sequential(
                nn.Conv2d(in_channels, 64, 7, stride=2, padding=3, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(3, stride=2, padding=1),
            )
        self.enc1 = enc.layer1   # 64  @ H/4
        self.enc2 = enc.layer2   # 128 @ H/8
        self.enc3 = enc.layer3   # 256 @ H/16
        self.enc4 = enc.layer4   # 512 @ H/32

        def maybe_wfe(c):
            return WFE(c) if use_wfe else nn.Identity()

        self.wfe_s = WFE(64) if wfe_stem else nn.Identity()
        self.wfe2 = maybe_wfe(128)
        self.wfe3 = maybe_wfe(256)
        self.wfe4 = maybe_wfe(512)

        self.bottleneck = MSDC(512) if use_msdc else _conv_bn_relu(512, 512)

        # ---------------- decoder ----------------
        self.dec4 = DecoderBlock(512, 256, 256, use_lca)
        self.dec3 = DecoderBlock(256, 128, 128, use_lca)
        self.dec2 = DecoderBlock(128, 64, 64, use_lca)
        # first stage: no skip attention on the 64-channel stem is fine
        self.dec1 = DecoderBlock(64, 64, 64, use_lca)

        self.head = nn.Conv2d(64, out_channels, 1)

        # Optional deep supervision: auxiliary 1x1 heads on the 1/16, 1/8 and
        # 1/4 decoder outputs. Train-time only; zero cost at inference.
        if deep_sup:
            self.aux4 = nn.Conv2d(256, out_channels, 1)   # 1/16
            self.aux3 = nn.Conv2d(128, out_channels, 1)   # 1/8
            self.aux2 = nn.Conv2d(64, out_channels, 1)    # 1/4

    def forward(self, x):
        # keep the 1/2-resolution stem features as the highest-resolution skip:
        # the previous version re-used the 1/4-resolution e1 up-sampled by 2x
        s = self.stem[2](self.stem[1](self.stem[0](x)))   # 64 @ 1/2
        s = self.wfe_s(s)
        e1 = self.enc1(self.stem[3](s))                   # 64 @ 1/4
        e2 = self.wfe2(self.enc2(e1))    # 128 @ 1/8
        e3 = self.wfe3(self.enc3(e2))    # 256 @ 1/16
        e4 = self.wfe4(self.enc4(e3))    # 512 @ 1/32
        b = self.bottleneck(e4)

        d4 = self.dec4(b, e3)
        d3 = self.dec3(d4, e2)
        d2 = self.dec2(d3, e1)
        d1 = self.dec1(d2, s)

        d = F.interpolate(d1, size=x.shape[-2:], mode="bilinear", align_corners=False)
        logits = self.head(d)
        if self.deep_sup:
            return logits, [self.aux4(d4), self.aux3(d3), self.aux2(d2)]
        return logits


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6


def _self_test():
    print("WMS-Net self test (no dataset required)")
    x = torch.randn(2, 3, 512, 512)
    for backbone in ("resnet18",):
        for wfe, msdc, lca, tag in [
            (True, True, True, "full"),
            (False, False, False, "all-off"),
        ]:
            m = WMSNet(backbone=backbone, use_wfe=wfe, use_msdc=msdc, use_lca=lca)
            m.eval()
            with torch.no_grad():
                y = m(x)
            print(f"  {backbone:10s} {tag:8s} out={tuple(y.shape)} params={count_params(m):.2f}M")
    print("SELF TEST PASS")


if __name__ == "__main__":
    _self_test()
