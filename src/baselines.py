"""
Eight comparison baselines behind one build_model(name) interface.

smp-backed (standard, battle-tested):
    unet, unetpp, manet, deeplabv3plus, fpn, pspnet
Hand-written (most-cited strong baselines on ISIC, smp has no implementation):
    cmunext, transunet

Self test (no dataset, ~30s):
    python src/baselines.py
"""

import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

ENCODER = "resnet34"


def _smp(model_fn, pretrained=False):
    """smp model with optional ImageNet encoder initialisation.

    smp>=0.6 fetches weights from HuggingFace (smp-hub/resnet34.imagenet);
    where HF is unreachable we fall back to the torchvision resnet34 weights
    (same architecture and same keys under ``model.encoder``).
    """
    import segmentation_models_pytorch as smp  # noqa: F401
    m = model_fn(encoder_name=ENCODER, encoder_weights=None, in_channels=3, classes=1)
    if pretrained:
        sd = None
        try:
            import torch
            from torchvision.models import resnet34
            sd = resnet34(weights="IMAGENET1K_V1").state_dict()
        except Exception as e:
            print("[warn] torchvision resnet34 weights unavailable:", e)
        if sd is not None:
            sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
            m.encoder.load_state_dict(sd)
        else:
            m = model_fn(encoder_name=ENCODER, encoder_weights="imagenet",
                         in_channels=3, classes=1)
    return m


class DoubleConv(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
            nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class CMUNeXtBlock(nn.Module):
    """Large-kernel depthwise-separable inverted residual, the core of CMUNeXt."""

    def __init__(self, c, k=7, exp=4):
        super().__init__()
        h = c * exp
        self.net = nn.Sequential(
            nn.Conv2d(c, h, 1, bias=False), nn.BatchNorm2d(h), nn.ReLU6(inplace=True),
            nn.Conv2d(h, h, k, padding=k // 2, groups=h, bias=False), nn.BatchNorm2d(h), nn.ReLU6(inplace=True),
            nn.Conv2d(h, c, 1, bias=False), nn.BatchNorm2d(c),
        )

    def forward(self, x):
        return x + self.net(x)


class CMUNeXt(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()
        c = [16, 32, 64, 128, 160]
        self.stem = DoubleConv(in_channels, c[0])
        self.e1 = nn.Sequential(CMUNeXtBlock(c[0]), DoubleConv(c[0], c[1]))
        self.e2 = nn.Sequential(CMUNeXtBlock(c[1]), DoubleConv(c[1], c[2]))
        self.e3 = nn.Sequential(CMUNeXtBlock(c[2]), DoubleConv(c[2], c[3]))
        self.e4 = nn.Sequential(CMUNeXtBlock(c[3]), DoubleConv(c[3], c[4]))
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.d4 = DoubleConv(c[4] + c[3], c[3])
        self.d3 = DoubleConv(c[3] + c[2], c[2])
        self.d2 = DoubleConv(c[2] + c[1], c[1])
        self.d1 = DoubleConv(c[1] + c[0], c[0])
        self.head = nn.Conv2d(c[0], out_channels, 1)

    def forward(self, x):
        s1 = self.stem(x)
        s2 = self.e1(self.pool(s1))
        s3 = self.e2(self.pool(s2))
        s4 = self.e3(self.pool(s3))
        b = self.e4(self.pool(s4))
        d = self.d4(torch.cat([self.up(b), s4], 1))
        d = self.d3(torch.cat([self.up(d), s3], 1))
        d = self.d2(torch.cat([self.up(d), s2], 1))
        d = self.d1(torch.cat([self.up(d), s1], 1))
        return self.head(d)


class TransUNet(nn.Module):
    """R50-ViT-B/16 encoder + CNN decoder (simplified, faithful to the paper)."""

    def __init__(self, in_channels=3, out_channels=1, img_size=512, pretrained=False):
        super().__init__()
        try:
            from torchvision.models import resnet50, ResNet50_Weights
            enc = resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)
        except Exception:
            from torchvision.models import resnet50
            enc = resnet50(pretrained=pretrained)
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu, enc.maxpool)
        self.enc1 = enc.layer1   # 256 @ 1/4
        self.enc2 = enc.layer2   # 512 @ 1/8
        self.enc3 = enc.layer3   # 1024 @ 1/16
        self.enc4 = enc.layer4   # 2048 @ 1/32

        self.num_tokens = 64
        self.patch = nn.Conv2d(2048, 768, kernel_size=1)  # project to ViT dim
        self.cls = nn.Parameter(torch.zeros(1, 1, 768))
        enc_layer = nn.TransformerEncoderLayer(d_model=768, nhead=12,
                                               dim_feedforward=3072, dropout=0.1,
                                               batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=6)
        self.proj = nn.Conv2d(768, 512, 1)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.d3 = DoubleConv(512 + 1024, 512)
        self.d2 = DoubleConv(512 + 512, 256)
        self.d1 = DoubleConv(256 + 256, 64)
        self.head = nn.Conv2d(64, out_channels, 1)

    def forward(self, x):
        e1 = self.enc1(self.stem(x))
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        b = self.patch(e4)                                  # (B,768,H/32,W/32)
        B, C, H, W = b.shape
        tok = b.flatten(2).transpose(1, 2)                  # (B,N,768)
        tok = torch.cat([self.cls.expand(B, -1, -1), tok], 1)
        tok = self.transformer(tok)[:, 1:]                  # drop cls
        b = tok.transpose(1, 2).reshape(B, C, H, W)
        b = self.proj(b)
        d = self.d3(torch.cat([self.up(b), e3], 1))
        d = self.d2(torch.cat([self.up(d), e2], 1))
        d = self.d1(torch.cat([self.up(d), e1], 1))
        d = F.interpolate(d, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(d)



class EMCADBaseline(nn.Module):
    """EMCAD (CVPR 2024) with PVTv2-B2 ImageNet encoder, official implementation.

    The official EMCADNet returns four full-resolution logits [p4, p3, p2, p1]
    trained with multi-scale deep supervision.  We expose ``(p1, [p4, p3, p2])``
    so that the existing training loop (main loss + auxiliary weights) and all
    evaluation scripts (which take output[0] for tuple outputs) work unchanged.
    """
    def __init__(self, pretrained=True):
        super().__init__()
        import os
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        emcad_root = os.path.join(repo_root, "third_party", "EMCAD")
        if emcad_root not in sys.path:
            sys.path.insert(0, emcad_root)
        from lib.networks import EMCADNet
        pdir = os.path.join(emcad_root, "pretrained_pth", "pvt")
        self.net = EMCADNet(num_classes=1, encoder="pvt_v2_b2",
                            pretrain=bool(pretrained), pretrained_dir=pdir)

    def forward(self, x):
        outs = self.net(x)   # [p4, p3, p2, p1], all (B,1,H,W)
        return outs[-1], [outs[0], outs[1], outs[2]]

BUILDERS = {
    "unet": lambda **kw: _smp(lambda **k: __import__("segmentation_models_pytorch", fromlist=["Unet"]).Unet(**k), **kw),
    "unetpp": lambda **kw: _smp(lambda **k: __import__("segmentation_models_pytorch", fromlist=["UnetPlusPlus"]).UnetPlusPlus(**k), **kw),
    "manet": lambda **kw: _smp(lambda **k: __import__("segmentation_models_pytorch", fromlist=["MAnet"]).MAnet(**k), **kw),
    "deeplabv3plus": lambda **kw: _smp(lambda **k: __import__("segmentation_models_pytorch", fromlist=["DeepLabV3Plus"]).DeepLabV3Plus(**k), **kw),
    "fpn": lambda **kw: _smp(lambda **k: __import__("segmentation_models_pytorch", fromlist=["FPN"]).FPN(**k), **kw),
    "pspnet": lambda **kw: _smp(lambda **k: __import__("segmentation_models_pytorch", fromlist=["PSPNet"]).PSPNet(**k), **kw),
    "cmunext": lambda **kw: CMUNeXt(),
    "transunet": lambda **kw: TransUNet(pretrained=kw.get("pretrained", False)),
    "emcad": lambda **kw: EMCADBaseline(pretrained=kw.get("pretrained", False)),
}


def build_model(name, pretrained=False):
    key = name.lower()
    if key not in BUILDERS:
        raise ValueError(f"Unknown baseline {name}. Available: {list(BUILDERS)}")
    return BUILDERS[key](pretrained=pretrained)


def params_m(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6


if __name__ == "__main__":
    print("Baseline self test: building 8 models, one 256x256 forward each")
    x = torch.randn(1, 3, 256, 256)
    failed = []
    for name in BUILDERS:
        try:
            m = build_model(name).eval()
            with torch.no_grad():
                y = m(x)
            print(f"  {name:14s} params={params_m(m):6.2f}M out={tuple(y.shape)}")
        except Exception as e:
            print(f"  {name:14s} FAILED: {e}")
            failed.append(name)
    if failed:
        print("SELF TEST FAILED:", failed)
        sys.exit(1)
    print("BASELINE SELF TEST DONE")
