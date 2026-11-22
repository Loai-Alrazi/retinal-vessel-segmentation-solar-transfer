"""
Model Architecture Factory for Solar Filament Segmentation.
Native PyTorch U-Net architecture powered by timm backbones.
Requires zero external segmentation libraries and runs directly on CUDA.
"""

import os
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from typing import Optional


def load_local_pretrained_weights(encoder: nn.Module, encoder_name: str, in_channels: int = 1) -> bool:
    """
    Attempts to load locally cached pretrained weights for encoders without requiring internet access.
    """
    cache_dir = os.path.expanduser(r"~\.cache\torch\hub\checkpoints")
    if encoder_name == "densenet121":
        ckpt_path = os.path.join(cache_dir, "densenet121-a639ec97.pth")
        if os.path.exists(ckpt_path):
            state = torch.load(ckpt_path, map_location="cpu")
            pattern = re.compile(r"^(.*denselayer\d+\.(?:norm|conv))\.((?:[12])\..*)$")
            timm_state = {}
            for k, v in state.items():
                res = pattern.match(k)
                new_k = res.group(1) + res.group(2) if res else k
                if new_k.startswith("features."):
                    new_k = "features_" + new_k[9:]
                timm_state[new_k] = v

            # Adapt first conv channel count if in_channels != 3
            if "features_conv0.weight" in timm_state and in_channels != 3:
                w = timm_state["features_conv0.weight"]
                if in_channels == 1:
                    timm_state["features_conv0.weight"] = w.mean(dim=1, keepdim=True)
                else:
                    timm_state["features_conv0.weight"] = w.repeat(1, in_channels, 1, 1)[:, :in_channels, :, :]

            msg = encoder.load_state_dict(timm_state, strict=False)
            print(f"[DenseNet121] Successfully loaded local pretrained weights from {ckpt_path}! (Missing: {len(msg.missing_keys)}, Unexpected: {len(msg.unexpected_keys)})")
            return True
        else:
            print(f"[DenseNet121] Local checkpoint not found at {ckpt_path}.")
            return False
    return False


class ConvBlock(nn.Module):
    """Double 3x3 Conv + BatchNorm + ReLU block."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class DecoderBlock(nn.Module):
    """U-Net Decoder Block with Bilinear Upsampling and Skip Connection concatenation."""
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.conv = ConvBlock(in_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if skip is not None:
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class TimmUNet(nn.Module):
    """
    U-Net with flexible encoder backbone from timm.
    Supports resnet18/34/50, densenet121, efficientnet_b0/b2, etc.
    """
    def __init__(
        self,
        encoder_name: str = "resnet34",
        pretrained: bool = False,
        in_channels: int = 1,
        classes: int = 1
    ):
        super().__init__()
        self.encoder_name = encoder_name
        self.encoder = timm.create_model(
            encoder_name,
            pretrained=False,
            in_chans=in_channels,
            features_only=True
        )

        if pretrained:
            loaded = load_local_pretrained_weights(self.encoder, encoder_name, in_channels)
            if not loaded:
                print(f"[Warning] Pretrained weights requested for {encoder_name} but could not be loaded locally.")

        ch_list = self.encoder.feature_info.channels()
        # Expecting 5 stages [stage0, stage1, stage2, stage3, stage4]
        # e.g., for resnet34: [64, 64, 128, 256, 512]
        # for densenet121: [64, 256, 512, 1024, 1024]
        self.dec4 = DecoderBlock(ch_list[4], ch_list[3], 256)
        self.dec3 = DecoderBlock(256, ch_list[2], 128)
        self.dec2 = DecoderBlock(128, ch_list[1], 64)
        self.dec1 = DecoderBlock(64, ch_list[0], 32)
        self.dec0 = DecoderBlock(32, 0, 32)
        self.head = nn.Conv2d(32, classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_size = x.shape[-2:]
        feats = self.encoder(x)
        d4 = self.dec4(feats[4], feats[3])
        d3 = self.dec3(d4, feats[2])
        d2 = self.dec2(d3, feats[1])
        d1 = self.dec1(d2, feats[0])
        d0 = self.dec0(d1)
        out = self.head(d0)
        if out.shape[-2:] != orig_size:
            out = F.interpolate(out, size=orig_size, mode="bilinear", align_corners=False)
        return out


def build_segmentation_model(
    architecture: str = "Unet",
    encoder_name: str = "resnet34",
    encoder_weights: Optional[str] = None,
    in_channels: int = 1,
    classes: int = 1
) -> nn.Module:
    """
    Factory function for building segmentation model.
    """
    if architecture.lower() != "unet":
        raise ValueError(f"Unsupported architecture: {architecture!r}; only 'Unet' is implemented")
    pretrained = bool(encoder_weights and encoder_weights.lower() != "none")
    return TimmUNet(
        encoder_name=encoder_name,
        pretrained=pretrained,
        in_channels=in_channels,
        classes=classes
    )
