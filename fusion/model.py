"""SegmentFocus: predicts, for every pixel, how much of each input photo to use."""
from typing import Optional, Sequence

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.transforms.functional import rgb_to_grayscale

from fusion.wavelet import HaarDWT


class ChannelAttention(nn.Module):
    """Squeeze-and-excitation: one weight per channel."""

    def __init__(self, channels: int, reduction: int = 2):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        weights = self.fc(x.mean(dim=(2, 3)))
        return x * weights[:, :, None, None]


class SpatialAttention(nn.Module):
    """One weight per pixel."""

    def __init__(self, channels: int):
        super().__init__()
        self.fc = nn.Sequential(nn.Conv2d(channels, 1, kernel_size=7, padding=3, bias=False), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x)


def conv_bn_gelu(in_channels: int, out_channels: int, groups: int = 1):
    return [
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False, groups=groups),
        nn.BatchNorm2d(out_channels),
        nn.GELU(),
    ]


class EncoderBlock(nn.Module):
    """Residual conv blocks with channel attention. Joins `features` from the level above, if given."""

    def __init__(self, in_channels: int, out_channels: int, depth: int, downsample: bool = True):
        super().__init__()
        self.input_conv_block = nn.Sequential(*conv_bn_gelu(in_channels, out_channels))
        self.layers = nn.ModuleList(
            nn.Sequential(
                *conv_bn_gelu(out_channels, out_channels),
                *conv_bn_gelu(out_channels, out_channels, groups=out_channels),
                ChannelAttention(out_channels),
            )
            for _ in range(depth)
        )
        self.downsample = nn.MaxPool2d(2) if downsample else nn.Identity()
        self.dropout = nn.Dropout(0.3)

    def forward(self, x, features=None):
        x = self.downsample(x)
        if features is not None:
            if features.shape[2:] != x.shape[2:]:
                features = F.interpolate(features, size=x.shape[2:], mode="bilinear")
            x = torch.cat([features, x], dim=1)
        x = self.input_conv_block(x)
        for layer in self.layers:
            x = layer(x) + x
        return self.dropout(x)


def compare_sharpness(f1, f2, radius: int = 5):
    """Compare the local spatial frequency (sum of squared gradients in a window) of two feature maps."""
    channels = f1.shape[1]
    size = 2 * radius + 1
    right = f1.new_tensor([[0, 0, 0], [1, 0, 0], [0, 0, 0]]).repeat(channels, 1, 1, 1)
    down = f1.new_tensor([[0, 1, 0], [0, 0, 0], [0, 0, 0]]).repeat(channels, 1, 1, 1)
    window = f1.new_ones((channels, 1, size, size))

    def spatial_frequency(f):
        dx = F.conv2d(f, right, padding=1, groups=channels) - f
        dy = F.conv2d(f, down, padding=1, groups=channels) - f
        return F.conv2d(dx ** 2 + dy ** 2, window, padding=radius, groups=channels)

    return F.softmax(spatial_frequency(f1) - spatial_frequency(f2), dim=1)


class DecoderBlock(nn.Module):
    """Compares the features of the two photos and refines the result with residual conv blocks."""

    def __init__(self, in_channels: int, out_channels: int, depth: int, upsample: bool = True):
        super().__init__()

        def block(channels):
            return nn.Sequential(
                *conv_bn_gelu(channels, out_channels),
                *conv_bn_gelu(out_channels, out_channels, groups=out_channels // 2),
                SpatialAttention(out_channels),
            )

        self.conv_block = block(in_channels)
        self.layers = nn.ModuleList(block(out_channels) for _ in range(depth))
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear") if upsample else nn.Identity()
        self.dropout = nn.Dropout(0.3)

    def forward(self, features1, features2, extra=None):
        x = compare_sharpness(features1, features2)
        if extra is not None:
            if x.shape[2:] != extra.shape[2:]:
                x = F.interpolate(x, size=extra.shape[2:], mode="bilinear")
            x = torch.cat([x, extra], dim=1)
        x = self.upsample(self.conv_block(x))
        for layer in self.layers:
            x = layer(x) + x
        return self.dropout(x)


class SegmentFocus(nn.Module):
    """
    Args:
        feature_dim: channels at each level, e.g. [32, 32, 32].
        depth: conv blocks per level.
    """

    def __init__(self, feature_dim: Sequence[int] = (32, 32, 32), depth: int = 4):
        super().__init__()
        self.feature_dim = tuple(feature_dim)
        first, levels = self.feature_dim[0], len(self.feature_dim)

        self.wavelet = HaarDWT(levels)
        # Half of these channels are compared for sharpness, the other half go straight to the last decoder.
        self.initial_feature_extractor = EncoderBlock(1, 2 * first, depth=2, downsample=False)
        self.encoder_blocks = nn.ModuleList(
            EncoderBlock(self.feature_dim[i - 1] + 3, self.feature_dim[i], depth) for i in range(1, levels)
        )
        self.decoder_blocks = nn.ModuleList([DecoderBlock(3 * first, first, depth, upsample=False)])
        for i in range(1, levels):
            deepest = i == levels - 1
            in_channels = self.feature_dim[i] * (1 if deepest else 2)
            self.decoder_blocks.append(DecoderBlock(in_channels, self.feature_dim[i - 1], depth))

        self.output_conv_f = nn.Sequential(
            nn.Conv2d(first, first, kernel_size=3, padding=1, bias=False, groups=first),
            nn.Conv2d(first, first, kernel_size=3, padding=1, bias=False, groups=first),
            nn.Conv2d(first, first, kernel_size=3, padding=1, groups=first),
            nn.BatchNorm2d(first),
            nn.ReLU(),
            nn.Conv2d(first, 3, kernel_size=1),
        )

    def forward(self, image1, image2, gt_image: Optional[torch.Tensor] = None, gt_mask: Optional[torch.Tensor] = None):
        """Fuse two normalised RGB batches (N, 3, H, W).

        During training pass the sharp image and the 3-class focus mask: weight 1 then takes the ground truth
        in the blurry band around the object's edge. Without them weight 1 takes `image1`.

        Returns the fused image and the three weight maps, which sum to 1 at every pixel.
        """
        first = self.feature_dim[0]
        gray1, gray2 = rgb_to_grayscale(image1), rgb_to_grayscale(image2)
        initial1 = self.initial_feature_extractor(gray1)
        initial2 = self.initial_feature_extractor(gray2)

        # NOTE: `deep` is not passed on, so the wavelet encoder and the deeper decoders do not affect the output
        # and are not trained. The published weights were trained like this, see "Known limitations" in the README.
        features1, features2 = [initial1[:, :first]], [initial2[:, :first]]
        for encoder, detail1, detail2 in zip(self.encoder_blocks, self.wavelet(gray1), self.wavelet(gray2)):
            features1.append(encoder(features1[-1], detail1))
            features2.append(encoder(features2[-1], detail2))
        deep = None
        for i in reversed(range(1, len(self.feature_dim))):
            deep = self.decoder_blocks[i](features1[i], features2[i], deep)

        direct = torch.cat([initial1[:, first:], initial2[:, first:]], dim=1)
        fused_features = self.decoder_blocks[0](features1[0], features2[0], direct)
        weights = F.softmax(self.output_conv_f(fused_features), dim=1)

        middle = image1 if gt_image is None else gt_image * gt_mask[:, 1:2]
        fused = weights[:, 0:1] * image1 + weights[:, 1:2] * middle + weights[:, 2:3] * image2
        return fused, weights


# Layers of older checkpoints that the network never used.
_UNUSED = ("aspp.", "xfm.", ".normalize.")


def clean_state_dict(state):
    """Drop the torch.compile prefix and never-used layers, so older checkpoints load too."""
    state = {k.replace("_orig_mod.", "", 1): v for k, v in state.items()}
    return {k: v for k, v in state.items() if not any(name in k for name in _UNUSED)}


def load_model(checkpoint, device="cpu", feature_dim=None, depth=None):
    """Load a trained model in eval mode. Older checkpoints do not store their size: pass feature_dim and depth."""
    ckpt = torch.load(checkpoint, map_location=device, weights_only=True)
    config = ckpt.get("config", {})
    model = SegmentFocus(feature_dim or config.get("feature_dim", (32, 32, 32)), depth or config.get("depth", 4))
    model.load_state_dict(clean_state_dict(ckpt["model_state_dict"]))
    return model.to(device).eval()
