"""Haar wavelet transform in plain PyTorch, so the network can be exported to ONNX."""
import torch
import torch.nn.functional as F
from torch import nn


class HaarDWT(nn.Module):
    """Same result as pytorch_wavelets.DWTForward(J, mode='zero', wave='haar') when H and W divide by 2**J."""

    def __init__(self, levels: int):
        super().__init__()
        self.levels = levels
        r = 2 ** -0.5
        lo, hi = torch.tensor([r, r]), torch.tensor([r, -r])
        # low-pass first, then the three detail bands
        kernels = [torch.outer(lo, lo), torch.outer(hi, lo), torch.outer(lo, hi), torch.outer(hi, hi)]
        self.register_buffer("kernels", torch.stack(kernels).unsqueeze(1), persistent=False)

    def forward(self, x):
        """(N, 1, H, W) -> list of detail bands, level j has shape (N, 3, H / 2**(j+1), W / 2**(j+1))."""
        details = []
        for _ in range(self.levels):
            bands = F.conv2d(x, self.kernels, stride=2)
            x = bands[:, :1]
            details.append(bands[:, 1:])
        return details
