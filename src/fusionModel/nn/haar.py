"""Plain-PyTorch Haar DWT, a drop-in for pytorch_wavelets.DWTForward(J, mode='zero', wave='haar').

pytorch_wavelets cannot be exported to ONNX, so scripts/export_onnx.py swaps this in. It uses only
strided convolutions, and matches DWTForward exactly for inputs whose height/width are divisible by 2**J.
"""
import torch
from torch import nn
import torch.nn.functional as F


class HaarDWT(nn.Module):
    def __init__(self, J: int):
        super().__init__()
        self.J = J
        r = 2 ** -0.5
        lo, hi = torch.tensor([r, r]), torch.tensor([r, -r])
        # output channel order: LL, then the three high-pass bands in pytorch_wavelets order
        kernels = [torch.outer(lo, lo), torch.outer(hi, lo), torch.outer(lo, hi), torch.outer(hi, hi)]
        self.register_buffer("kernels", torch.stack(kernels).unsqueeze(1))  # (4, 1, 2, 2)

    def forward(self, x):
        """x: (N, 1, H, W) -> (LL, [high_j of shape (N, 1, 3, H/2^(j+1), W/2^(j+1)) for j in range(J)])"""
        highs = []
        for _ in range(self.J):
            out = F.conv2d(x, self.kernels, stride=2)  # (N, 4, h, w)
            x = out[:, 0:1]
            highs.append(out[:, 1:4].unsqueeze(1))
        return x, highs
