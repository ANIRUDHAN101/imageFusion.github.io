"""Training loss: the mean of pixel, frequency and edge losses."""
import torch
import torch.nn.functional as F
from torch import nn


def fft_loss(pred, target):
    """L1 distance between the Fourier transforms."""
    return F.l1_loss(torch.view_as_real(torch.fft.fft2(pred)), torch.view_as_real(torch.fft.fft2(target)))


class EdgeLoss(nn.Module):
    """L1 distance between Laplacian-pyramid edges."""

    def __init__(self, channels: int = 3):
        super().__init__()
        k = torch.tensor([[0.05, 0.25, 0.4, 0.25, 0.05]])
        self.register_buffer("kernel", (k.t() @ k).repeat(channels, 1, 1, 1))

    def blur(self, x):
        return F.conv2d(F.pad(x, (2, 2, 2, 2), mode="replicate"), self.kernel, groups=x.shape[1])

    def edges(self, x):
        blurred = self.blur(x)
        upsampled = torch.zeros_like(blurred)
        upsampled[:, :, ::2, ::2] = blurred[:, :, ::2, ::2] * 4
        return x - self.blur(upsampled)

    def forward(self, pred, target):
        return F.l1_loss(self.edges(pred), self.edges(target))


class FusionLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.edge = EdgeLoss()

    def forward(self, pred, target):
        return (F.mse_loss(pred, target) + fft_loss(pred, target) + self.edge(pred, target)) / 3
