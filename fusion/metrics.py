"""Fusion quality metrics that need no ground truth. Inputs are grayscale images in [0, 255]."""
import numpy as np
from scipy.ndimage import convolve

_SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
_SOBEL_Y = _SOBEL_X.T
_EPS = 1e-5


def _gradient(image):
    x, y = convolve(image, _SOBEL_X, mode="reflect"), convolve(image, _SOBEL_Y, mode="reflect")
    return np.hypot(x, y), np.arctan(y / np.where(x == 0, _EPS, x))


def _edges_kept(source, fused):
    """How well the fused image keeps the strength and direction of the source's edges."""
    (g_s, a_s), (g_f, a_f) = source, fused
    strength = np.where(g_s > g_f, g_f / np.where(g_s == 0, _EPS, g_s), g_s / np.where(g_f == 0, _EPS, g_f))
    angle = np.abs(np.abs(a_s - a_f) - np.pi / 2) * 2 / np.pi
    return 1 / (1 + np.exp(-10 * (strength - 0.5))) / (1 + np.exp(-20 * (angle - 0.75)))


def qabf(a, b, fused):
    """Edge preservation Q^AB/F (Xydeas and Petrovic). Higher is better."""
    ga, gb, gf = (_gradient(np.asarray(im, dtype=np.float64) / 255) for im in (a, b, fused))
    total = ga[0] + gb[0]
    kept = _edges_kept(ga, gf) * ga[0] + _edges_kept(gb, gf) * gb[0]
    return float(np.mean(np.divide(kept, total, out=np.zeros_like(total), where=total != 0)))


def qncie(a, b, fused):
    """Correlation information entropy (linear correlation version). Higher is better."""
    r = np.linalg.eigvalsh(np.corrcoef([np.asarray(im, dtype=np.float64).ravel() for im in (a, b, fused)]))
    r = np.clip(r, 1e-12, None)
    return float(1 + np.sum(r / 3 * np.log2(r / 3)) / 8)
