"""Quick CPU checks: python -m pytest"""
import cv2
import numpy as np
import pytest
import torch

from fusion import paths
from fusion.data import CocoPairs, read_rgb
from fusion.infer import fuse, fuse_pair
from fusion.losses import FusionLoss
from fusion.metrics import qabf
from fusion.model import SegmentFocus, load_model

SAMPLES = paths.ROOT / "demo" / "samples"


@pytest.fixture(scope="module")
def model():
    return load_model(paths.CHECKPOINT)


@pytest.mark.parametrize("size", [(64, 64), (61, 75)])
def test_weights_sum_to_one(size):
    fused, weights = SegmentFocus([16, 16, 16], 2).eval()(*torch.rand(2, 1, 3, *size))
    assert fused.shape == weights.shape == (1, 3, *size)
    assert torch.allclose(weights.sum(1), torch.ones(1, *size), atol=1e-5)


def test_both_photos_matter(model):
    a, b = torch.rand(2, 1, 3, 64, 64)
    assert not torch.allclose(model(a, b)[1], model(a, torch.rand_like(b))[1])


def test_checkpoint_picks_the_sharp_side(model):
    """Blur the left half in one photo and the right half in the other: fusing must bring the sharp photo back."""
    sharp = read_rgb(SAMPLES / "pair7_F.jpg")
    blurred = cv2.GaussianBlur(sharp, (0, 0), 4)
    half = sharp.shape[1] // 2
    a, b = sharp.copy(), sharp.copy()
    a[:, :half], b[:, half:] = blurred[:, :half], blurred[:, half:]

    def error(image):
        return np.mean((image.astype(float) - sharp) ** 2)

    assert error(fuse_pair(model, a, b)) < 0.2 * min(error(a), error(b))


def test_fuse_three_photos(model):
    photos = [read_rgb(SAMPLES / f"chip3_{x}.jpg") for x in "ABC"]
    assert fuse(model, photos).shape == photos[0].shape


def test_training_step(tmp_path):
    for folder in ("images", "masks"):
        (tmp_path / folder).mkdir()
    rng = np.random.default_rng(0)
    mask = np.zeros((80, 80), np.uint8)
    mask[20:60, 20:60] = 255
    for i in range(4):
        cv2.imwrite(str(tmp_path / "images" / f"{i}.jpg"), rng.integers(0, 255, (80, 80, 3), np.uint8))
        cv2.imwrite(str(tmp_path / "masks" / f"{i}.jpg"), mask)
    train, val = (CocoPairs(tmp_path / "images", tmp_path / "masks", s, size=64, n_val=2) for s in ("train", "val"))
    assert set(train.names).isdisjoint(val.names)
    assert torch.equal(val[0]["source_1"], val[0]["source_1"])  # validation is repeatable

    batch = torch.utils.data.default_collate([train[0], train[1]])
    assert torch.allclose(batch["mask"].sum(1), torch.ones(2, 64, 64))
    net = SegmentFocus([16, 16, 16], 1)
    fused, _ = net(batch["source_1"], batch["source_2"], batch["target"], batch["mask"])
    loss = FusionLoss()(fused, batch["target"])
    loss.backward()
    assert torch.isfinite(loss) and net.output_conv_f[-1].weight.grad.abs().sum() > 0


def test_qabf_prefers_the_sharp_image():
    a, b, fused = (cv2.imread(str(SAMPLES / f"pair7_{x}.jpg"), 0) for x in "ABF")
    assert qabf(a, b, fused) > qabf(a, b, cv2.GaussianBlur(fused, (0, 0), 3))
