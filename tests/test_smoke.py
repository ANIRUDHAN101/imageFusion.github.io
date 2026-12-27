"""Fast CPU check that the model runs and really uses both input images."""
import torch
from src.fusionModel.nn.segment import SegmentFocus


def _inputs(h=64, w=64):
    torch.manual_seed(0)
    return [torch.rand(1, 3, h, w) for _ in range(3)] + [torch.ones(1, 3, h, w)]


def test_output_shapes():
    model = SegmentFocus([16, 16, 16], 2).eval()
    fused, weights, feats = model(*_inputs())
    assert fused.shape == (1, 3, 64, 64)
    assert weights.shape == (1, 3, 64, 64)
    assert torch.allclose(weights.sum(1), torch.ones(1, 64, 64), atol=1e-5)  # softmax over 3 channels
    assert len(feats) == 3  # one per level


def test_image2_changes_output():
    # regression test: image 2's global features used to be replaced by image 1's
    model = SegmentFocus([16, 16, 16], 2).eval()
    a, b, gt, mask = _inputs()
    with torch.no_grad():
        out1 = model(a, b, gt, mask)[0]
        out2 = model(a, torch.rand_like(b), gt, mask)[0]
    assert not torch.allclose(out1, out2)
