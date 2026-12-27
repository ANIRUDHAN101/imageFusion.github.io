"""Export a checkpoint to ONNX for the demo on the project page (needs: pip install onnx onnxruntime).

    python -m scripts.export_onnx --checkpoint experiments/segment_focus/best.pth

The exported network takes two RGB photos in [0, 1] and returns the three weight maps. The page blends the
photos itself: (w0 + w1) * A + w2 * B.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from fusion import paths
from fusion.data import MEAN, STD
from fusion.model import load_model


class WeightMaps(nn.Module):
    """Normalises the photos and returns only the weight maps."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, a, b):
        return self.model((a - self.mean) / self.std, (b - self.mean) / self.std)[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default=paths.CHECKPOINT)
    parser.add_argument("--size", type=int, default=256, help="input size; the page expects 256")
    parser.add_argument("--out", type=Path, default=paths.ROOT / "demo" / "model.onnx")
    args = parser.parse_args()

    net = WeightMaps(load_model(args.checkpoint)).eval()
    a, b = torch.rand(2, 1, 3, args.size, args.size)
    torch.onnx.export(net, (a, b), str(args.out), input_names=["image_a", "image_b"], output_names=["weights"],
                      opset_version=17)

    import onnxruntime
    session = onnxruntime.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    got = session.run(None, {"image_a": a.numpy(), "image_b": b.numpy()})[0]
    with torch.no_grad():
        error = np.abs(got - net(a, b).numpy()).max()
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.2f} MB), largest difference to PyTorch {error:.1e}")
    if error > 1e-3:
        raise SystemExit("the exported network does not match PyTorch")


if __name__ == "__main__":
    main()
