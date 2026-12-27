"""Export a trained SegmentFocus checkpoint to ONNX for the in-browser demo (docs/index.html).

    python -m scripts.export_onnx --model-name segment_focus_32_4_3 --epoch 57 --feature-dim 32 32 32 --depth 4

The exported graph takes two RGB images in [0, 1] (NCHW, fixed size) and returns the 3 softmax
weight maps. The page blends the full-resolution photos itself:  out = (w0 + w1) * A + w2 * B
(at test time channel 1 is `source_1`, see README "Known limitations").
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from config.paths import EXP_ROOT, PROJECT_ROOT
from src.fusionModel.nn.haar import HaarDWT
from src.fusionModel.nn.segment import SegmentFocus

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class WeightMapNet(nn.Module):
    """Wraps SegmentFocus: [0,1] images in -> softmax weight maps out (normalisation done inside)."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, a, b):
        a = (a - self.mean) / self.std
        b = (b - self.mean) / self.std
        _, weights, _ = self.model(a, b, a, torch.ones_like(a))  # same inputs as scripts/test_step.py
        return weights


def build(feature_dim, depth, size, checkpoint=None):
    model = SegmentFocus(feature_dim, depth)
    model(*[torch.zeros(1, 3, size, size)] * 4)  # materialise lazy conv layers before loading weights
    # DecoderBlock.normalize is never called in forward (its calls are commented out), so its lazy
    # conv stays uninitialised and cannot be traced. Drop it (and its checkpoint keys) for export.
    for block in model.decoder_blocks:
        block.normalize = nn.Identity()
    model.xfm = HaarDWT(len(feature_dim))  # pytorch_wavelets can't be exported; HaarDWT is numerically identical
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu")["model_state_dict"]
        state = {k.replace("_orig_mod.", "", 1): v for k, v in state.items()}  # strip torch.compile prefix
        state = {k: v for k, v in state.items() if ".normalize." not in k and not k.startswith("xfm.")}  # xfm = fixed Haar filters
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert not unexpected and set(missing) <= {"xfm.kernels"}, (missing, unexpected)
    return WeightMapNet(model).eval()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-name", help="experiment folder under the experiments root")
    p.add_argument("--epoch", type=int)
    p.add_argument("--checkpoint", help="explicit .pth path (instead of --model-name/--epoch)")
    p.add_argument("--feature-dim", type=int, nargs="+", required=True)
    p.add_argument("--depth", type=int, required=True)
    p.add_argument("--size", type=int, default=256, help="fixed square input size of the ONNX graph")
    p.add_argument("--out", default=str(PROJECT_ROOT / "demo" / "model.onnx"))
    p.add_argument("--random-weights", action="store_true", help="export untrained weights (pipeline test only)")
    args = p.parse_args()

    ckpt = None
    if not args.random_weights:
        ckpt = args.checkpoint or EXP_ROOT / args.model_name / "checkpoints" / f"model_{args.epoch}.pth"
    net = build(args.feature_dim, args.depth, args.size, ckpt)

    a, b = torch.rand(1, 3, args.size, args.size), torch.rand(1, 3, args.size, args.size)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(net, (a, b), args.out, input_names=["image_a", "image_b"], output_names=["weights"],
                      opset_version=17, do_constant_folding=True)

    import onnxruntime as ort  # check the exported graph reproduces PyTorch
    sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    got = sess.run(None, {"image_a": a.numpy(), "image_b": b.numpy()})[0]
    with torch.no_grad():
        want = net(a, b).numpy()
    err = float(np.abs(got - want).max())
    print(f"wrote {args.out} ({Path(args.out).stat().st_size / 1e6:.1f} MB), max |onnx - torch| = {err:.2e}")
    assert err < 1e-3, "ONNX output differs from PyTorch"


if __name__ == "__main__":
    main()
