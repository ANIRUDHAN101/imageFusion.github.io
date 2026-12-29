"""Export RaCo keypoints, ALIKED descriptors and LightGlue to ONNX for the registration on the project page.

    pip install onnx onnxruntime git+https://github.com/cvg/RaCo.git git+https://github.com/cvg/LightGlue.git
    python -m scripts.export_matcher

Three networks, small enough for a phone:
    raco.onnx       photo (1, 3, H, W) in [0, 1] -> logits (1, 1, H, W), the highest ones are keypoints
    aliked.onnx     photo and keypoints (N, 2), whole pixels from 0 plus a fraction -> descriptors (N, 128)
    lightglue.onnx  keypoints and descriptors of two photos -> for each keypoint of photo 1 its match in photo 2 and the
                    score. Keypoints are given relative to the middle of the photo, divided by half of the longer side.
H and W are multiples of 32. Only the first layers of LightGlue are used, and its weights are stored with 8 bits.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from fusion import paths

SIZE = 480, 640
POINTS = 512


def dense_levels(net, x):
    """Features of a network with the ALIKED layout at 4 sizes, before they are enlarged and joined."""
    x1 = net.block1(x)
    x2 = net.block2(net.pool2(x1))
    x3 = net.block3(net.pool4(x2))
    x4 = net.block4(net.pool4(x3))
    return [net.gate(conv(x)) for conv, x in ((net.conv1, x1), (net.conv2, x2), (net.conv3, x3), (net.conv4, x4))]


class Keypoints(nn.Module):
    """Logits of RaCo. The first layer of the score head has 1x1 kernels, so it can run before the enlargement: 8 large
    maps instead of 128."""

    def __init__(self, raco):
        super().__init__()
        self.raco = raco
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, image):
        head = self.raco.score_head
        parts = head[0].weight.chunk(4, dim=1)
        ups = nn.Identity(), self.raco.upsample2, self.raco.upsample8, self.raco.upsample32
        levels = dense_levels(self.raco, (image - self.mean) / self.std)
        x = sum(up(F.conv2d(level, part)) for level, part, up in zip(levels, parts, ups))
        return head[1:](x)


def sample(x, points):
    """Bilinear, points (N, 2) as x, y in [-1, 1] -> (N, C)."""
    return F.grid_sample(x, points[None, :, None], mode="bilinear", align_corners=True)[0, :, :, 0].t()


class DeformableConv(nn.Module):
    """torchvision.ops.deform_conv2d with a 3x3 kernel, written with grid_sample."""

    def __init__(self, conv):
        super().__init__()
        self.offset_conv, self.conv = conv.offset_conv, conv.regular_conv
        n_out, n_in = self.conv.weight.shape[:2]
        self.weight = nn.Parameter(self.conv.weight.permute(0, 2, 3, 1).reshape(n_out, 9 * n_in, 1, 1))

    def forward(self, x):
        height, width = x.shape[2:]
        limit = max(height, width) / 4.0
        offset = self.offset_conv(x).clamp(-limit, limit)
        ys = torch.arange(height, dtype=x.dtype).view(1, -1, 1)
        xs = torch.arange(width, dtype=x.dtype).view(1, 1, -1)
        taps = []
        for k in range(9):
            y = ys + k // 3 - 1 + offset[:, 2 * k]
            u = xs + k % 3 - 1 + offset[:, 2 * k + 1]
            grid = torch.stack([2 * u / (width - 1) - 1, 2 * y / (height - 1) - 1], dim=-1)
            taps.append(F.grid_sample(x, grid, mode="bilinear", align_corners=True))
        return F.conv2d(torch.cat(taps, 1), self.weight, self.conv.bias)


class Descriptors(nn.Module):
    """ALIKED descriptors. Samples the 4 feature maps directly instead of enlarging them to the size of the photo."""

    def __init__(self, aliked):
        super().__init__()
        self.net = aliked
        for block in (aliked.block3, aliked.block4):
            block.conv1, block.conv2 = DeformableConv(block.conv1), DeformableConv(block.conv2)

    def forward(self, image, points):
        height, width = image.shape[2:]
        size = torch.tensor([width - 1, height - 1], dtype=image.dtype)
        levels = dense_levels(self.net, image)

        def features(at):
            return F.normalize(torch.cat([sample(level, 2 * at / size - 1) for level in levels], 1), dim=1)

        head = self.net.desc_head
        corner = torch.minimum((points.floor() - 1).clamp(min=0), size - 3)
        steps = torch.tensor([[x, y] for y in range(3) for x in range(3)], dtype=image.dtype)
        around = features((corner[:, None] + steps[None]).reshape(-1, 2))
        around = around.reshape(-1, 3, 3, 128).permute(0, 3, 1, 2)
        limit = max(height, width) / 4.0
        offset = head.offset_conv(around).clamp(-limit, limit).reshape(-1, 2, head.n_pos).transpose(1, 2)
        found = features((points[:, None] + offset).reshape(-1, 2))
        found = F.selu(F.linear(found, head.sf_conv.weight[:, :, 0, 0])).reshape(-1, head.n_pos, 128)
        return F.normalize(torch.einsum("npc,pcd->nd", found, head.agg_weights), dim=1)


class Matcher(nn.Module):
    def __init__(self, glue, layers):
        super().__init__()
        self.glue, self.layers = glue, layers

    def position(self, points):
        """Same as glue.posenc, without repeat_interleave, which the export cannot follow."""
        angle = self.glue.posenc.Wr(points)
        waves = torch.stack([torch.cos(angle), torch.sin(angle)], 0).unsqueeze(-3)
        return torch.stack([waves, waves], -1).flatten(-2)

    def forward(self, points0, points1, descriptors0, descriptors1):
        glue = self.glue
        x0, x1 = glue.input_proj(descriptors0[None]), glue.input_proj(descriptors1[None])
        where0, where1 = self.position(points0[None]), self.position(points1[None])
        for layer in glue.transformers[:self.layers]:
            x0, x1 = layer(x0, x1, where0, where1)
        scores = glue.log_assignment[self.layers - 1](x0, x1)[0][0, :-1, :-1]
        best, partner = scores.max(1)
        back = scores.argmax(0)
        mutual = back[partner] == torch.arange(partner.shape[0])
        return torch.where(mutual, partner, -1).to(torch.int32), best.exp()


def store_with_8_bits(file):
    """Large weights become int8 with one scale per output, and are turned back when the page loads the network."""
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(file)
    graph, nodes, keep = model.graph, [], []
    for weight in graph.initializer:
        value = numpy_helper.to_array(weight)
        if value.dtype != np.float32 or value.ndim != 2 or value.size < 10000:
            keep.append(weight)
            continue
        scale = np.maximum(np.abs(value).max(0), 1e-8).astype(np.float32) / 127
        small = np.round(value / scale).astype(np.int8)
        name = weight.name
        keep += [numpy_helper.from_array(small, name + "_q"), numpy_helper.from_array(scale, name + "_s"),
                 numpy_helper.from_array(np.zeros(len(scale), np.int8), name + "_z")]
        nodes.append(helper.make_node("DequantizeLinear", [name + "_q", name + "_s", name + "_z"], [name], axis=1))
    del graph.initializer[:]
    graph.initializer.extend(keep)
    old = list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes + old)
    onnx.save(model, file)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layers", type=int, default=4, help="layers of LightGlue to use, up to 9")
    parser.add_argument("--out", type=Path, default=paths.ROOT / "demo" / "matcher")
    args = parser.parse_args()
    from lightglue import ALIKED, LightGlue
    from raco import RaCo

    args.out.mkdir(parents=True, exist_ok=True)
    raco = RaCo(max_num_keypoints=POINTS, ranker=False, covariance_estimator=False).eval()
    aliked = ALIKED().eval()
    glue = LightGlue(features="raco-aliked", flash=False).eval()
    # a picture with some content, the networks are compared on it
    image = F.interpolate(torch.rand(1, 3, 60, 80, generator=torch.Generator().manual_seed(0)), SIZE, mode="bicubic").clamp(0, 1)
    with torch.no_grad():
        points = raco({"image": image})["keypoints"][0] - 0.5
        want = aliked.describe(points[None] + 0.5, image, resize=None)[0]
    parts = {
        "raco": (Keypoints(raco), (image,), ["image"], ["logits"]),
        "aliked": (Descriptors(aliked), (image, points), ["image", "points"], ["descriptors"]),
    }
    middle = torch.tensor([SIZE[1], SIZE[0]]) / 2
    where = (points + 0.5 - middle) / middle.max()
    parts["lightglue"] = (Matcher(glue, args.layers), (where, where.flip(0), want, want.flip(0)),
                          ["points0", "points1", "descriptors0", "descriptors1"], ["matches", "scores"])
    import onnxruntime
    for name, (net, inputs, names, outputs) in parts.items():
        file = str(args.out / f"{name}.onnx")
        net.eval()
        axes = {n: {2: "height", 3: "width"} for n in ("image", "logits")} if name != "lightglue" else {}
        with torch.no_grad():
            torch.onnx.export(net, inputs, file, input_names=names, output_names=outputs, opset_version=17,
                              dynamic_axes={k: v for k, v in axes.items() if k in names + outputs})
            expected = net(*inputs)
        if name == "lightglue":
            store_with_8_bits(file)
        got = onnxruntime.InferenceSession(file, providers=["CPUExecutionProvider"]).run(
            None, {n: x.numpy() for n, x in zip(names, inputs)})
        expected = expected if isinstance(expected, tuple) else (expected,)
        error = max(float(np.abs(e.numpy().astype(np.float32) - g).max()) for e, g in zip(expected[-1:], got[-1:]))
        print(f"{file}: {Path(file).stat().st_size / 1e6:.2f} MB, largest difference to PyTorch {error:.1e}")
        if name == "aliked":
            print(f"  similarity to the original descriptors: lowest {float((torch.tensor(got[0]) * want).sum(1).min()):.4f}")
        if name == "lightglue":
            print(f"  {float((expected[0].numpy() == got[0]).mean()):.1%} of the matches are the same as before")


if __name__ == "__main__":
    main()
