"""Fuse two or more photos of the same scene.

    python -m scripts.fuse near.jpg far.jpg -o fused.png
"""
import argparse

import cv2
import torch

from fusion import paths
from fusion.data import read_rgb
from fusion.infer import fuse
from fusion.model import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photos", nargs="+", help="two or more photos: same size, camera not moved")
    parser.add_argument("-o", "--out", default="fused.png")
    parser.add_argument("--checkpoint", default=paths.CHECKPOINT)
    args = parser.parse_args()
    if len(args.photos) < 2:
        parser.error("give at least two photos")

    model = load_model(args.checkpoint, "cuda" if torch.cuda.is_available() else "cpu")
    fused = fuse(model, [read_rgb(p) for p in args.photos])
    if not cv2.imwrite(args.out, cv2.cvtColor(fused, cv2.COLOR_RGB2BGR)):
        raise SystemExit(f"cannot write {args.out}")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
