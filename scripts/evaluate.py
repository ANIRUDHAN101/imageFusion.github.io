"""Fuse a test set and print its average scores.

    python -m scripts.evaluate RealMFF
    python -m scripts.evaluate MFFW --save results/MFFW

PSNR and SSIM need a ground truth, so they are only printed for RealMFF.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from fusion import paths
from fusion.data import TestPairs
from fusion.infer import fuse_pair
from fusion.metrics import qabf, qncie
from fusion.model import load_model


def score(a, b, fused, target):
    gray = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in (a, b, fused)]
    scores = {"Qabf": qabf(*gray), "Qncie": qncie(*gray)}
    if target is not None:
        scores["PSNR"] = peak_signal_noise_ratio(target, fused)
        scores["SSIM"] = structural_similarity(target, fused, channel_axis=2)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=paths.TEST_SETS)
    parser.add_argument("--checkpoint", default=paths.CHECKPOINT)
    parser.add_argument("--save", type=Path, help="folder for the fused images")
    parser.add_argument("--limit", type=int, help="use only the first N pairs")
    args = parser.parse_args()

    model = load_model(args.checkpoint, "cuda" if torch.cuda.is_available() else "cpu")
    pairs = TestPairs(paths.TEST_SETS[args.dataset])
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)

    jobs = []
    with ProcessPoolExecutor(4) as pool:
        for i in range(min(len(pairs), args.limit or len(pairs))):
            pair = pairs[i]
            fused = fuse_pair(model, pair["source_1"], pair["source_2"])
            if args.save:
                cv2.imwrite(str(args.save / f"{pair['name']}.png"), cv2.cvtColor(fused, cv2.COLOR_RGB2BGR))
            jobs.append(pool.submit(score, pair["source_1"], pair["source_2"], fused, pair["target"]))
        scores = [job.result() for job in jobs]

    print(f"{args.dataset}, {len(scores)} pairs")
    for name in scores[0]:
        print(f"  {name}: {np.mean([s[name] for s in scores]):.4f}")


if __name__ == "__main__":
    main()
