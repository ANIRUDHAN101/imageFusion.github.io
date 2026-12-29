# Multi-focus image fusion

A camera focuses at one distance, so part of every close-up photo is blurry. This project takes two or more photos
of the same scene, each focused on a different part, and combines the sharp parts into one image.

**[Project page and live demo](https://anirudhan101.github.io/imageFusion.github.io/)** (runs in your browser, your
photos are not uploaded) · **[Paper](https://link.springer.com/chapter/10.1007/978-981-96-2647-2_15)** (ICDSA 2024,
Springer)

![Fusion results](assets/result.png)

## Quick start

Python 3.10, from the repo root:

```bash
pip install -r requirements.txt
python -m scripts.fuse demo/samples/pair7_A.jpg demo/samples/pair7_B.jpg -o fused.png
```

Give it as many photos as you like. They must have the same size and be taken without moving the camera.
The trained weights are included in the repo (`checkpoints/segment_focus.pth`, 1.7 MB). A GPU is used if there is one.

## Training images

There is no large set of real photo pairs with a sharp ground truth, so the training pairs are simulated from
[COCO](https://cocodataset.org) photos: the main object is blurred in one copy, and the background in the other.
That needs the COCO photos and one mask per photo. This script sets up both:

```bash
python -m scripts.prepare_coco --download --limit 2000   # small set to try things out
python -m scripts.prepare_coco --download                # all photos, about 20 GB
```

If you already have COCO, put it in the folders below and run `python -m scripts.prepare_coco` to make only the masks.

```
data/coco/
├── annotations/instances_train2017.json
└── images/
    ├── train2017/         photos       000000000009.jpg ...
    └── train_2017mask/    their masks  000000000009.jpg ...  (white = largest object, black = the rest)
```

To train on your own images, put sharp photos and masks with the same file names (`.jpg`) in those two image folders.

To keep the data on another disk, run `export FUSION_DATA=/path/to/data`. Every location is defined in
[`fusion/paths.py`](fusion/paths.py).

## Train

```bash
python -m scripts.train --name my_run
python -m scripts.train --name my_run --resume experiments/my_run/model_23.pth   # continue a run
tensorboard --logdir experiments
```

The defaults are the settings of the published weights and need about 9 GB of GPU memory. With less, lower `--batch-size`
and raise `--grad-acc`. The last 100 photos are kept out of training and used for validation.

### Where checkpoints go

| | Location | In git |
|---|---|---|
| Your training runs | `experiments/<name>/model_<epoch>.pth`, `best.pth` | no |
| The published weights | `checkpoints/segment_focus.pth` | yes |

Every script uses the published weights unless you pass `--checkpoint experiments/my_run/best.pth`.
Set `FUSION_EXPERIMENTS` to store training runs somewhere else.

## Evaluate

```bash
python -m scripts.evaluate RealMFF
python -m scripts.evaluate MFFW --save results/MFFW
```

### Test sets

Put each set in `data/valid/`. Images are matched by sorted file name.

| Set | Pairs | Folder | Source |
|---|---|---|---|
| RealMFF | 710, with ground truth | `RealMFF/{source_1,source_2,full_clear}` | [Real-MFF](https://github.com/Zancelot/Real-MFF) |
| MFFW | 13 | `MFFW/{source_1,source_2}` | MFFW dataset (Xu et al.) |
| Lytro | 20 | `Lytro/{source_1,source_2}` | Lytro dataset (Nejati et al.) |
| MFI-WHU | 120 | `MFI-WHU/MFI-WHU/{source_1,source_2}` | [MFI-WHU](https://github.com/HaoZhang1018/MFI-WHU) |

### Scores of the published weights

| Set | PSNR | SSIM | Qabf | Qncie |
|---|---|---|---|---|
| RealMFF | 36.88 | 0.9710 | 0.7267 | 0.9921 |
| MFFW | – | – | 0.6091 | 0.9639 |

These are not the paper's numbers, see below.

## How it relates to the paper

The paper describes PDMNet. The network here, `SegmentFocus`, is a later variant from the same line of work:

| | Paper (PDMNet) | This code (SegmentFocus) |
|---|---|---|
| Training photos | BG-20k and AM-2k, 256 px | COCO, 512 px |
| Loss | FFT + Charbonnier | MSE + FFT + edge |
| Output | one decision mask | three weights per pixel |
| Refinement | iterative thresholding of the mask | none |

## Known limitations

- **The wavelet branch is not connected.** In `SegmentFocus.forward` the output of the deeper decoders, which is the
  only path from the wavelet encoder, is not passed to the last decoder. Only the first level affects the result. The
  published weights were trained this way, so connecting it means training again.
- The middle weight map takes the ground truth during training. When fusing real photos it takes the first photo, so
  the order of the photos can matter slightly.
- The photos must be aligned. There is no registration step.

## Code

| Path | Contents |
|---|---|
| `fusion/model.py`, `wavelet.py` | the network |
| `fusion/data.py` | blur simulation, training pairs, test sets |
| `fusion/losses.py`, `metrics.py` | training loss, quality metrics |
| `fusion/infer.py` | fusing photos of any size |
| `scripts/` | `fuse`, `prepare_coco`, `train`, `evaluate`, `export_onnx` |
| `tests/` | quick checks, run `python -m pytest` |
| `index.html`, `style.css`, `demo/`, `assets/` | the project page |

### The demo on the project page

Everything runs in the visitor's browser, photos are not uploaded:

| File | |
|---|---|
| `demo/camera.js` | takes the photos. Where the browser can move the focus it takes a focus stack by itself, elsewhere it opens the camera app |
| `demo/aligner.js`, `demo/align.js` | align the photos to each other, on several processor cores at once |
| `demo/matcher.js`, `demo/matcher/` | RaCo keypoints, ALIKED descriptors and LightGlue, made by `scripts/export_matcher.py`. Used beside AKAZE when there is a graphics chip, the better start wins |
| `demo/network.js`, `demo/network-worker.js` | runs `demo/model.onnx` on the graphics chip (WebGPU) or, if there is none or it gives wrong answers, on several processor cores |

`demo/model.onnx` is newer than `checkpoints/segment_focus.pth`: same task, retrained after fixes to the network. The
camera needs `https` or `localhost`. After changing one of these files, change its `?v=` in `index.html`, and
`data-build` too.

GitHub Pages serves the project page from the root of `main`. To put new weights in the demo, run
`python -m scripts.export_onnx --checkpoint <file>` and commit `demo/model.onnx`.

Earlier experiments are kept in the other branches. The notebooks and scripts that were here before the cleanup,
including the paper's thresholding step, are in the tag
[`archive/pre-cleanup`](https://github.com/ANIRUDHAN101/imageFusion.github.io/tree/archive/pre-cleanup).

## Cite

```bibtex
@inproceedings{anirudhan2025pdmnet,
  author    = {Anirudhan, K. S. and Kumar, P. N. and Krishnan, K. Raghesh},
  title     = {{PDMNet}: Probabilistic Decision Mask Network with Iterative Thresholding for Multi-focus Image Fusion},
  booktitle = {Data Science and Applications (ICDSA 2024)},
  series    = {Lecture Notes in Networks and Systems},
  volume    = {1266},
  pages     = {223--239},
  publisher = {Springer Nature Singapore},
  year      = {2025},
  doi       = {10.1007/978-981-96-2647-2_15}
}
```

## License

The code is under the [MIT license](LICENSE). The sample photos in `demo/samples/` belong to their authors, credited on
the project page.
