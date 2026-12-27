# image-fusion: multi-focus image fusion with a learned focus map

Given two photos of the same scene focused at different depths, the model predicts a
per-pixel 3-way weight map (softmax) and blends `source_1`, `source_2` and a
boundary/"diffusion" term into one all-in-focus image.

**[Try it in your browser](https://anirudhan101.github.io/imageFusion.github.io/)**: upload two photos (or pick a sample) and
get the fused result; everything runs locally via ONNX Runtime Web, nothing is uploaded.
*(The demo goes live once the model has been retrained and `docs/model.onnx` is published, see "Publish the demo".)*

![license](https://img.shields.io/github/license/ANIRUDHAN101/imageFusion.github.io)
![python](https://img.shields.io/badge/python-3.10-blue)
![pytorch](https://img.shields.io/badge/PyTorch-2.2-ee4c2c)

## How it works (`src/fusionModel/nn/segment.py`, class `SegmentFocus`)
1. Both inputs go to grayscale and through a shared encoder (`EncoderBLock`), with Haar-wavelet
   (DWT) detail maps injected at each level.
2. A decoder (`DecoderBlock`) fuses the two feature pyramids level by level.
3. `output_conv_f` + softmax gives 3 weight maps. Output =
   `w0*image1 + w1*(gt_image*gt_mask[:,1]) + w2*image2`.
4. Loss = mean of MSE + FFT loss + edge loss (`src/loss/`).

Training data is **synthetic**: COCO images + segmentation masks are blurred region-by-region
to simulate two differently-focused inputs (`src/fusionModel/dataSimulation`, `src/dataset/coco_dataset.py`).
Evaluation is on real multi-focus sets: Lytro, MFFW, MFI-WHU, RealMFF.

## Reproduce
```bash
pip install -r requirements.txt
# run everything from the repo root
```
1. **Data** (not in git): by default under `./data`; point elsewhere with `export FUSION_DATA=/path/to/data`
   (outputs: `export FUSION_EXPERIMENTS=/path/to/experiments`). All locations are defined in `config/paths.py`.
   - COCO train2017 images in `coco/images/train2017/`, masks in `coco/images/train_2017mask/`
   - test sets in `valid/{Lytro,MFFW,MFI-WHU,RealMFF}/` with `source_1/`, `source_2/` (and optional `full_clear/`)
   - TFRecords for validation in `memmaps/val_images.tfrecords.gz`
2. **Train**: `python -m scripts.train --feature-dim 32 32 32 --depth 4 --batch-size 4`
   (add `--resume 23` to continue from `model_23.pth`). Run name is derived, e.g. `segment_focus_32_4_3`;
   checkpoints and TensorBoard logs go to `experiments/<name>/{checkpoints,logs}`.
3. **Test**: `python -m scripts.test_step --model-name segment_focus_32_4_3 --epoch 57 --feature-dim 32 32 32 --depth 4 --dataset MFFW`
   writes fused images and masks to `experiments/<name>/<dataset>/`.
4. **Metrics / post-processing**: `scripts/metrics.py`, `scripts/defocus_correction*.py`
   (need Octave + [Evaluation-Metrics-for-Image-Fusion](https://github.com/xytmhy/Evaluation-Metrics-for-Image-Fusion);
   set `FUSION_METRICS_DIR` to its folder).
5. **Check the install**: `python -m pytest tests/`

## Publish the demo (GitHub Pages)
The demo page is `docs/index.html`; it loads `docs/model.onnx` and runs it with ONNX Runtime Web.
1. Train (see Reproduce) and pick a checkpoint.
2. Export it (needs `pip install onnx onnxruntime`; the export checks the ONNX output against PyTorch):
   `python -m scripts.export_onnx --model-name segment_focus_32_4_3 --epoch 57 --feature-dim 32 32 32 --depth 4`
   This writes `docs/model.onnx` (about 1 MB). The export swaps `pytorch_wavelets` for `src/fusionModel/nn/haar.py`,
   a numerically identical Haar transform that ONNX can export.
3. Commit `docs/` and in the GitHub repo go to *Settings, Pages, Deploy from a branch, branch `main`, folder `/docs`*.
4. The page appears at `https://<user>.github.io/<repo>/`. Until `model.onnx` exists the page shows a notice instead of running.

The page blends the full-resolution photos itself from the network's three weight maps
(`out = (w0 + w1) * A + w2 * B`, because channel 1 is `source_1` at test time).

## Layout
| Path | Purpose |
|---|---|
| `src/fusionModel/nn/` | the network (`segment.py`) and helper layers |
| `src/fusionModel/dataSimulation/` | synthetic blur generation |
| `src/dataset/` | COCO train set, TFRecord val set, real test sets |
| `src/loss/` | MSE / FFT / edge losses |
| `scripts/` | `train.py`, `train_step.py`, `val_step.py`, `test_step.py`, `export_onnx.py`, `metrics.py`, `defocus_correction*.py` |
| `config/` | `paths.py` (all file locations) and pipeline settings |
| `docs/` | GitHub Pages demo (`index.html`, sample photos, `model.onnx` after export) |
| `tests/` | CPU smoke tests |
| `notebooks/` | exploration notebooks |
| `legacy/` | older JAX-era / stale scripts that no longer import cleanly; kept for reference |
| `scratch/` | loose images and pickles from experiments (git-ignored) |

## Known limitations
- Checkpoints trained before the image-2 global-feature fix in `SegmentFocus.forward` used image 1 twice;
  retrain, or treat their results as coming from the old model.
- At test time `scripts/test_step.py` passes `source_1` and an all-ones mask as `gt_image`/`gt_mask`, so the
  middle weight channel equals `source_1` (during training it blends ground truth where the mask is the boundary class).
- `config/jax_train_config.py`, `src/fusionModel/dataSimulation/dataloader/` and the crfasrnn demo still contain
  old absolute paths; they are legacy and not used by the training path.
