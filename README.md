# Multi-Focus Image Fusion Using Deep Learning  

![Workflow Block Diagram](blockdiagram.png)

## **Overview**  
Multi-focus image fusion addresses the challenge of combining multiple images of a scene, each focused on different regions, into a single, fully focused image. This project introduces a novel deep-learning-based approach that leverages a custom architecture, **PDMNet**, to achieve state-of-the-art performance in image fusion tasks.

### **Why Multi-Focus Image Fusion?**  
Capturing a fully focused image is often impossible due to the **defocus spread effect**, where objects at varying depths appear blurry. Multi-focus image fusion combines the best-focused regions of multiple input images into one fully focused output. This is crucial in domains like:  
- **Medical Imaging**  
- **Microscopy**  
- **Photography**

---

## **Methodology**  

### **1. Feature Extraction and Transformation**  
The project introduces **PDMNet**, a custom neural network designed to enhance fusion quality. Key innovations include:  
- Integration of **Discrete Wavelet Transform (DWT)** to capture multi-scale and frequency-domain features.  
- Effective encoding of focused regions from multiple input images.

![PDMNet Architecture](PDMNet.png)

### **2. Image Reconstruction**  
Reconstruction involves merging the extracted features from PDMNet to create a single, fully focused image.  

The entire process is illustrated in the workflow diagram below:  
![Workflow Diagram](blockdiagram.png)

---

## **Results**  
This approach achieved a **0.061% improvement in SSIM (Structural Similarity Index)** compared to existing state-of-the-art methods, demonstrating superior fusion quality.  

### **Visualization of Results**  
Below are sample results showcasing the effectiveness of the proposed method:  
![Fusion Results](result.png)

---

## **Conference and Review**  
This work was presented at the **5th International Conference on Data Science and Applications (ICDSA 2024)** and is currently **under review** for publication.

---

## **Technologies and Tools**  
- **Deep Learning Framework:** PyTorch  
- **Custom Network Architecture:** PDMNet  
- **Discrete Wavelet Transform (DWT)**  
- **Performance Metric:** Structural Similarity Index (SSIM)

---

---

## **Try it**
**[Open the in-browser demo](https://anirudhan101.github.io/imageFusion.github.io/demo/)**: upload two photos (or pick a sample) and get the fused result.
Everything runs locally via ONNX Runtime Web; nothing is uploaded. *(The demo goes live once the retrained model is exported to `demo/model.onnx`, see "Publish the demo".)*

## Code: how the implementation works (`src/fusionModel/nn/segment.py`, class `SegmentFocus`)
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
The project page is served from the repo root (`index.html`) and the demo from `demo/`; the demo loads `demo/model.onnx` and runs it with ONNX Runtime Web.
1. Train (see Reproduce) and pick a checkpoint.
2. Export it (needs `pip install onnx onnxruntime`; the export checks the ONNX output against PyTorch):
   `python -m scripts.export_onnx --model-name segment_focus_fixed_32_4_3 --epoch <best> --feature-dim 32 32 32 --depth 4 --out demo/model.onnx`
   The export swaps `pytorch_wavelets` for `src/fusionModel/nn/haar.py`, a numerically identical Haar transform that ONNX can export.
3. Commit `demo/model.onnx`; Pages (branch `wavelet-cnn-fusion`, folder `/`) rebuilds automatically.
4. Until `model.onnx` exists the demo page shows a notice instead of running.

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
| `demo/` | GitHub Pages demo (`index.html`, sample photos, `model.onnx` after export) |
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
