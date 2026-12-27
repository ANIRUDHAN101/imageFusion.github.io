"""Every file location used by the project.

Override the two roots with environment variables instead of editing code:
    FUSION_DATA         training and test images             (default: <repo>/data)
    FUSION_EXPERIMENTS  checkpoints and logs from training  (default: <repo>/experiments)
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("FUSION_DATA", ROOT / "data"))
EXPERIMENTS = Path(os.environ.get("FUSION_EXPERIMENTS", ROOT / "experiments"))

# The trained weights that ship with the repo.
CHECKPOINT = ROOT / "checkpoints" / "segment_focus.pth"

# Training images, and one mask per image with the same file name.
COCO_IMAGES = DATA / "coco" / "images" / "train2017"
COCO_MASKS = DATA / "coco" / "images" / "train_2017mask"
COCO_ANNOTATIONS = DATA / "coco" / "annotations" / "instances_train2017.json"

# Test sets: each folder has source_1/ and source_2/, and full_clear/ if there is a ground truth.
TEST_SETS = {
    "Lytro": DATA / "valid" / "Lytro",
    "MFFW": DATA / "valid" / "MFFW",
    "MFI-WHU": DATA / "valid" / "MFI-WHU" / "MFI-WHU",
    "RealMFF": DATA / "valid" / "RealMFF",
}
