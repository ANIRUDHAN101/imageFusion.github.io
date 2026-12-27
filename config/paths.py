"""Single place for every filesystem location used by the project.

Override the two roots with environment variables instead of editing code:
    FUSION_DATA         folder that holds coco/, memmaps/, valid/, ...   (default: <repo>/data)
    FUSION_EXPERIMENTS  folder where checkpoints, logs and outputs go    (default: <repo>/experiments)
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("FUSION_DATA", PROJECT_ROOT / "data"))
EXP_ROOT = Path(os.environ.get("FUSION_EXPERIMENTS", PROJECT_ROOT / "experiments"))

# training data (synthetic blur built from COCO images + masks)
COCO_IMAGES = DATA_ROOT / "coco" / "images" / "train2017"
COCO_MASKS = DATA_ROOT / "coco" / "images" / "train_2017mask"

# TFRecord files used by the simulation / validation pipeline
MEMMAPS = DATA_ROOT / "memmaps"
TRAIN_TFRECORD = MEMMAPS / "train_images100.tfrecords.gz"
VAL_TFRECORD = MEMMAPS / "val_images.tfrecords.gz"

# real multi-focus test sets: each has source_1/, source_2/ (and optionally full_clear/)
TEST_SETS = {
    "RealMFF": DATA_ROOT / "valid" / "RealMFF",
    "MFI-WHU": DATA_ROOT / "valid" / "MFI-WHU" / "MFI-WHU",
    "Lytro": DATA_ROOT / "valid" / "Lytro",
    "MFFW": DATA_ROOT / "valid" / "MFFW",
}

DATASET_YML = PROJECT_ROOT / "config" / "dataset.yml"
RESULTS = PROJECT_ROOT / "results"
