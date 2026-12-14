"""Shared path and model configuration for the ChestXray project."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
SPLITS_DIR = DATA_DIR / "splits"
TRAIN_CSV = SPLITS_DIR / "train.csv"
VAL_CSV = SPLITS_DIR / "val.csv"

CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

RESULTS_DIR = PROJECT_ROOT / "results"
VAL_RESULTS_DIR = RESULTS_DIR / "validation"
TEST_RESULTS_DIR = RESULTS_DIR / "test"

# External NIH ChestX-ray14 dataset root (override via CHESTXRAY_IMAGE_ROOT env var)
IMAGE_ROOT = Path(os.environ.get("CHESTXRAY_IMAGE_ROOT", r"D:\archive"))
METADATA_CSV = IMAGE_ROOT / "Data_Entry_2017.csv"
TRAIN_VAL_LIST = IMAGE_ROOT / "train_val_list.txt"
TEST_LIST = IMAGE_ROOT / "test_list.txt"

TARGETS = [
    "Pneumonia",
    "Nodule",
    "Mass",
    "Effusion",
]
