import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from src.config import PROJECT_ROOT, TRAIN_CSV, VAL_CSV, IMAGE_ROOT, TARGETS

TRAIN_CSV = str(TRAIN_CSV)
VAL_CSV = str(VAL_CSV)
IMAGE_ROOT = str(IMAGE_ROOT)


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[
            0.485,
            0.456,
            0.406
        ],
        std=[
            0.229,
            0.224,
            0.225
        ]
    )
])


# ============================================================
# CREATE IMAGE INDEX
# ============================================================

print("Scanning image folders...")

image_paths = {}

for folder_number in range(1, 13):

    folder_name = f"images_{folder_number:03d}"

    image_folder = os.path.join(
        IMAGE_ROOT,
        folder_name,
        "images"
    )

    if not os.path.exists(image_folder):

        print(
            f"Warning: folder not found: "
            f"{image_folder}"
        )

        continue

    for filename in os.listdir(
        image_folder
    ):

        if filename.lower().endswith(
            (".png", ".jpg", ".jpeg")
        ):

            image_paths[filename] = os.path.join(
                image_folder,
                filename
            )


print(
    "Images indexed:",
    len(image_paths)
)


# ============================================================
# LOAD CSV FILES
# ============================================================

train_df = pd.read_csv(
    TRAIN_CSV
)

val_df = pd.read_csv(
    VAL_CSV
)


# ============================================================
# DATASET CLASS
# ============================================================

class ChestXrayDataset(Dataset):

    def __init__(
        self,
        dataframe,
        transform=None
    ):

        self.dataframe = dataframe.reset_index(
            drop=True
        )

        self.transform = transform

    def __len__(self):

        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        image_name = row["Image Index"]

        image_path = image_paths.get(
            image_name
        )

        if image_path is None:

            raise FileNotFoundError(
                f"Image not found: {image_name}"
            )

        image = Image.open(
            image_path
        ).convert("RGB")

        if self.transform is not None:

            image = self.transform(
                image
            )

        labels = torch.tensor(
            row[TARGETS]
            .values
            .astype("float32")
        )

        return image, labels


# ============================================================
# CREATE DATASETS
# ============================================================

train_dataset = ChestXrayDataset(
    train_df,
    transform=transform
)

val_dataset = ChestXrayDataset(
    val_df,
    transform=transform
)


# ============================================================
# CREATE DATALOADERS
# ============================================================

BATCH_SIZE = 16

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)


# ============================================================
# DATASET TEST
# ============================================================

if __name__ == "__main__":

    print("\n" + "=" * 60)
    print("Dataset information")
    print("=" * 60)

    print(
        "Training images:",
        len(train_dataset)
    )

    print(
        "Validation images:",
        len(val_dataset)
    )

    print("\nTesting DataLoader...")

    images, labels = next(
        iter(train_loader)
    )

    print(
        "Image batch shape:",
        images.shape
    )

    print(
        "Label batch shape:",
        labels.shape
    )

    print(
        "First image labels:",
        labels[0]
    )

    print(
        "\nDataset loading successful!"
    )