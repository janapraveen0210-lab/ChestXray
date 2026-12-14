import os
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader

from PIL import Image

from torchvision import transforms
from torchvision.models import vit_b_16, ViT_B_16_Weights

from tqdm import tqdm

from src.config import CHECKPOINTS_DIR, IMAGE_ROOT, TARGETS, TRAIN_CSV, VAL_CSV


# ============================================================
# 1. PATHS
# ============================================================

CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_CSV = str(TRAIN_CSV)
VAL_CSV = str(VAL_CSV)
IMAGE_ROOT = str(IMAGE_ROOT)

BEST_MODEL_PATH = str(
    CHECKPOINTS_DIR / "best_vit_b16.pth"
)

LAST_MODEL_PATH = str(
    CHECKPOINTS_DIR / "last_vit_b16.pth"
)


# ============================================================
# 2. TARGET DISEASES
# ============================================================

NUM_CLASSES = len(TARGETS)


# ============================================================
# 3. TRAINING SETTINGS
# ============================================================

BATCH_SIZE = 8

NUM_EPOCHS = 10

LEARNING_RATE = 1e-4

NUM_WORKERS = 0

RANDOM_SEED = 42


# ============================================================
# 4. REPRODUCIBILITY
# ============================================================

torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)


# ============================================================
# 5. DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("=" * 70)
print("ViT-B/16 Training")
print("=" * 70)

print("\nDevice:", device)

if torch.cuda.is_available():

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

    print(
        "CUDA:",
        torch.version.cuda
    )


# ============================================================
# 6. IMAGE TRANSFORMATION
# ============================================================

transform = transforms.Compose([

    transforms.Resize(
        (224, 224)
    ),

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
# 7. READ CSV WITHOUT PANDAS
# ============================================================

def read_csv_file(csv_path):

    rows = []

    with open(
        csv_path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            cleaned_row = {}

            for key, value in row.items():

                cleaned_row[key] = value

            rows.append(cleaned_row)

    return rows


# ============================================================
# 8. INDEX ALL IMAGE PATHS
# ============================================================

print("\nScanning image folders...")

image_paths = {}

for folder_number in range(1, 13):

    folder_name = (
        f"images_{folder_number:03d}"
    )

    image_folder = os.path.join(
        IMAGE_ROOT,
        folder_name,
        "images"
    )

    if not os.path.exists(
        image_folder
    ):

        print(
            "Warning: folder not found:",
            image_folder
        )

        continue

    for filename in os.listdir(
        image_folder
    ):

        if filename.lower().endswith(
            (
                ".png",
                ".jpg",
                ".jpeg"
            )
        ):

            image_paths[
                filename
            ] = os.path.join(
                image_folder,
                filename
            )


print(
    "Images indexed:",
    len(image_paths)
)


# ============================================================
# 9. LOAD TRAINING AND VALIDATION CSV
# ============================================================

train_rows = read_csv_file(
    TRAIN_CSV
)

val_rows = read_csv_file(
    VAL_CSV
)

print(
    "Training images:",
    len(train_rows)
)

print(
    "Validation images:",
    len(val_rows)
)


# ============================================================
# 10. DATASET CLASS
# ============================================================

class ChestXrayDataset(Dataset):

    def __init__(
        self,
        rows,
        transform=None
    ):

        self.rows = rows

        self.transform = transform


    def __len__(self):

        return len(
            self.rows
        )


    def __getitem__(
        self,
        index
    ):

        row = self.rows[index]

        image_name = row[
            "Image Index"
        ]

        image_path = image_paths.get(
            image_name
        )

        if image_path is None:

            raise FileNotFoundError(
                f"Image not found: "
                f"{image_name}"
            )

        image = Image.open(
            image_path
        ).convert("RGB")

        if self.transform is not None:

            image = self.transform(
                image
            )

        labels = torch.tensor(
            [
                float(row[target])
                for target in TARGETS
            ],
            dtype=torch.float32
        )

        return image, labels


# ============================================================
# 11. CREATE DATASETS
# ============================================================

train_dataset = ChestXrayDataset(
    train_rows,
    transform=transform
)

val_dataset = ChestXrayDataset(
    val_rows,
    transform=transform
)


# ============================================================
# 12. CREATE DATALOADERS
# ============================================================

train_loader = DataLoader(

    train_dataset,

    batch_size=BATCH_SIZE,

    shuffle=True,

    num_workers=NUM_WORKERS,

    pin_memory=True
)

val_loader = DataLoader(

    val_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False,

    num_workers=NUM_WORKERS,

    pin_memory=True
)


print(
    "\nTraining batches:",
    len(train_loader)
)

print(
    "Validation batches:",
    len(val_loader)
)


# ============================================================
# 13. CALCULATE CLASS WEIGHTS
# ============================================================

print("\nCalculating class imbalance weights...")

pos_weights = []

for disease in TARGETS:

    positive_count = sum(
        float(row[disease])
        for row in train_rows
    )

    negative_count = (
        len(train_rows)
        - positive_count
    )

    weight = (
        negative_count
        / positive_count
    )

    pos_weights.append(
        weight
    )

    print(
        f"{disease}: "
        f"positive={int(positive_count)}, "
        f"negative={int(negative_count)}, "
        f"pos_weight={weight:.2f}"
    )


pos_weight = torch.tensor(
    pos_weights,
    dtype=torch.float32
).to(device)


# ============================================================
# 14. CREATE ViT-B/16
# ============================================================

print("\nLoading pretrained ViT-B/16...")

weights = ViT_B_16_Weights.DEFAULT

model = vit_b_16(
    weights=weights
)


# ============================================================
# 15. REPLACE CLASSIFICATION HEAD
# ============================================================

in_features = (
    model.heads.head.in_features
)

model.heads.head = nn.Linear(
    in_features,
    NUM_CLASSES
)

model = model.to(device)


print(
    "ViT-B/16 model loaded."
)

print(
    "Output classes:",
    NUM_CLASSES
)


# ============================================================
# 16. LOSS FUNCTION
# ============================================================

criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)


# ============================================================
# 17. OPTIMIZER
# ============================================================

optimizer = torch.optim.AdamW(

    model.parameters(),

    lr=LEARNING_RATE,

    weight_decay=1e-4
)


# ============================================================
# 18. MIXED PRECISION
# ============================================================

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=torch.cuda.is_available()
)


# ============================================================
# 19. CHECKPOINT / RESUME
# ============================================================

start_epoch = 0

best_val_loss = float("inf")


if os.path.exists(
    LAST_MODEL_PATH
):

    print(
        "\nPrevious checkpoint found."
    )

    print(
        "Loading:",
        LAST_MODEL_PATH
    )

    checkpoint = torch.load(
        LAST_MODEL_PATH,
        map_location=device
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    optimizer.load_state_dict(
        checkpoint[
            "optimizer_state_dict"
        ]
    )

    if "scaler_state_dict" in checkpoint:

        scaler.load_state_dict(
            checkpoint[
                "scaler_state_dict"
            ]
        )

    # IMPORTANT:
    # checkpoint["epoch"] is zero-based.
    # Therefore +1 gives the next epoch index.

    completed_epoch = (
        checkpoint["epoch"]
    )

    start_epoch = (
        completed_epoch + 1
    )

    best_val_loss = checkpoint.get(
        "best_val_loss",
        checkpoint.get(
            "val_loss",
            float("inf")
        )
    )

    print(
        "Last completed epoch:",
        completed_epoch + 1
    )

    print(
        "Next epoch:",
        start_epoch + 1
    )

    print(
        "Previous best validation loss:",
        best_val_loss
    )


else:

    print(
        "\nNo previous checkpoint found."
    )

    print(
        "Starting from Epoch 1."
    )


# ============================================================
# 20. CHECK WHETHER TRAINING IS ALREADY COMPLETE
# ============================================================

if start_epoch >= NUM_EPOCHS:

    print(
        "\nTraining is already complete."
    )

    print(
        "Best model:",
        BEST_MODEL_PATH
    )

    raise SystemExit


# ============================================================
# 21. START TRAINING
# ============================================================

print("\n" + "=" * 70)
print("Starting training")
print("=" * 70)


for epoch in range(
    start_epoch,
    NUM_EPOCHS
):

    print(
        f"\nEpoch {epoch + 1}/{NUM_EPOCHS}"
    )

    print("-" * 70)


    # ========================================================
    # TRAINING
    # ========================================================

    model.train()

    running_train_loss = 0.0


    train_progress = tqdm(
        train_loader,
        desc="Training",
        leave=True
    )


    for images, labels in train_progress:

        images = images.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )


        optimizer.zero_grad(
            set_to_none=True
        )


        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=torch.cuda.is_available()
        ):

            outputs = model(
                images
            )

            loss = criterion(
                outputs,
                labels
            )


        scaler.scale(
            loss
        ).backward()


        scaler.step(
            optimizer
        )


        scaler.update()


        running_train_loss += (
            loss.item()
            * images.size(0)
        )


        train_progress.set_postfix(
            loss=f"{loss.item():.4f}"
        )


    train_loss = (
        running_train_loss
        / len(train_dataset)
    )


    # ========================================================
    # VALIDATION
    # ========================================================

    model.eval()

    running_val_loss = 0.0


    with torch.no_grad():

        val_progress = tqdm(
            val_loader,
            desc="Validation",
            leave=True
        )


        for images, labels in val_progress:

            images = images.to(
                device,
                non_blocking=True
            )

            labels = labels.to(
                device,
                non_blocking=True
            )


            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=torch.cuda.is_available()
            ):

                outputs = model(
                    images
                )

                loss = criterion(
                    outputs,
                    labels
                )


            running_val_loss += (
                loss.item()
                * images.size(0)
            )


            val_progress.set_postfix(
                loss=f"{loss.item():.4f}"
            )


    val_loss = (
        running_val_loss
        / len(val_dataset)
    )


    print(
        f"\nTraining Loss:   "
        f"{train_loss:.4f}"
    )

    print(
        f"Validation Loss: "
        f"{val_loss:.4f}"
    )


    # ========================================================
    # SAVE LAST CHECKPOINT
    # ========================================================

    current_best = min(
        best_val_loss,
        val_loss
    )

    checkpoint = {

        "epoch": epoch,

        "model_state_dict":
            model.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict(),

        "scaler_state_dict":
            scaler.state_dict(),

        "train_loss":
            train_loss,

        "val_loss":
            val_loss,

        "best_val_loss":
            current_best
    }


    torch.save(
        checkpoint,
        LAST_MODEL_PATH
    )


    print(
        "Last checkpoint saved."
    )


    # ========================================================
    # SAVE BEST MODEL
    # ========================================================

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        checkpoint[
            "best_val_loss"
        ] = best_val_loss

        torch.save(
            checkpoint,
            BEST_MODEL_PATH
        )

        print(
            "★ New best model saved!"
        )

        print(
            "Best validation loss:",
            f"{best_val_loss:.4f}"
        )

    else:

        print(
            "No improvement."
        )


# ============================================================
# 22. TRAINING COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("ViT-B/16 Training Completed")
print("=" * 70)

print(
    "\nBest model:",
    BEST_MODEL_PATH
)

print(
    "Last checkpoint:",
    LAST_MODEL_PATH
)

print(
    "Best validation loss:",
    best_val_loss
)