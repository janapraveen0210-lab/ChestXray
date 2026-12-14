import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn as nn
import numpy as np
import pandas as pd

from PIL import Image

from torch.utils.data import Dataset, DataLoader

from torchvision import transforms
from torchvision.models import resnet50

from src.config import CHECKPOINTS_DIR, IMAGE_ROOT, TARGETS, VAL_CSV


# ============================================================
# PATHS
# ============================================================

VAL_CSV = str(VAL_CSV)
MODEL_PATH = str(CHECKPOINTS_DIR / "best_resnet50.pth")
IMAGE_ROOT = str(IMAGE_ROOT)


# ============================================================
# TARGET LABELS
# ============================================================

NUM_CLASSES = len(TARGETS)

THRESHOLD = 0.5


# ============================================================
# IMAGE TRANSFORMATION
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
# DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("=" * 60)
print("ResNet-50 Validation")
print("=" * 60)

print("\nDevice:", device)

if torch.cuda.is_available():

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )


# ============================================================
# CHECK PATHS
# ============================================================

print("\nChecking paths...")

print("Validation CSV:")
print(VAL_CSV)

print("\nModel checkpoint:")
print(MODEL_PATH)

print("\nImage dataset:")
print(IMAGE_ROOT)


if not os.path.exists(VAL_CSV):

    raise FileNotFoundError(
        f"\nValidation CSV not found:\n{VAL_CSV}"
    )


if not os.path.exists(MODEL_PATH):

    raise FileNotFoundError(
        f"\nModel checkpoint not found:\n{MODEL_PATH}"
    )


if not os.path.exists(IMAGE_ROOT):

    raise FileNotFoundError(
        f"\nImage dataset not found:\n{IMAGE_ROOT}"
    )


print("\nAll required paths found.")


# ============================================================
# LOAD VALIDATION CSV
# ============================================================

print("\nLoading validation CSV...")

val_df = pd.read_csv(
    VAL_CSV
)

print(
    "Validation images:",
    len(val_df)
)


# ============================================================
# CREATE IMAGE INDEX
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
# VALIDATION DATASET
# ============================================================

class ChestXrayValidationDataset(
    Dataset
):

    def __init__(
        self,
        dataframe,
        image_paths,
        transform=None
    ):

        self.dataframe = dataframe.reset_index(
            drop=True
        )

        self.image_paths = image_paths

        self.transform = transform

    def __len__(self):

        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        image_name = row["Image Index"]

        image_path = self.image_paths.get(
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
# CREATE VALIDATION LOADER
# ============================================================

val_dataset = ChestXrayValidationDataset(
    dataframe=val_df,
    image_paths=image_paths,
    transform=transform
)

val_loader = DataLoader(
    val_dataset,
    batch_size=16,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)

print(
    "\nValidation DataLoader ready."
)

print(
    "Validation batches:",
    len(val_loader)
)


# ============================================================
# LOAD RESNET-50
# ============================================================

print("\n" + "=" * 60)
print("Loading ResNet-50")
print("=" * 60)

model = resnet50(
    weights=None
)

model.fc = nn.Linear(
    model.fc.in_features,
    NUM_CLASSES
)


# ============================================================
# LOAD CHECKPOINT
# ============================================================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(device)

model.eval()

print("ResNet-50 checkpoint loaded.")

print(
    "Checkpoint epoch:",
    checkpoint.get(
        "epoch",
        "Unknown"
    )
)

print(
    "Checkpoint validation loss:",
    checkpoint.get(
        "val_loss",
        "Unknown"
    )
)


# ============================================================
# BINARY METRICS
# ============================================================

def calculate_binary_metrics(
    y_true,
    y_pred
):

    tp = np.sum(
        (y_true == 1) &
        (y_pred == 1)
    )

    tn = np.sum(
        (y_true == 0) &
        (y_pred == 0)
    )

    fp = np.sum(
        (y_true == 0) &
        (y_pred == 1)
    )

    fn = np.sum(
        (y_true == 1) &
        (y_pred == 0)
    )

    # Precision
    if tp + fp > 0:

        precision = (
            tp / (tp + fp)
        )

    else:

        precision = 0.0


    # Recall / Sensitivity
    if tp + fn > 0:

        recall = (
            tp / (tp + fn)
        )

    else:

        recall = 0.0


    # Specificity
    if tn + fp > 0:

        specificity = (
            tn / (tn + fp)
        )

    else:

        specificity = 0.0


    # F1
    if precision + recall > 0:

        f1 = (
            2
            * precision
            * recall
            / (precision + recall)
        )

    else:

        f1 = 0.0


    return (
        precision,
        recall,
        specificity,
        f1,
        tp,
        tn,
        fp,
        fn
    )


# ============================================================
# AUROC
# ============================================================

def calculate_auroc(
    y_true,
    y_score
):

    y_true = np.asarray(
        y_true
    )

    y_score = np.asarray(
        y_score
    )

    positives = np.sum(
        y_true == 1
    )

    negatives = np.sum(
        y_true == 0
    )

    if positives == 0 or negatives == 0:

        return 0.0

    # Sort scores from highest
    # probability to lowest
    order = np.argsort(
        -y_score
    )

    sorted_true = y_true[
        order
    ]

    cumulative_positives = np.cumsum(
        sorted_true == 1
    )

    negative_positions = (
        sorted_true == 0
    )

    rank_sum = np.sum(
        cumulative_positives[
            negative_positions
        ]
    )

    auroc = (
        rank_sum
        / (positives * negatives)
    )

    return float(auroc)


# ============================================================
# AUPRC
# ============================================================

def calculate_auprc(
    y_true,
    y_score
):

    y_true = np.asarray(
        y_true
    )

    y_score = np.asarray(
        y_score
    )

    positives = np.sum(
        y_true == 1
    )

    if positives == 0:

        return 0.0

    # Sort by prediction probability
    order = np.argsort(
        -y_score
    )

    sorted_true = y_true[
        order
    ]

    tp = np.cumsum(
        sorted_true == 1
    )

    fp = np.cumsum(
        sorted_true == 0
    )

    precision = (
        tp / (tp + fp)
    )

    recall = (
        tp / positives
    )

    recall = np.concatenate(
        ([0.0], recall)
    )

    precision = np.concatenate(
        ([1.0], precision)
    )

    auprc = np.sum(
        (
            recall[1:]
            - recall[:-1]
        )
        * precision[1:]
    )

    return float(auprc)


# ============================================================
# RUN VALIDATION
# ============================================================

print("\n" + "=" * 60)
print("Running validation...")
print("=" * 60)

all_labels = []

all_probabilities = []


with torch.no_grad():

    for batch_index, (
        images,
        labels
    ) in enumerate(val_loader):

        images = images.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )

        # Forward pass
        outputs = model(
            images
        )

        # Convert logits to probabilities
        probabilities = torch.sigmoid(
            outputs
        )

        all_labels.append(
            labels.cpu().numpy()
        )

        all_probabilities.append(
            probabilities.cpu().numpy()
        )

        if (
            batch_index + 1
        ) % 100 == 0:

            print(
                f"Processed batches: "
                f"{batch_index + 1}/"
                f"{len(val_loader)}"
            )


# ============================================================
# COMBINE ALL RESULTS
# ============================================================

all_labels = np.concatenate(
    all_labels,
    axis=0
)

all_probabilities = np.concatenate(
    all_probabilities,
    axis=0
)

print(
    "\nValidation images processed:",
    len(all_labels)
)


# ============================================================
# CONVERT PROBABILITIES TO PREDICTIONS
# ============================================================

all_predictions = (
    all_probabilities >= THRESHOLD
).astype(int)


# ============================================================
# CALCULATE METRICS
# ============================================================

results = []

print("\n" + "=" * 60)
print("Validation Results")
print("=" * 60)


for class_index, disease in enumerate(
    TARGETS
):

    y_true = all_labels[
        :, class_index
    ].astype(int)

    y_score = all_probabilities[
        :, class_index
    ]

    y_pred = all_predictions[
        :, class_index
    ]


    (
        precision,
        recall,
        specificity,
        f1,
        tp,
        tn,
        fp,
        fn
    ) = calculate_binary_metrics(
        y_true,
        y_pred
    )


    auroc = calculate_auroc(
        y_true,
        y_score
    )


    auprc = calculate_auprc(
        y_true,
        y_score
    )


    results.append({
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "auroc": auroc,
        "auprc": auprc
    })


    print("\n" + "-" * 60)

    print(disease)

    print("-" * 60)

    print(
        f"Precision:    {precision:.4f}"
    )

    print(
        f"Recall:       {recall:.4f}"
    )

    print(
        f"Specificity:  {specificity:.4f}"
    )

    print(
        f"F1 Score:     {f1:.4f}"
    )

    print(
        f"AUROC:        {auroc:.4f}"
    )

    print(
        f"AUPRC:        {auprc:.4f}"
    )

    print(
        f"TP: {tp}"
    )

    print(
        f"TN: {tn}"
    )

    print(
        f"FP: {fp}"
    )

    print(
        f"FN: {fn}"
    )


# ============================================================
# MACRO AVERAGES
# ============================================================

macro_precision = np.mean([
    x["precision"]
    for x in results
])

macro_recall = np.mean([
    x["recall"]
    for x in results
])

macro_specificity = np.mean([
    x["specificity"]
    for x in results
])

macro_f1 = np.mean([
    x["f1"]
    for x in results
])

macro_auroc = np.mean([
    x["auroc"]
    for x in results
])

macro_auprc = np.mean([
    x["auprc"]
    for x in results
])


# ============================================================
# FINAL RESULTS
# ============================================================

print("\n" + "=" * 60)
print("Macro Average")
print("=" * 60)

print(
    f"Macro Precision:    {macro_precision:.4f}"
)

print(
    f"Macro Recall:       {macro_recall:.4f}"
)

print(
    f"Macro Specificity:  {macro_specificity:.4f}"
)

print(
    f"Macro F1:           {macro_f1:.4f}"
)

print(
    f"Macro AUROC:        {macro_auroc:.4f}"
)

print(
    f"Macro AUPRC:        {macro_auprc:.4f}"
)


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 60)
print("ResNet-50 validation completed.")
print("=" * 60)

print(
    "Validation images:",
    len(all_labels)
)

print(
    "Threshold:",
    THRESHOLD
)

print(
    "Checkpoint:",
    MODEL_PATH
)