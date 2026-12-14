import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.models import (
    densenet121,
    DenseNet121_Weights
)

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

from src.config import (
    CHECKPOINTS_DIR,
    IMAGE_ROOT,
    TARGETS,
    VAL_CSV,
    VAL_RESULTS_DIR,
)


# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

VAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

VAL_CSV = str(VAL_CSV)
MODEL_PATH = str(CHECKPOINTS_DIR / "best_densenet121.pth")
IMAGE_ROOT = str(IMAGE_ROOT)

BATCH_SIZE = 16


# ============================================================
# 2. DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("=" * 60)
print("DenseNet-121 Validation")
print("=" * 60)

print("\nDevice:", device)

if torch.cuda.is_available():
    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )


# ============================================================
# 3. IMAGE TRANSFORMATION
# ============================================================

from torchvision import transforms

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# 4. INDEX ALL IMAGE PATHS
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
# 5. LOAD VALIDATION CSV
# ============================================================

val_df = pd.read_csv(
    VAL_CSV
)

print(
    "Validation images:",
    len(val_df)
)


# ============================================================
# 6. DATASET CLASS
# ============================================================

class ChestXrayValidationDataset(
    Dataset
):

    def __init__(
        self,
        dataframe,
        transform=None
    ):

        self.dataframe = (
            dataframe.reset_index(
                drop=True
            )
        )

        self.transform = transform

    def __len__(self):

        return len(
            self.dataframe
        )

    def __getitem__(
        self,
        index
    ):

        row = self.dataframe.iloc[
            index
        ]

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
            row[TARGETS]
            .values
            .astype("float32")
        )

        return image, labels


# ============================================================
# 7. CREATE VALIDATION DATALOADER
# ============================================================

val_dataset = (
    ChestXrayValidationDataset(
        val_df,
        transform=transform
    )
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)

print(
    "Validation batches:",
    len(val_loader)
)


# ============================================================
# 8. LOAD DENSENET-121
# ============================================================

print("\nLoading DenseNet-121...")

model = densenet121(
    weights=None
)

model.classifier = nn.Linear(
    model.classifier.in_features,
    len(TARGETS)
)


# ============================================================
# 9. LOAD TRAINED CHECKPOINT
# ============================================================

print(
    "Loading checkpoint..."
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)

model.load_state_dict(
    checkpoint[
        "model_state_dict"
    ]
)

model = model.to(device)

model.eval()

print(
    "Checkpoint loaded successfully."
)

if "epoch" in checkpoint:

    print(
        "Checkpoint epoch:",
        checkpoint["epoch"]
    )

if "val_loss" in checkpoint:

    print(
        "Checkpoint validation loss:",
        checkpoint["val_loss"]
    )


# ============================================================
# 10. RUN VALIDATION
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

        outputs = model(
            images
        )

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
                f"Processed "
                f"{batch_index + 1}/"
                f"{len(val_loader)} batches"
            )


# ============================================================
# 11. COMBINE ALL PREDICTIONS
# ============================================================

y_true = np.vstack(
    all_labels
)

y_prob = np.vstack(
    all_probabilities
)

print(
    "\nValidation processing complete."
)

print(
    "Ground truth shape:",
    y_true.shape
)

print(
    "Prediction shape:",
    y_prob.shape
)


# ============================================================
# 12. CONVERT PROBABILITIES TO BINARY PREDICTIONS
# ============================================================

THRESHOLD = 0.5

y_pred = (
    y_prob >= THRESHOLD
).astype(int)


# ============================================================
# 13. CALCULATE METRICS
# ============================================================

print("\n" + "=" * 60)
print("DenseNet-121 Validation Results")
print("=" * 60)

all_results = []


for class_index, disease in enumerate(
    TARGETS
):

    true = y_true[
        :, class_index
    ].astype(int)

    pred = y_pred[
        :, class_index
    ]

    prob = y_prob[
        :, class_index
    ]

    # --------------------------------------------------------
    # Confusion matrix components
    # --------------------------------------------------------

    TP = np.sum(
        (true == 1) &
        (pred == 1)
    )

    TN = np.sum(
        (true == 0) &
        (pred == 0)
    )

    FP = np.sum(
        (true == 0) &
        (pred == 1)
    )

    FN = np.sum(
        (true == 1) &
        (pred == 0)
    )

    # --------------------------------------------------------
    # Precision
    # --------------------------------------------------------

    precision = precision_score(
        true,
        pred,
        zero_division=0
    )

    # --------------------------------------------------------
    # Recall / Sensitivity
    # --------------------------------------------------------

    recall = recall_score(
        true,
        pred,
        zero_division=0
    )

    # --------------------------------------------------------
    # Specificity
    # --------------------------------------------------------

    specificity = TN / (
        TN + FP
    ) if (
        TN + FP
    ) > 0 else 0

    # --------------------------------------------------------
    # F1
    # --------------------------------------------------------

    f1 = f1_score(
        true,
        pred,
        zero_division=0
    )

    # --------------------------------------------------------
    # AUROC
    # --------------------------------------------------------

    try:

        auroc = roc_auc_score(
            true,
            prob
        )

    except ValueError:

        auroc = float("nan")

    # --------------------------------------------------------
    # AUPRC
    # --------------------------------------------------------

    try:

        auprc = average_precision_score(
            true,
            prob
        )

    except ValueError:

        auprc = float("nan")

    # --------------------------------------------------------
    # Store results
    # --------------------------------------------------------

    all_results.append({

        "Disease": disease,

        "Precision": precision,

        "Recall": recall,

        "Specificity": specificity,

        "F1": f1,

        "AUROC": auroc,

        "AUPRC": auprc,

        "TP": TP,

        "TN": TN,

        "FP": FP,

        "FN": FN
    })

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print(
        f"\n{disease}:"
    )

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
        f"TP: {TP}  "
        f"TN: {TN}  "
        f"FP: {FP}  "
        f"FN: {FN}"
    )


# ============================================================
# 14. MACRO AVERAGES
# ============================================================

results_df = pd.DataFrame(
    all_results
)

macro_precision = results_df[
    "Precision"
].mean()

macro_recall = results_df[
    "Recall"
].mean()

macro_specificity = results_df[
    "Specificity"
].mean()

macro_f1 = results_df[
    "F1"
].mean()

macro_auroc = results_df[
    "AUROC"
].mean()

macro_auprc = results_df[
    "AUPRC"
].mean()


print("\n" + "=" * 60)
print("Macro Average")
print("=" * 60)

print(
    f"Precision:    "
    f"{macro_precision:.4f}"
)

print(
    f"Recall:       "
    f"{macro_recall:.4f}"
)

print(
    f"Specificity:  "
    f"{macro_specificity:.4f}"
)

print(
    f"F1 Score:     "
    f"{macro_f1:.4f}"
)

print(
    f"AUROC:        "
    f"{macro_auroc:.4f}"
)

print(
    f"AUPRC:        "
    f"{macro_auprc:.4f}"
)


# ============================================================
# 15. SAVE RESULTS
# ============================================================

RESULTS_PATH = str(
    VAL_RESULTS_DIR / "densenet_validation_results.csv"
)

results_df.to_csv(
    RESULTS_PATH,
    index=False
)

print("\n" + "=" * 60)
print("Validation completed.")
print("=" * 60)

print(
    "Results saved to:"
)

print(
    RESULTS_PATH
)