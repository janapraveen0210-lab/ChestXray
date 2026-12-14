import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn as nn
import numpy as np

from torchvision.models import resnet50, ResNet50_Weights
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from src.config import CHECKPOINTS_DIR, TARGETS
from src.data.dataset import val_loader


# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = str(CHECKPOINTS_DIR / "best_resnet50.pth")

NUM_CLASSES = len(TARGETS)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

THRESHOLD = 0.5


# ============================================================
# DEVICE INFORMATION
# ============================================================

print("=" * 60)
print("ResNet-50 Evaluation")
print("=" * 60)

print("\nDevice:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ============================================================
# LOAD RESNET-50
# ============================================================

print("\nLoading ResNet-50...")

model = resnet50(weights=None)

# Replace the original 1000-class ImageNet classifier
# with our 4 disease outputs.
model.fc = nn.Linear(
    model.fc.in_features,
    NUM_CLASSES
)


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

print("Loading trained weights...")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

# Support both common checkpoint formats:
# 1. torch.save(model.state_dict(), path)
# 2. torch.save({"model_state_dict": model.state_dict()}, path)

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    model.load_state_dict(checkpoint["model_state_dict"])
else:
    model.load_state_dict(checkpoint)


model = model.to(DEVICE)
model.eval()

print("Model loaded successfully.")


# ============================================================
# COLLECT PREDICTIONS
# ============================================================

print("\nRunning evaluation on validation set...")
print("Please wait...\n")

all_labels = []
all_probabilities = []


with torch.no_grad():

    for batch_index, (images, labels) in enumerate(val_loader):

        images = images.to(DEVICE, non_blocking=True)

        # Forward pass
        outputs = model(images)

        # Convert logits into probabilities
        probabilities = torch.sigmoid(outputs)

        all_labels.append(
            labels.cpu().numpy()
        )

        all_probabilities.append(
            probabilities.cpu().numpy()
        )

        if (batch_index + 1) % 100 == 0:
            print(
                f"Evaluated batch "
                f"{batch_index + 1}/{len(val_loader)}"
            )


# ============================================================
# CONVERT RESULTS TO NUMPY ARRAYS
# ============================================================

y_true = np.concatenate(
    all_labels,
    axis=0
)

y_prob = np.concatenate(
    all_probabilities,
    axis=0
)

# Convert probabilities into binary predictions
y_pred = (y_prob >= THRESHOLD).astype(int)


print("\nEvaluation completed.")

print("Number of validation images:", len(y_true))
print("Prediction shape:", y_pred.shape)


# ============================================================
# CALCULATE METRICS
# ============================================================

print("\n")
print("=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)


for i, disease in enumerate(TARGETS):

    true_labels = y_true[:, i]
    predicted_labels = y_pred[:, i]
    probabilities = y_prob[:, i]

    # Precision
    precision = precision_score(
        true_labels,
        predicted_labels,
        zero_division=0
    )

    # Recall / Sensitivity
    recall = recall_score(
        true_labels,
        predicted_labels,
        zero_division=0
    )

    # F1
    f1 = f1_score(
        true_labels,
        predicted_labels,
        zero_division=0
    )

    # Confusion matrix
    cm = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    # Specificity
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    # AUROC
    try:
        auroc = roc_auc_score(
            true_labels,
            probabilities
        )
    except ValueError:
        auroc = float("nan")

    # AUPRC
    try:
        auprc = average_precision_score(
            true_labels,
            probabilities
        )
    except ValueError:
        auprc = float("nan")


    # --------------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------------

    print(f"\n{disease}")
    print("-" * 40)

    print(f"Precision     : {precision:.4f}")
    print(f"Recall        : {recall:.4f}")
    print(f"Specificity   : {specificity:.4f}")
    print(f"F1-score      : {f1:.4f}")
    print(f"AUROC         : {auroc:.4f}")
    print(f"AUPRC         : {auprc:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    print(
        f"\nTN={tn}, FP={fp}, FN={fn}, TP={tp}"
    )


# ============================================================
# MACRO-AVERAGED METRICS
# ============================================================

print("\n")
print("=" * 60)
print("MACRO-AVERAGED PERFORMANCE")
print("=" * 60)


macro_precision = precision_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

macro_recall = recall_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

macro_auroc = roc_auc_score(
    y_true,
    y_prob,
    average="macro"
)

macro_auprc = average_precision_score(
    y_true,
    y_prob,
    average="macro"
)


print(f"\nMacro Precision : {macro_precision:.4f}")
print(f"Macro Recall    : {macro_recall:.4f}")
print(f"Macro F1        : {macro_f1:.4f}")
print(f"Macro AUROC     : {macro_auroc:.4f}")
print(f"Macro AUPRC     : {macro_auprc:.4f}")


# ============================================================
# END
# ============================================================

print("\n")
print("=" * 60)
print("ResNet-50 evaluation completed.")
print("=" * 60)