
import os
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import vit_b_16
from PIL import Image
from tqdm import tqdm

from src.config import (
    CHECKPOINTS_DIR,
    IMAGE_ROOT,
    TARGETS,
    VAL_CSV,
    VAL_RESULTS_DIR,
)


# =========================================================
# 1. PATHS AND SETTINGS
# =========================================================

VAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_ROOT = str(IMAGE_ROOT)
VAL_CSV = str(VAL_CSV)

BEST_MODEL_PATH = str(
    CHECKPOINTS_DIR / "best_vit_b16.pth"
)

LAST_MODEL_PATH = str(
    CHECKPOINTS_DIR / "last_vit_b16.pth"
)

METRICS_PATH = str(
    VAL_RESULTS_DIR / "vit_validation_metrics.csv"
)

PREDICTIONS_PATH = str(
    VAL_RESULTS_DIR / "vit_validation_predictions.csv"
)

BATCH_SIZE = 8
THRESHOLD = 0.5

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 65)
print("ViT-B/16 Validation Evaluation")
print("=" * 65)
print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# =========================================================
# 2. READ CSV WITHOUT PANDAS
# =========================================================

def read_csv_file(path):
    with open(
        path, "r", encoding="utf-8-sig", newline=""
    ) as file:
        return list(csv.DictReader(file))


val_rows = read_csv_file(VAL_CSV)

print("Validation images:", len(val_rows))


# =========================================================
# 3. INDEX THE IMAGE FILES
# =========================================================

print("\nIndexing image folders...")

image_paths = {}

for folder_number in range(1, 13):
    folder = f"images_{folder_number:03d}"
    image_folder = os.path.join(
        IMAGE_ROOT, folder, "images"
    )

    if not os.path.isdir(image_folder):
        print("Warning: folder not found:", image_folder)
        continue

    for filename in os.listdir(image_folder):
        if filename.lower().endswith(
            (".png", ".jpg", ".jpeg")
        ):
            image_paths[filename] = os.path.join(
                image_folder, filename
            )

print("Indexed images:", len(image_paths))


# =========================================================
# 4. SAME PREPROCESSING AS TRAINING
# =========================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# =========================================================
# 5. VALIDATION DATASET
# =========================================================

class ChestXrayDataset(Dataset):
    def __init__(self, rows, transform=None):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        name = row["Image Index"]

        path = image_paths.get(name)

        if path is None:
            raise FileNotFoundError(
                f"Could not find image: {name}"
            )

        with Image.open(path) as source:
            image = source.convert("RGB")

        if self.transform:
            image = self.transform(image)

        labels = torch.tensor(
            [float(row[target]) for target in TARGETS],
            dtype=torch.float32
        )

        return image, labels


val_dataset = ChestXrayDataset(
    val_rows, transform=transform
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)


# =========================================================
# 6. LOAD THE SAVED ViT MODEL
# =========================================================

checkpoint_path = BEST_MODEL_PATH

if not os.path.exists(checkpoint_path):
    print(
        "\nWARNING: Best checkpoint not found."
    )

    if os.path.exists(LAST_MODEL_PATH):
        checkpoint_path = LAST_MODEL_PATH
        print("Using last checkpoint instead:", checkpoint_path)
    else:
        raise FileNotFoundError(
            "Neither best_vit_b16.pth nor "
            "last_vit_b16.pth was found. "
            "Do not retrain yet; check the folder first."
        )

print("\nLoading checkpoint:", checkpoint_path)

model = vit_b_16(weights=None)

model.heads.head = nn.Linear(
    model.heads.head.in_features,
    len(TARGETS)
)

checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=False
)

if "model_state_dict" in checkpoint:
    model.load_state_dict(checkpoint["model_state_dict"])
else:
    model.load_state_dict(checkpoint)

if "epoch" in checkpoint:
    print("Checkpoint epoch:", checkpoint["epoch"] + 1)

if "best_val_loss" in checkpoint:
    print(
        "Best validation loss:",
        checkpoint["best_val_loss"]
    )

model = model.to(device)
model.eval()


# =========================================================
# 7. GET PREDICTIONS AND PROBABILITIES
# =========================================================

print("\nRunning validation...")

all_labels = [[] for _ in TARGETS]
all_probs = [[] for _ in TARGETS]

with torch.no_grad():
    for images, labels in tqdm(
        val_loader, desc="Evaluating"
    ):
        images = images.to(
            device, non_blocking=True
        )

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=(device.type == "cuda")
        ):
            logits = model(images)

        probabilities = torch.sigmoid(logits)

        labels_list = labels.tolist()
        probs_list = probabilities.cpu().tolist()

        for row_labels, row_probs in zip(
            labels_list, probs_list
        ):
            for j in range(len(TARGETS)):
                all_labels[j].append(
                    int(row_labels[j])
                )
                all_probs[j].append(
                    float(row_probs[j])
                )


# =========================================================
# 8. METRIC FUNCTIONS
# =========================================================

def safe_divide(numerator, denominator):
    if denominator == 0:
        return 0.0
    return numerator / denominator


def calculate_auc(labels, scores):
    """ROC-AUC using ranks, with ties given average ranks."""

    positives = sum(labels)
    negatives = len(labels) - positives

    if positives == 0 or negatives == 0:
        return float("nan")

    ordered = sorted(
        zip(scores, labels),
        key=lambda item: item[0]
    )

    rank_sum_positives = 0.0
    i = 0

    while i < len(ordered):
        j = i + 1

        while (
            j < len(ordered)
            and ordered[j][0] == ordered[i][0]
        ):
            j += 1

        # Ranks are one-based.
        average_rank = ((i + 1) + j) / 2.0

        group_positive_count = sum(
            label for _, label in ordered[i:j]
        )

        rank_sum_positives += (
            group_positive_count * average_rank
        )

        i = j

    return (
        rank_sum_positives
        - positives * (positives + 1) / 2.0
    ) / (positives * negatives)


def calculate_average_precision(labels, scores):
    """Non-interpolated PR-AUC / average precision."""

    positives = sum(labels)

    if positives == 0:
        return float("nan")

    ordered = sorted(
        zip(scores, labels),
        key=lambda item: item[0],
        reverse=True
    )

    true_positives = 0
    processed = 0
    previous_recall = 0.0
    average_precision = 0.0
    i = 0

    while i < len(ordered):
        j = i + 1

        while (
            j < len(ordered)
            and ordered[j][0] == ordered[i][0]
        ):
            j += 1

        group = ordered[i:j]
        true_positives += sum(
            label for _, label in group
        )
        processed += len(group)

        precision = true_positives / processed
        recall = true_positives / positives

        average_precision += (
            recall - previous_recall
        ) * precision

        previous_recall = recall
        i = j

    return average_precision


# =========================================================
# 9. CALCULATE EACH DISEASE'S METRICS
# =========================================================

results = []

for j, disease in enumerate(TARGETS):
    labels = all_labels[j]
    scores = all_probs[j]

    predictions = [
        1 if score >= THRESHOLD else 0
        for score in scores
    ]

    tp = sum(
        1 for y, p in zip(labels, predictions)
        if y == 1 and p == 1
    )

    tn = sum(
        1 for y, p in zip(labels, predictions)
        if y == 0 and p == 0
    )

    fp = sum(
        1 for y, p in zip(labels, predictions)
        if y == 0 and p == 1
    )

    fn = sum(
        1 for y, p in zip(labels, predictions)
        if y == 1 and p == 0
    )

    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    specificity = safe_divide(tn, tn + fp)

    f1 = safe_divide(
        2 * precision * recall,
        precision + recall
    )

    roc_auc = calculate_auc(labels, scores)

    pr_auc = calculate_average_precision(
        labels, scores
    )

    result = {
        "Condition": disease,
        "Precision": precision,
        "Recall": recall,
        "Specificity": specificity,
        "F1": f1,
        "ROC_AUC": roc_auc,
        "PR_AUC_AP": pr_auc,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "Positive_Count": sum(labels),
        "Threshold": THRESHOLD
    }

    results.append(result)


# =========================================================
# 10. MACRO AVERAGES
# =========================================================

macro = {
    "Condition": "Macro Average"
}

for metric in [
    "Precision",
    "Recall",
    "Specificity",
    "F1",
    "ROC_AUC",
    "PR_AUC_AP"
]:
    values = [
        result[metric]
        for result in results
        if result[metric] == result[metric]
    ]

    macro[metric] = (
        sum(values) / len(values)
        if values else float("nan")
    )

results.append(macro)


# =========================================================
# 11. PRINT RESULTS
# =========================================================

print("\n" + "=" * 100)
print("ViT-B/16 VALIDATION METRICS")
print("Decision threshold:", THRESHOLD)
print("=" * 100)

for result in results:
    print(f"\n{result['Condition']}")

    for metric in [
        "Precision",
        "Recall",
        "Specificity",
        "F1",
        "ROC_AUC",
        "PR_AUC_AP"
    ]:
        value = result.get(metric, float("nan"))

        if isinstance(value, (int, float)):
            print(f"  {metric}: {value:.4f}")

    if "TP" in result:
        print(
            f"  TP={result['TP']} "
            f"TN={result['TN']} "
            f"FP={result['FP']} "
            f"FN={result['FN']}"
        )


# =========================================================
# 12. SAVE METRICS SO OUTPUT IS NOT LOST
# =========================================================

metric_fields = [
    "Condition",
    "Precision",
    "Recall",
    "Specificity",
    "F1",
    "ROC_AUC",
    "PR_AUC_AP",
    "TP",
    "TN",
    "FP",
    "FN",
    "Positive_Count",
    "Threshold"
]

with open(
    METRICS_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as file:
    writer = csv.DictWriter(
        file, fieldnames=metric_fields
    )
    writer.writeheader()

    for result in results:
        writer.writerow({
            field: result.get(field, "")
            for field in metric_fields
        })


# Save individual image scores for future analysis.
prediction_fields = ["Image Index"]

for target in TARGETS:
    prediction_fields.extend([
        f"{target}_true",
        f"{target}_probability",
        f"{target}_prediction"
    ])

with open(
    PREDICTIONS_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as file:
    writer = csv.DictWriter(
        file, fieldnames=prediction_fields
    )
    writer.writeheader()

    for i, row in enumerate(val_rows):
        output_row = {
            "Image Index": row["Image Index"]
        }

        for j, target in enumerate(TARGETS):
            output_row[f"{target}_true"] = all_labels[j][i]
            output_row[f"{target}_probability"] = (
                f"{all_probs[j][i]:.8f}"
            )
            output_row[f"{target}_prediction"] = (
                1 if all_probs[j][i] >= THRESHOLD else 0
            )

        writer.writerow(output_row)


print("\n" + "=" * 65)
print("Evaluation completed.")
print("Metrics saved to:", METRICS_PATH)
print("Predictions saved to:", PREDICTIONS_PATH)
print("=" * 65)
