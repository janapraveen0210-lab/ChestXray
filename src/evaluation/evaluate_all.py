
import os
import csv
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn as nn

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import resnet50, densenet121, vit_b_16
from tqdm import tqdm

from src.config import (
    CHECKPOINTS_DIR,
    IMAGE_ROOT,
    METADATA_CSV,
    TARGETS,
    TEST_LIST,
    TEST_RESULTS_DIR,
)


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

TEST_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_ROOT = str(IMAGE_ROOT)
METADATA_CSV = str(METADATA_CSV)
TEST_LIST = str(TEST_LIST)

BATCH_SIZE = 8
THRESHOLD = 0.5

METRICS_OUTPUT = str(
    TEST_RESULTS_DIR / "test_metrics_all_models.csv"
)

PREDICTIONS_OUTPUT = str(
    TEST_RESULTS_DIR / "test_predictions_all_models.csv"
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 70)
print("Official Test-Set Evaluation: ResNet-50, DenseNet-121, ViT-B/16")
print("=" * 70)
print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ============================================================
# 2. FIND MODEL CHECKPOINTS
# ============================================================

def find_checkpoint(candidates):
    for filename in candidates:
        path = os.path.join(str(CHECKPOINTS_DIR), filename)
        if os.path.isfile(path):
            return path

    raise FileNotFoundError(
        "Could not find any of these checkpoints:\n"
        + "\n".join(candidates)
        + "\nCheck the .pth filenames in "
        + str(CHECKPOINTS_DIR)
    )


MODEL_FILES = {
    "ResNet-50": find_checkpoint([
        "best_resnet50.pth",
        "best_resnet.pth"
    ]),

    "DenseNet-121": find_checkpoint([
        "best_densenet121.pth",
        "best_densenet.pth"
    ]),

    "ViT-B/16": find_checkpoint([
        "best_vit_b16.pth"
    ])
}

print("\nCheckpoints:")
for name, path in MODEL_FILES.items():
    print(f"{name}: {path}")


# ============================================================
# 3. READ OFFICIAL TEST LIST AND METADATA
# ============================================================

with open(
    TEST_LIST, "r", encoding="utf-8-sig"
) as file:
    test_names = [
        line.strip()
        for line in file
        if line.strip()
    ]

metadata = {}

with open(
    METADATA_CSV,
    "r",
    encoding="utf-8-sig",
    newline=""
) as file:
    reader = csv.DictReader(file)

    for row in reader:
        metadata[row["Image Index"]] = row

print("\nImages in official test list:", len(test_names))


# ============================================================
# 4. CREATE LABELS FOR THE FOUR TARGET DISEASES
# ============================================================

test_rows = []

for image_name in test_names:
    if image_name not in metadata:
        raise ValueError(
            f"Image missing from metadata: {image_name}"
        )

    row = metadata[image_name]

    finding_string = row["Finding Labels"].strip()

    # Use exact disease names, not substring matching.
    findings = set(finding_string.split("|"))

    item = {
        "Image Index": image_name
    }

    for disease in TARGETS:
        item[disease] = int(disease in findings)

    test_rows.append(item)

print("Test images with labels:", len(test_rows))

print("\nPositive labels in test set:")
for disease in TARGETS:
    count = sum(row[disease] for row in test_rows)
    print(f"{disease}: {count}")


# ============================================================
# 5. INDEX IMAGE PATHS
# ============================================================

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

missing = [
    row["Image Index"]
    for row in test_rows
    if row["Image Index"] not in image_paths
]

if missing:
    raise FileNotFoundError(
        f"{len(missing)} test images were not found. "
        f"Example: {missing[:5]}"
    )

print("Indexed images:", len(image_paths))
print("All official test images were found.")


# ============================================================
# 6. SAME IMAGE PREPROCESSING
# ============================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# 7. TEST DATASET
# ============================================================

class ChestXrayTestDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        name = row["Image Index"]

        with Image.open(image_paths[name]) as source:
            image = source.convert("RGB")

        image = transform(image)

        labels = torch.tensor(
            [float(row[disease]) for disease in TARGETS],
            dtype=torch.float32
        )

        return name, image, labels


test_dataset = ChestXrayTestDataset(test_rows)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

print("Test batches:", len(test_loader))


# ============================================================
# 8. CREATE EACH MODEL ARCHITECTURE
# ============================================================

def create_model(model_name):
    if model_name == "ResNet-50":
        model = resnet50(weights=None)
        model.fc = nn.Linear(
            model.fc.in_features, len(TARGETS)
        )

    elif model_name == "DenseNet-121":
        model = densenet121(weights=None)
        model.classifier = nn.Linear(
            model.classifier.in_features, len(TARGETS)
        )

    elif model_name == "ViT-B/16":
        model = vit_b_16(weights=None)
        model.heads.head = nn.Linear(
            model.heads.head.in_features, len(TARGETS)
        )

    else:
        raise ValueError(
            f"Unknown model: {model_name}"
        )

    return model


# ============================================================
# 9. LOAD SAVED CHECKPOINT
# ============================================================

def load_model(model_name, checkpoint_path):
    print(f"\nLoading {model_name}...")

    model = create_model(model_name)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)

    if "epoch" in checkpoint:
        print(
            "Checkpoint epoch:",
            checkpoint["epoch"] + 1
        )

    model = model.to(device)
    model.eval()

    return model


# ============================================================
# 10. METRIC FUNCTIONS
# ============================================================

def safe_divide(a, b):
    return a / b if b else 0.0


def calculate_roc_auc(labels, scores):
    positives = sum(labels)
    negatives = len(labels) - positives

    if positives == 0 or negatives == 0:
        return float("nan")

    ordered = sorted(zip(scores, labels))
    positive_rank_sum = 0.0
    i = 0

    while i < len(ordered):
        j = i + 1

        while (
            j < len(ordered)
            and ordered[j][0] == ordered[i][0]
        ):
            j += 1

        # Average rank for tied scores.
        average_rank = ((i + 1) + j) / 2.0

        group_positives = sum(
            label for _, label in ordered[i:j]
        )

        positive_rank_sum += (
            group_positives * average_rank
        )

        i = j

    return (
        positive_rank_sum
        - positives * (positives + 1) / 2.0
    ) / (positives * negatives)


def calculate_average_precision(labels, scores):
    positives = sum(labels)

    if positives == 0:
        return float("nan")

    ordered = sorted(
        zip(scores, labels),
        key=lambda item: item[0],
        reverse=True
    )

    tp = 0
    processed = 0
    previous_recall = 0.0
    ap = 0.0
    i = 0

    while i < len(ordered):
        j = i + 1

        while (
            j < len(ordered)
            and ordered[j][0] == ordered[i][0]
        ):
            j += 1

        tp += sum(label for _, label in ordered[i:j])
        processed += j - i

        precision = tp / processed
        recall = tp / positives

        ap += (recall - previous_recall) * precision
        previous_recall = recall

        i = j

    return ap


def calculate_metrics(labels, scores):
    predictions = [
        int(score >= THRESHOLD)
        for score in scores
    ]

    tp = sum(
        y == 1 and p == 1
        for y, p in zip(labels, predictions)
    )

    tn = sum(
        y == 0 and p == 0
        for y, p in zip(labels, predictions)
    )

    fp = sum(
        y == 0 and p == 1
        for y, p in zip(labels, predictions)
    )

    fn = sum(
        y == 1 and p == 0
        for y, p in zip(labels, predictions)
    )

    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    specificity = safe_divide(tn, tn + fp)

    f1 = safe_divide(
        2 * precision * recall,
        precision + recall
    )

    return {
        "Precision": precision,
        "Recall": recall,
        "Specificity": specificity,
        "F1": f1,
        "ROC_AUC": calculate_roc_auc(labels, scores),
        "PR_AUC_AP": calculate_average_precision(
            labels, scores
        ),
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "Positive_Count": sum(labels),
        "Threshold": THRESHOLD
    }


# ============================================================
# 11. EVALUATE ALL MODELS
# ============================================================

all_metric_rows = []
all_prediction_rows = []

for model_name, checkpoint_path in MODEL_FILES.items():

    model = load_model(
        model_name, checkpoint_path
    )

    collected_labels = [[] for _ in TARGETS]
    collected_scores = [[] for _ in TARGETS]
    model_predictions = []

    print(f"\nEvaluating {model_name}...")

    with torch.no_grad():
        for names, images, labels in tqdm(
            test_loader,
            desc=model_name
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

            probabilities = torch.sigmoid(logits).cpu().tolist()
            label_values = labels.tolist()

            for i, image_name in enumerate(names):
                prediction_row = {
                    "Model": model_name,
                    "Image Index": image_name
                }

                for j, disease in enumerate(TARGETS):
                    y = int(label_values[i][j])
                    score = float(probabilities[i][j])
                    pred = int(score >= THRESHOLD)

                    collected_labels[j].append(y)
                    collected_scores[j].append(score)

                    prediction_row[f"{disease}_true"] = y
                    prediction_row[f"{disease}_probability"] = (
                        f"{score:.8f}"
                    )
                    prediction_row[f"{disease}_prediction"] = pred

                model_predictions.append(prediction_row)

    # Per-disease metrics
    disease_results = []

    for j, disease in enumerate(TARGETS):
        metrics = calculate_metrics(
            collected_labels[j],
            collected_scores[j]
        )

        result = {
            "Model": model_name,
            "Condition": disease,
            **metrics
        }

        disease_results.append(result)
        all_metric_rows.append(result)

    # Macro averages: average each disease's metric equally.
    macro = {
        "Model": model_name,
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
            row[metric]
            for row in disease_results
            if not math.isnan(row[metric])
        ]

        macro[metric] = (
            sum(values) / len(values)
            if values else float("nan")
        )

    all_metric_rows.append(macro)
    all_prediction_rows.extend(model_predictions)

    print(f"\n{model_name} test metrics:")

    for result in disease_results:
        print(
            f"{result['Condition']}: "
            f"F1={result['F1']:.4f}, "
            f"ROC-AUC={result['ROC_AUC']:.4f}, "
            f"Precision={result['Precision']:.4f}, "
            f"Recall={result['Recall']:.4f}"
        )

    print(
        f"Macro: Precision={macro['Precision']:.4f}, "
        f"Recall={macro['Recall']:.4f}, "
        f"F1={macro['F1']:.4f}, "
        f"ROC-AUC={macro['ROC_AUC']:.4f}"
    )

    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# 12. SAVE METRICS AND PREDICTIONS
# ============================================================

metric_fields = [
    "Model",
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
    METRICS_OUTPUT,
    "w",
    newline="",
    encoding="utf-8"
) as file:
    writer = csv.DictWriter(
        file, fieldnames=metric_fields
    )
    writer.writeheader()
    writer.writerows(all_metric_rows)


prediction_fields = [
    "Model",
    "Image Index"
]

for disease in TARGETS:
    prediction_fields.extend([
        f"{disease}_true",
        f"{disease}_probability",
        f"{disease}_prediction"
    ])

with open(
    PREDICTIONS_OUTPUT,
    "w",
    newline="",
    encoding="utf-8"
) as file:
    writer = csv.DictWriter(
        file, fieldnames=prediction_fields
    )
    writer.writeheader()
    writer.writerows(all_prediction_rows)


print("\n" + "=" * 70)
print("OFFICIAL TEST EVALUATION COMPLETED")
print("Metrics:", METRICS_OUTPUT)
print("Predictions:", PREDICTIONS_OUTPUT)
print("=" * 70)
