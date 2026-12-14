# ChestXray: Multi-Label Thoracic Disease Classification

Multi-label chest X-ray classification on the **NIH ChestX-ray14** dataset targeting four thoracic conditions — **Pneumonia**, **Nodule**, **Mass**, and **Effusion** — comparing three pretrained vision backbones: **ResNet-50**, **DenseNet-121**, and **ViT-B/16**.

---

## Project Structure

```text
ChestXray/
├── .gitignore
├── README.md
├── requirements.txt
├── checkpoints/                          # Local .pth model weights (git-ignored)
├── data/
│   └── splits/
│       ├── train.csv                     # Patient-wise training split (69,625 images)
│       └── val.csv                       # Patient-wise validation split (16,899 images)
├── results/
│   ├── validation/
│   │   ├── densenet_validation_results.csv
│   │   ├── vit_validation_metrics.csv
│   │   └── vit_validation_predictions.csv
│   └── test/
│       ├── test_metrics_all_models.csv
│       └── test_predictions_all_models.csv
└── src/
    ├── config.py                         # Centralized paths, env overrides, and target labels
    ├── data/
    │   ├── check_dataset.py              # Quick metadata CSV sanity check
    │   ├── create_split.py               # Patient-wise 80/20 split on train_val_list.txt
    │   ├── dataset.py                    # PyTorch Dataset & DataLoaders
    │   ├── read_metadata.py              # Metadata & label distribution inspection
    │   └── visualize_dataset.py          # Sample image & label grid visualization
    ├── training/
    │   ├── train_densenet.py             # DenseNet-121 training with resume support
    │   ├── train_resnet.py               # ResNet-50 training with resume support
    │   └── train_vit.py                  # ViT-B/16 training with resume support
    ├── evaluation/
    │   ├── evaluate_all.py               # Official test-set evaluation across all 3 models
    │   ├── evaluate_resnet.py            # ResNet-50 validation evaluation (sklearn)
    │   ├── evaluate_vit.py               # ViT-B/16 validation evaluation + prediction export
    │   ├── validate_densenet.py          # DenseNet-121 validation evaluation + CSV export
    │   └── validate_resnet.py            # ResNet-50 validation evaluation (custom metrics)
    └── utils/
        └── check_gpu.py                  # PyTorch & CUDA GPU verification
```

---

## Dataset & Split Strategy

- **Source Dataset**: NIH ChestX-ray14 (`Data_Entry_2017.csv`, `train_val_list.txt`, `test_list.txt`, and `images_001/`–`images_012/`).
- **Target Classes**: `Pneumonia`, `Nodule`, `Mass`, `Effusion` (multi-label binary indicators parsed by exact token match on `Finding Labels.split("|")`).
- **Patient-Wise Splitting**: `src/data/create_split.py` filters metadata to the official `train_val_list.txt` and applies `GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)` grouped by `Patient ID` so no patient appears in both training and validation splits:
  - **Training set (`data/splits/train.csv`)**: 69,625 images
  - **Validation set (`data/splits/val.csv`)**: 16,899 images
  - **Official test set (`test_list.txt`)**: 25,596 images evaluated in `results/test/test_predictions_all_models.csv` (positive counts: Pneumonia = 555, Nodule = 1,623, Mass = 1,748, Effusion = 4,658)

---

## Training Configuration

All models initialize from default ImageNet-pretrained `torchvision` weights and replace the final classification head with a 4-output linear layer:

- **Input preprocessing**: Resize to `224 x 224`, ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`)
- **Loss function**: `BCEWithLogitsLoss` with per-class `pos_weight = negative / positive` computed on the training split to counter class imbalance
- **Optimizer**: `AdamW` (`lr=1e-4`, `weight_decay=1e-4`)
- **Schedule & Precision**: 10 epochs with CUDA Automatic Mixed Precision (`GradScaler` + `autocast`), saving both `best_*.pth` (lowest validation loss) and `last_*.pth` (for resumable training)
- **Batch size**: `16` for ResNet-50 and DenseNet-121 (`src/data/dataset.py`); `8` for ViT-B/16 (`src/training/train_vit.py`)

---

## Official Test-Set Results (`Threshold = 0.5`)

Metrics from `results/test/test_metrics_all_models.csv`:

### Macro-Averaged Performance

| Model | Precision | Recall | Specificity | F1 | ROC-AUC | PR-AUC (AP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-50** | 0.1516 | 0.7749 | **0.5870** | **0.2400** | **0.7511** | **0.2517** |
| **DenseNet-121** | **0.1520** | **0.7761** | 0.5551 | 0.2397 | 0.7458 | 0.2423 |
| **ViT-B/16** | 0.0905 | 0.7055 | 0.3147 | 0.1402 | 0.5302 | 0.0919 |

### Per-Disease Test ROC-AUC & F1

| Model | Pneumonia (AUC / F1) | Nodule (AUC / F1) | Mass (AUC / F1) | Effusion (AUC / F1) |
| :--- | :---: | :---: | :---: | :---: |
| **ResNet-50** | 0.6623 / 0.0599 | **0.7320** / 0.1877 | **0.8039** / **0.2485** | **0.8061** / **0.4640** |
| **DenseNet-121** | **0.6726** / 0.0506 | 0.7310 / **0.2237** | 0.7750 / 0.2267 | 0.8047 / 0.4579 |
| **ViT-B/16** | 0.5343 / 0.0430 | 0.5407 / 0.0817 | 0.5066 / 0.1279 | 0.5393 / 0.3081 |

> **Note on checkpoints**: Trained `.pth` weight files and the local Python `.venv` are excluded from version control via `.gitignore` due to GitHub file-size limits. Run the training scripts below to regenerate checkpoints in `checkpoints/`.

---

## Getting Started

### 1. Install Dependencies

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Dataset Location

By default, `src/config.py` expects the NIH ChestX-ray14 archive at `D:\archive` (containing `Data_Entry_2017.csv`, `train_val_list.txt`, `test_list.txt`, and `images_001/` through `images_012/`). Override this path via the `CHESTXRAY_IMAGE_ROOT` environment variable:

```powershell
$env:CHESTXRAY_IMAGE_ROOT = "D:\archive"
```

### 3. Verify GPU & Dataset Splits

```bash
python src/utils/check_gpu.py
python src/data/create_split.py    # Optional: pre-generated splits are already in data/splits/
python src/data/dataset.py
```

### 4. Train Models

```bash
python src/training/train_resnet.py
python src/training/train_densenet.py
python src/training/train_vit.py
```

### 5. Validate & Evaluate

```bash
# Individual validation scripts
python src/evaluation/validate_resnet.py
python src/evaluation/validate_densenet.py
python src/evaluation/evaluate_vit.py

# Official test-set evaluation across ResNet-50, DenseNet-121, and ViT-B/16
python src/evaluation/evaluate_all.py
```
