import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.config import METADATA_CSV, TRAIN_VAL_LIST, SPLITS_DIR, TRAIN_CSV, VAL_CSV


# ============================================================
# 1. PATHS
# ============================================================

SPLITS_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = str(METADATA_CSV)
TRAIN_VAL_PATH = str(TRAIN_VAL_LIST)

TRAIN_OUTPUT = str(TRAIN_CSV)
VAL_OUTPUT = str(VAL_CSV)


# ============================================================
# 2. TARGET DISEASES
# ============================================================

targets = [
    "Pneumonia",
    "Nodule",
    "Mass",
    "Effusion"
]


# ============================================================
# 3. LOAD DATASET METADATA
# ============================================================

print("Loading metadata...")

df = pd.read_csv(CSV_PATH)

print("Total images in metadata:", len(df))


# ============================================================
# 4. CREATE BINARY LABELS
# ============================================================

print("\nCreating target labels...")

for disease in targets:
    df[disease] = df["Finding Labels"].apply(
        lambda x: int(disease in x.split("|"))
    )


# ============================================================
# 5. LOAD OFFICIAL TRAIN/VALIDATION IMAGE LIST
# ============================================================

train_val_files = pd.read_csv(
    TRAIN_VAL_PATH,
    header=None,
    names=["Image Index"]
)


# ============================================================
# 6. KEEP ONLY OFFICIAL TRAIN/VALIDATION IMAGES
# ============================================================

df_train_val = df[
    df["Image Index"].isin(train_val_files["Image Index"])
].copy()

print("Official train/validation images:", len(df_train_val))


# ============================================================
# 7. PATIENT-WISE TRAIN/VALIDATION SPLIT
# ============================================================

print("\nCreating patient-wise split...")

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, val_idx = next(
    splitter.split(
        df_train_val,
        groups=df_train_val["Patient ID"]
    )
)


train_df = df_train_val.iloc[train_idx].copy()
val_df = df_train_val.iloc[val_idx].copy()


# ============================================================
# 8. CHECK SPLIT SIZES
# ============================================================

print("\n" + "=" * 60)
print("DATASET SPLIT")
print("=" * 60)

print("\nTraining images:", len(train_df))
print("Validation images:", len(val_df))

print("\nTraining patients:", train_df["Patient ID"].nunique())
print("Validation patients:", val_df["Patient ID"].nunique())


# ============================================================
# 9. CHECK PATIENT OVERLAP
# ============================================================

train_patients = set(train_df["Patient ID"])
val_patients = set(val_df["Patient ID"])

overlap = train_patients.intersection(val_patients)

print("\nPatient overlap:", len(overlap))


# ============================================================
# 10. DISPLAY TARGET LABEL DISTRIBUTION
# ============================================================

print("\n" + "=" * 60)
print("TARGET LABEL DISTRIBUTION")
print("=" * 60)

for disease in targets:

    train_positive = int(train_df[disease].sum())
    train_negative = len(train_df) - train_positive

    val_positive = int(val_df[disease].sum())
    val_negative = len(val_df) - val_positive

    print(f"\n{disease}")

    print("  Training:")
    print("    Positive:", train_positive)
    print("    Negative:", train_negative)

    print("  Validation:")
    print("    Positive:", val_positive)
    print("    Negative:", val_negative)


# ============================================================
# 11. SAVE TRAINING CSV
# ============================================================

print("\nSaving training CSV...")

train_df.to_csv(
    TRAIN_OUTPUT,
    index=False
)


# ============================================================
# 12. SAVE VALIDATION CSV
# ============================================================

print("Saving validation CSV...")

val_df.to_csv(
    VAL_OUTPUT,
    index=False
)


# ============================================================
# 13. FINAL CONFIRMATION
# ============================================================

print("\n" + "=" * 60)
print("FILES SAVED SUCCESSFULLY")
print("=" * 60)

print("\nTraining CSV:")
print(TRAIN_OUTPUT)

print("\nValidation CSV:")
print(VAL_OUTPUT)

print("\nTrain CSV shape:", train_df.shape)
print("Validation CSV shape:", val_df.shape)

print("\nDone!")