import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
from src.config import METADATA_CSV, TRAIN_VAL_LIST, TEST_LIST, TARGETS

CSV_PATH = str(METADATA_CSV)

df = pd.read_csv(CSV_PATH)

print(df.head())
print("\nShape:", df.shape)

print("\nColumns:")
print(df.columns)
print("\nFinding Labels:")
print(df["Finding Labels"].value_counts().head(20))
targets = ["Pneumonia", "Nodule", "Mass", "Effusion"]

for disease in targets:
    count = df["Finding Labels"].str.contains(disease, regex=False).sum()
    print(disease, ":", count)

targets = ["Pneumonia", "Nodule", "Mass", "Effusion"]

for disease in targets:
    df[disease] = df["Finding Labels"].apply(
        lambda x: int(disease in x.split("|"))
    )

print("\nTarget labels:")
print(df[[
    "Image Index",
    "Finding Labels",
    "Pneumonia",
    "Nodule",
    "Mass",
    "Effusion"
]].head(20))
print("\nTarget label distribution:")

for disease in targets:
    print(f"\n{disease}:")
    print(df[disease].value_counts())
train_val_files = set(
    pd.read_csv(
        str(TRAIN_VAL_LIST),
        header=None
    )[0]
)

test_files = set(
    pd.read_csv(
        str(TEST_LIST),
        header=None
    )[0]
)

train_val_patients = set(
    df.loc[df["Image Index"].isin(train_val_files), "Patient ID"]
)

test_patients = set(
    df.loc[df["Image Index"].isin(test_files), "Patient ID"]
)

overlap = train_val_patients.intersection(test_patients)

print("\nTrain/Validation images:", len(train_val_files))
print("Test images:", len(test_files))

print("\nTrain/Validation patients:", len(train_val_patients))
print("Test patients:", len(test_patients))

print("\nPatient overlap:", len(overlap))