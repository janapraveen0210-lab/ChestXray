import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
from src.config import METADATA_CSV

CSV_PATH = str(METADATA_CSV)

df = pd.read_csv(CSV_PATH)

print(df.head())
print("\nShape:", df.shape)
print("\nColumns:")
print(df.columns)