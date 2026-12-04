"""
Step 3 (corrected): clean the questions and split them into train / validation / test.

Run from the project root:  python src\prepare_data.py
Input:  data/raw/questions.csv
Output: data/processed/train.csv, val.csv, test.csv

Change from the first version: short "sentence-stem" questions (like "GDP measures")
are VALID MMLU questions, so they are kept. Only truly empty rows and exact duplicates
(same question AND same four options) are removed.
"""

import os

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42

df = pd.read_csv("data/raw/questions.csv")
print("Loaded questions:", len(df))

# 1) Drop rows with a missing or empty question / option / answer
needed = ["question", "A", "B", "C", "D", "answer"]
before = len(df)
df = df.dropna(subset=needed)
df = df[df["question"].astype(str).str.strip() != ""]
print("Dropped empty/missing rows:", before - len(df))

# 2) Drop exact duplicates (same question text AND same four options)
before = len(df)
df = df.drop_duplicates(subset=["question", "A", "B", "C", "D"], keep="first")
print("Dropped exact duplicates (same question and options):", before - len(df))

df = df.reset_index(drop=True)
print("Questions after cleaning:", len(df))

# 3) Split 60% train / 20% validation / 20% test, balanced by subject
train, temp = train_test_split(
    df, test_size=0.40, random_state=SEED, stratify=df["subject"]
)
val, test = train_test_split(
    temp, test_size=0.50, random_state=SEED, stratify=temp["subject"]
)

os.makedirs("data/processed", exist_ok=True)
train.to_csv("data/processed/train.csv", index=False)
val.to_csv("data/processed/val.csv", index=False)
test.to_csv("data/processed/test.csv", index=False)

print("\n=== Split sizes ===")
print("train:", len(train), "| val:", len(val), "| test:", len(test))

print("\n=== Questions per subject in each split ===")
print(
    pd.DataFrame(
        {
            "train": train["subject"].value_counts(),
            "val": val["subject"].value_counts(),
            "test": test["subject"].value_counts(),
        }
    ).to_string()
)

print("\n=== Correct-answer letters per split ===")
print(
    pd.DataFrame(
        {
            "train": train["answer"].value_counts(),
            "val": val["answer"].value_counts(),
            "test": test["answer"].value_counts(),
        }
    ).to_string()
)

print("\n=== Overlap check (must all be 0) ===")
print("train & val :", len(set(train["id"]) & set(val["id"])))
print("train & test:", len(set(train["id"]) & set(test["id"])))
print("val & test  :", len(set(val["id"]) & set(test["id"])))

print("\nSaved to data/processed/: train.csv, val.csv, test.csv")
