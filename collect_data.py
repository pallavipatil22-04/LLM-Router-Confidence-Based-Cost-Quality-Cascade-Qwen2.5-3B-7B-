"""
Step 2: collect finance & business questions for the LLM router project.

Source: MMLU (multiple-choice questions with known correct answers).
Run from the project root:  python src\collect_data.py
Output: data/raw/questions.csv
"""

import os

import pandas as pd
from datasets import load_dataset

SUBJECTS = [
    "professional_accounting",
    "high_school_macroeconomics",
    "high_school_microeconomics",
    "econometrics",
    "business_ethics",
    "management",
    "marketing",
]

rows = []
for subject in SUBJECTS:
    print(f"Downloading: {subject}")
    ds = load_dataset("cais/mmlu", subject)
    for split in ["test", "validation"]:
        for i, ex in enumerate(ds[split]):
            rows.append(
                {
                    "id": f"{subject}_{split}_{i}",
                    "subject": subject,
                    "question": ex["question"],
                    "A": ex["choices"][0],
                    "B": ex["choices"][1],
                    "C": ex["choices"][2],
                    "D": ex["choices"][3],
                    "answer": "ABCD"[ex["answer"]],
                }
            )

df = pd.DataFrame(rows)

os.makedirs("data/raw", exist_ok=True)
df.to_csv("data/raw/questions.csv", index=False)

print("\n=== Summary ===")
print("Total questions:", len(df))
print("\nQuestions per subject:")
print(df["subject"].value_counts().to_string())
print("\nCorrect-answer letter counts:")
print(df["answer"].value_counts().to_string())
print("\nDuplicate questions:", df["question"].duplicated().sum())

lengths = df["question"].str.split().str.len()
print("\nQuestion length in words (min / median / max):",
      lengths.min(), "/", int(lengths.median()), "/", lengths.max())

print("\n=== Sample (first 2 rows) ===")
print(df.head(2).to_string())
print("\nSaved to data/raw/questions.csv")
