"""
Step 7: turn the model answers into router labels and print reference numbers.

Run from the project root:  python src\make_labels.py
Input:  results/all_answers.csv
Output: data/processed/labeled.csv

Label meaning (for each cheap model):
    needs_strong = 1  if the cheap model is WRONG and the strong (7B) model is RIGHT
    needs_strong = 0  otherwise (cheap was fine, or the strong model would not have helped)
Reference numbers are printed on the VALIDATION split only; the test split stays untouched.
"""

import pandas as pd

df = pd.read_csv("results/all_answers.csv")

CHEAP_MODELS = ["3b", "1_5b"]
for cheap in CHEAP_MODELS:
    df[f"needs_strong_{cheap}"] = (
        (df[f"{cheap}_correct"] == 0) & (df["7b_correct"] == 1)
    ).astype(int)

keep = (
    ["id", "split", "subject", "question", "A", "B", "C", "D", "answer"]
    + [f"{t}_correct" for t in ["1_5b", "3b", "7b"]]
    + [f"{t}_prompt_tokens" for t in ["1_5b", "3b", "7b"]]
    + [f"{t}_output_tokens" for t in ["1_5b", "3b", "7b"]]
    + [f"needs_strong_{c}" for c in CHEAP_MODELS]
)
df[keep].to_csv("data/processed/labeled.csv", index=False)

# ---------- 1) label balance per split ----------
print("=== % of questions that NEED the strong model, per split ===")
balance = pd.DataFrame(
    {
        f"cheap={c}": df.groupby("split")[f"needs_strong_{c}"].mean().mul(100).round(1)
        for c in CHEAP_MODELS
    }
)
print(balance.to_string())

# ---------- 2) per subject, TRAIN split only ----------
train = df[df["split"] == "train"]
print("\n=== % needing the strong model, per subject (train split only) ===")
by_subject = pd.DataFrame(
    {
        f"cheap={c}": train.groupby("subject")[f"needs_strong_{c}"].mean().mul(100).round(1)
        for c in CHEAP_MODELS
    }
)
print(by_subject.to_string())

# ---------- 3) reference numbers on VALIDATION ----------
val = df[df["split"] == "val"]
print("\n=== Reference numbers on the validation split ===")
for cheap in CHEAP_MODELS:
    c = val[f"{cheap}_correct"]
    s = val["7b_correct"]
    need = val[f"needs_strong_{cheap}"].mean()
    rows = [
        ("Always cheap", c.mean() * 100, 0.0),
        ("Always strong", s.mean() * 100, 100.0),
        ("Perfect router (oracle)", ((c == 1) | (s == 1)).mean() * 100, need * 100),
        (
            "Random routing, same strong share as oracle",
            (need * s.mean() + (1 - need) * c.mean()) * 100,
            need * 100,
        ),
    ]
    print(f"\ncheap = {cheap}, strong = 7b")
    print(f"{'Strategy':<46}{'accuracy %':>11}{'sent to strong %':>18}")
    for name, acc, share in rows:
        print(f"{name:<46}{acc:>11.1f}{share:>18.1f}")

# ---------- 4) a few real examples ----------
print("\n=== 3 examples where the strong model was really needed (cheap = 3b) ===")
examples = train[train["needs_strong_3b"] == 1].sample(3, random_state=1)
for _, row in examples.iterrows():
    print(f"- [{row['subject']}] {str(row['question'])[:160]}")

print("\nSaved to data/processed/labeled.csv")
