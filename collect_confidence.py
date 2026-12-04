r"""
Step 9: measure how CONFIDENT the cheap models are about each answer.

Run from the project root:  python src\collect_confidence.py
Needs: Ollama running with qwen2.5:3b and qwen2.5:1.5b pulled.
Input:  data/processed/labeled.csv, results/all_answers.csv
Output: results/confidence_3b.csv, results/confidence_1_5b.csv

For each question we ask the model for its answer letter and read the probability it
gave to A, B, C and D. A model that is unsure spreads its probability across letters.
"""

import math
import os
import sys
import time

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import roc_auc_score

URL = "http://127.0.0.1:11434/api/chat"
MODELS = {"3b": "qwen2.5:3b", "1_5b": "qwen2.5:1.5b"}
LETTERS = "ABCD"

INSTRUCTION = (
    "Answer the following multiple-choice question. "
    "Reply with only the letter of the correct option (A, B, C, or D) and nothing else."
)


def build_prompt(row):
    return (
        f"{INSTRUCTION}\n\n"
        f"Question: {row['question']}\n"
        f"A. {row['A']}\n"
        f"B. {row['B']}\n"
        f"C. {row['C']}\n"
        f"D. {row['D']}\n\n"
        f"Answer:"
    )


def ask(model, prompt):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "keep_alive": "10m",
        "options": {"temperature": 0, "num_predict": 1},
        "logprobs": True,
        "top_logprobs": 20,
    }
    response = requests.post(URL, json=payload, timeout=600)
    response.raise_for_status()
    data = response.json()
    logprobs = data.get("logprobs") or data.get("message", {}).get("logprobs")
    return data, logprobs


def confidence_features(logprobs):
    """Turn the first generated token's log-probabilities into simple confidence numbers."""
    first = logprobs[0]
    seen = {t["token"]: t["logprob"] for t in (first.get("top_logprobs") or [])}
    seen.setdefault(first["token"], first["logprob"])

    p = {letter: 0.0 for letter in LETTERS}
    for token, logprob in seen.items():
        letter = token.strip().upper()
        if letter in p:
            p[letter] += math.exp(logprob)

    mass = sum(p.values())
    if mass <= 0:
        return {"pA": 0, "pB": 0, "pC": 0, "pD": 0, "letter_mass": 0.0,
                "conf_max": 0.0, "margin": 0.0, "entropy": 2.0, "pred": "?"}

    q = np.array([p[l] / mass for l in LETTERS])
    ordered = np.sort(q)[::-1]
    entropy = float(-sum(x * math.log2(x) for x in q if x > 0))
    return {
        "pA": p["A"], "pB": p["B"], "pC": p["C"], "pD": p["D"],
        "letter_mass": mass,                       # probability mass on A-D (low = model wants to say something else)
        "conf_max": float(ordered[0]),             # probability of its top letter (after normalising)
        "margin": float(ordered[0] - ordered[1]),  # gap between its top two letters
        "entropy": entropy,                        # 0 = certain, 2 = completely unsure (bits)
        "pred": LETTERS[int(np.argmax(q))],
    }


df = pd.read_csv("data/processed/labeled.csv")
answers = pd.read_csv("results/all_answers.csv")[["id"] + [f"{t}_letter" for t in MODELS]]
df = df.merge(answers, on="id", how="left")

# ---- first call: check that this Ollama version returns log-probabilities ----
test_model = MODELS["3b"]
data, lp = ask(test_model, build_prompt(df.iloc[0]))
if not lp:
    print("This Ollama did not return log-probabilities. Response keys:", list(data.keys()))
    print("Send me this message and the output of:  ollama --version")
    sys.exit(1)
print("Log-probabilities are available. Example features:", confidence_features(lp))

# ---- run all questions for each cheap model ----
for tag, model in MODELS.items():
    print(f"\n=== {model} ===")
    rows = []
    started = time.time()
    for i, (_, row) in enumerate(df.iterrows(), start=1):
        _, lp = ask(model, build_prompt(row))
        feats = confidence_features(lp) if lp else confidence_features([{"token": "?", "logprob": -99}])
        feats["id"] = row["id"]
        rows.append(feats)
        if i % 400 == 0:
            print(f"  {i}/{len(df)} done ({round(time.time() - started)}s)")
    out = pd.DataFrame(rows)
    out.to_csv(f"results/confidence_{tag}.csv", index=False)

    merged = df.merge(out, on="id")
    agree = (merged["pred"] == merged[f"{tag}_letter"]).mean() * 100
    print(f"  Sanity check: same letter as the earlier run on {agree:.1f}% of questions (expect ~100%)")

    # quick look: does confidence separate right answers from wrong ones?
    right = merged[f"{tag}_correct"] == 1
    print(f"  Average confidence when the cheap model was RIGHT: {merged.loc[right, 'conf_max'].mean():.3f}")
    print(f"  Average confidence when the cheap model was WRONG: {merged.loc[~right, 'conf_max'].mean():.3f}")

# ---- teaser: how well does low confidence predict 'needs strong'? (train + val only) ----
dev = df[df["split"].isin(["train", "val"])]
print("\n=== AUC for finding 'needs strong' questions (0.5 = no skill, 1.0 = perfect) ===")
print("(label = cheap=3b wrong and 7b right; train + val only)")
for tag in MODELS:
    conf = pd.read_csv(f"results/confidence_{tag}.csv")
    m = dev.merge(conf, on="id")
    y = m["needs_strong_3b"]
    print(
        f"cheap={tag:<5} low conf_max: {roc_auc_score(y, -m['conf_max']):.3f} | "
        f"low margin: {roc_auc_score(y, -m['margin']):.3f} | "
        f"high entropy: {roc_auc_score(y, m['entropy']):.3f}"
    )
print("\nFor comparison, router v1 (question text only) had AUC = 0.559")
print("\nSaved results/confidence_3b.csv and results/confidence_1_5b.csv")
