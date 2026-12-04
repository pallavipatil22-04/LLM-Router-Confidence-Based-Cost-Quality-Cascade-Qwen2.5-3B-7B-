"""
Step 8: first router (v1) + simple baselines + cost-quality curve.

Run from the project root:  python src\router_v1.py
Input:  data/processed/labeled.csv
Output: results/router_v1_curve.png  (and a cached embeddings file)

Uses ONLY the train + val questions (1,296), with 5-fold cross-validation.
Every score is "out-of-fold": a question is scored by a router that never saw it.
The test split is NOT used here.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

CHEAP = "3b"          # cheap model tag; strong model is always 7b
SEED = 42
rng = np.random.default_rng(SEED)

df = pd.read_csv("data/processed/labeled.csv")


def make_text(r):
    return f"{r['question']}\nA. {r['A']}\nB. {r['B']}\nC. {r['C']}\nD. {r['D']}"


# ---------- embeddings (cached) ----------
cache = "data/processed/embeddings_minilm.npy"
if os.path.exists(cache) and len(np.load(cache)) == len(df):
    emb = np.load(cache)
    print("Loaded cached embeddings:", emb.shape)
else:
    print("Computing embeddings (first run downloads a small model)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    emb = model.encode(
        [make_text(r) for _, r in df.iterrows()],
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    np.save(cache, emb)
    print("Embeddings:", emb.shape)

# ---------- development set = train + val ----------
mask = df["split"].isin(["train", "val"]).to_numpy()
dev = df[mask].reset_index(drop=True)
X = emb[mask]
y = dev[f"needs_strong_{CHEAP}"].to_numpy()
cheap_ok = dev[f"{CHEAP}_correct"].to_numpy()
strong_ok = dev["7b_correct"].to_numpy()
n = len(dev)
print(f"\nDevelopment questions: {n} | needing strong: {y.mean() * 100:.1f}%")
print(f"Always cheap accuracy : {cheap_ok.mean() * 100:.1f}%")
print(f"Always strong accuracy: {strong_ok.mean() * 100:.1f}%")

# ---------- simple features for the length baseline ----------
total_words = dev.apply(lambda r: len(make_text(r).split()), axis=1).to_numpy()

# ---------- out-of-fold scores ----------
router_scores = np.zeros(n)
subject_scores = np.zeros(n)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
for train_idx, test_idx in skf.split(X, y):
    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")
    clf.fit(X[train_idx], y[train_idx])
    router_scores[test_idx] = clf.predict_proba(X[test_idx])[:, 1]

    rates = dev.iloc[train_idx].groupby("subject")[f"needs_strong_{CHEAP}"].mean()
    subject_scores[test_idx] = dev.iloc[test_idx]["subject"].map(rates).to_numpy()

length_scores = total_words.astype(float)

print("\n=== Can the scores rank 'needs strong' questions higher? (AUC: 0.5 = no skill, 1.0 = perfect) ===")
for name, s in [
    ("Router v1 (embeddings + logistic regression)", router_scores),
    ("Subject rule (send hard subjects to strong)", subject_scores),
    ("Length rule (longer = send to strong)", length_scores),
]:
    print(f"{name:<50} AUC = {roc_auc_score(y, s):.3f}")


# ---------- cost-quality curve ----------
def accuracy_at(scores, share):
    """Send the top `share` of questions (highest score) to the strong model."""
    k = int(round(share * n))
    jitter = rng.random(n) * 1e-9  # random tie-breaking
    order = np.argsort(-(scores + jitter))
    use_strong = np.zeros(n, dtype=bool)
    use_strong[order[:k]] = True
    return np.where(use_strong, strong_ok, cheap_ok).mean() * 100


gain = strong_ok.astype(float) - cheap_ok.astype(float)  # +1 strong fixes, -1 strong breaks
shares = np.linspace(0, 1, 101)
curves = {
    "Router v1": [accuracy_at(router_scores, s) for s in shares],
    "Subject rule": [accuracy_at(subject_scores, s) for s in shares],
    "Length rule": [accuracy_at(length_scores, s) for s in shares],
    "Random": [cheap_ok.mean() * 100 + s * (strong_ok.mean() - cheap_ok.mean()) * 100 for s in shares],
    "Perfect router (ceiling)": [accuracy_at(gain, s) for s in shares],
}

print("\n=== Accuracy % when X% of questions go to the strong model ===")
marks = [0, 10, 20, 30, 40, 50, 60, 80, 100]
print(f"{'sent to strong %':<18}" + "".join(f"{name:>26}" for name in curves))
for m in marks:
    print(f"{m:<18}" + "".join(f"{curves[name][m]:>26.1f}" for name in curves))

target = strong_ok.mean() * 100
print(f"\n=== Smallest share sent to strong that matches always-strong accuracy ({target:.1f}%) ===")
for name, vals in curves.items():
    hit = next((int(s * 100) for s, v in zip(shares, vals) if v >= target), None)
    print(f"{name:<28}: {hit}%" if hit is not None else f"{name:<28}: never")

# ---------- plot ----------
os.makedirs("results", exist_ok=True)
plt.figure(figsize=(8, 5))
styles = {
    "Router v1": ("tab:blue", "-", 2.5),
    "Subject rule": ("tab:green", "--", 1.5),
    "Length rule": ("tab:orange", "--", 1.5),
    "Random": ("gray", ":", 1.5),
    "Perfect router (ceiling)": ("black", "-.", 1.5),
}
for name, vals in curves.items():
    color, ls, lw = styles[name]
    plt.plot(shares * 100, vals, label=name, color=color, linestyle=ls, linewidth=lw)
plt.xlabel("% of questions sent to the strong model (7B)")
plt.ylabel("Accuracy %")
plt.title("Cost-quality curve (5-fold cross-validation, train + val)")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("results/router_v1_curve.png", dpi=150)
print("\nSaved results/router_v1_curve.png")
