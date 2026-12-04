r"""
Step 10: router v2 - uses the cheap models' confidence.

Run from the project root:  python src\router_v2.py
Inputs: data/processed/labeled.csv, data/processed/embeddings_minilm.npy,
        results/confidence_3b.csv, results/confidence_1_5b.csv
Output: results/router_v2_curve.png

Same honest setup as v1: train + val only, 5-fold cross-validation, out-of-fold scores.
The test split is NOT used here.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
rng = np.random.default_rng(SEED)

# ---------- load and merge ----------
df = pd.read_csv("data/processed/labeled.csv")
emb = np.load("data/processed/embeddings_minilm.npy")
assert len(emb) == len(df), "embeddings and labeled.csv do not match"
for tag in ["3b", "1_5b"]:
    conf = pd.read_csv(f"results/confidence_{tag}.csv")
    conf = conf.rename(columns=lambda c: c if c == "id" else f"{c}_{tag}")
    df = df.merge(conf, on="id", how="left")
assert len(df) == len(emb)


# ---------- turn confidence into useful numbers ----------
def neglog(x):
    """0.9 -> 1, 0.99 -> 2, 0.999 -> 3 ... spreads out values squeezed near 1."""
    return -np.log10(np.clip(1 - np.clip(x, 0, 1), 1e-9, 1))


F = pd.DataFrame(index=df.index)
for t in ["3b", "1_5b"]:
    F[f"lc_{t}"] = neglog(df[f"conf_max_{t}"])
    F[f"lm_{t}"] = neglog(df[f"margin_{t}"])
    F[f"ent_{t}"] = np.log10(df[f"entropy_{t}"].clip(lower=1e-6))
    F[f"mass_{t}"] = df[f"letter_mass_{t}"].clip(0, 1)
F["agree"] = (df["pred_3b"] == df["pred_1_5b"]).astype(int)

P15 = df[["pA_1_5b", "pB_1_5b", "pC_1_5b", "pD_1_5b"]].to_numpy()
P15 = P15 / df["letter_mass_1_5b"].clip(lower=1e-9).to_numpy()[:, None]
idx3 = df["pred_3b"].map({"A": 0, "B": 1, "C": 2, "D": 3}).fillna(0).astype(int).to_numpy()
F["p15_on_3b"] = P15[np.arange(len(df)), idx3]  # how much the 1.5B model backs the 3B model's letter

SET_A = ["lc_3b", "lm_3b", "ent_3b", "mass_3b"]
SET_B = SET_A + ["lc_1_5b", "lm_1_5b", "ent_1_5b", "mass_1_5b", "agree", "p15_on_3b"]

# ---------- development set = train + val ----------
mask = df["split"].isin(["train", "val"]).to_numpy()
dev = df[mask].reset_index(drop=True)
Fd = F[mask].reset_index(drop=True)
Ed = emb[mask]
y = dev["needs_strong_3b"].to_numpy()
cheap_ok = dev["3b_correct"].to_numpy()
strong_ok = dev["7b_correct"].to_numpy()
n = len(dev)
print(f"Development questions: {n} | needing strong: {y.mean() * 100:.1f}%")
print(f"Always cheap (3B): {cheap_ok.mean() * 100:.1f}%  |  Always strong (7B): {strong_ok.mean() * 100:.1f}%")

XA = Fd[SET_A].to_numpy()
XB = Fd[SET_B].to_numpy()
XC = np.hstack([XB, Ed])


def lr(C=1.0):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))


def boosted():
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, random_state=SEED)


def text_lr():
    return LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")


skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def oof(make_model, X):
    scores = np.zeros(n)
    for tr, te in skf.split(X, y):
        model = make_model()
        model.fit(X[tr], y[tr])
        scores[te] = model.predict_proba(X[te])[:, 1]
    return scores


print("\nTraining routers with 5-fold cross-validation ...")
scores = {
    "text_v1": oof(text_lr, Ed),
    "conf3_raw": -Fd["lc_3b"].to_numpy(),  # no ML: just "low 3B confidence -> strong"
    "A_LR": oof(lambda: lr(1.0), XA),
    "B_LR": oof(lambda: lr(1.0), XB),
    "B_HGB": oof(boosted, XB),
    "C_LR": oof(lambda: lr(0.05), XC),
}

descriptions = {
    "text_v1": "Router v1: question + options text only (the earlier router)",
    "conf3_raw": "3B confidence alone, no ML (low confidence -> strong)",
    "A_LR": "A: 3B confidence features + logistic regression",
    "B_LR": "B: A + 1.5B confidence + agreement, logistic regression",
    "B_HGB": "B with boosted trees instead of logistic regression",
    "C_LR": "C: B + question text embeddings, logistic regression",
}

print("\n=== AUC (0.5 = no skill, 1.0 = perfect) ===")
for k, s in scores.items():
    print(f"{k:<10} {roc_auc_score(y, s):.3f}   {descriptions[k]}")

# ---------- cost-quality curves ----------
jitter = rng.random(n) * 1e-9  # fixed tie-breaking


def accuracy_at(s, share):
    k = int(round(share * n))
    order = np.argsort(-(s + jitter))
    use_strong = np.zeros(n, dtype=bool)
    use_strong[order[:k]] = True
    return np.where(use_strong, strong_ok, cheap_ok).mean() * 100


shares = np.linspace(0, 1, 101)
gain = strong_ok.astype(float) - cheap_ok.astype(float)
curves = {k: [accuracy_at(s, p) for p in shares] for k, s in scores.items()}
curves["random"] = [cheap_ok.mean() * 100 + p * (strong_ok.mean() - cheap_ok.mean()) * 100 for p in shares]
curves["perfect"] = [accuracy_at(gain, p) for p in shares]

print("\n=== Accuracy % when X% of questions go to the strong model ===")
marks = [0, 10, 20, 30, 40, 50, 60, 80, 100]
names = list(curves)
print(f"{'strong %':<9}" + "".join(f"{k:>11}" for k in names))
for m in marks:
    print(f"{m:<9}" + "".join(f"{curves[k][m]:>11.1f}" for k in names))

strong_acc = strong_ok.mean() * 100
print(f"\n=== Smallest % sent to strong to get within X points of always-strong ({strong_acc:.1f}%) ===")
print(f"{'method':<11}{'within 2 pts':>14}{'within 1 pt':>13}{'match':>8}")
for k in names:
    row = []
    for slack in (2.0, 1.0, 0.0):
        hit = next((int(p * 100) for p, v in zip(shares, curves[k]) if v >= strong_acc - slack - 1e-9), None)
        row.append("never" if hit is None else f"{hit}%")
    print(f"{k:<11}{row[0]:>14}{row[1]:>13}{row[2]:>8}")

# ---------- plot ----------
os.makedirs("results", exist_ok=True)
plt.figure(figsize=(9, 5.5))
style = {
    "text_v1": ("tab:gray", "--", 1.5),
    "conf3_raw": ("tab:orange", "-", 1.8),
    "A_LR": ("tab:green", "-", 1.8),
    "B_LR": ("tab:blue", "-", 2.5),
    "B_HGB": ("tab:purple", "-", 1.8),
    "C_LR": ("tab:red", "-", 1.8),
    "random": ("black", ":", 1.5),
    "perfect": ("black", "-.", 1.5),
}
for k in names:
    c, ls, lw = style[k]
    plt.plot(shares * 100, curves[k], label=k, color=c, linestyle=ls, linewidth=lw)
plt.xlabel("% of questions sent to the strong model (7B)")
plt.ylabel("Accuracy %")
plt.title("Router v2 cost-quality curves (5-fold CV, train + val)")
plt.grid(alpha=0.3)
plt.legend(ncol=2)
plt.tight_layout()
plt.savefig("results/router_v2_curve.png", dpi=150)
print("\nSaved results/router_v2_curve.png")
