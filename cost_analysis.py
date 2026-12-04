r"""
Step 11: what does the cascade actually SAVE, and how sure are we?

Run from the project root:  python src\cost_analysis.py
Uses the same data and cross-validated scores as router_v2 (train + val only, no test).

Cost model (all prompts have the same number of tokens, so only price ratios matter):
    3B call = 1 unit,  1.5B call = P15_PRICE units (an assumption),  7B call = r units.
    conf3_raw / A_LR : always pay the 3B call, plus the 7B call for the questions sent up.
    B_LR             : always pay the 3B AND 1.5B calls, plus the 7B call for those sent up.
    random           : no extra call; a random share goes to 7B, the rest to 3B.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
rng = np.random.default_rng(SEED)
P15_PRICE = 0.5                      # assumed price of a 1.5B call relative to a 3B call
RATIOS = [1.5, 2, 3, 5, 10, 20, 50]  # price of a 7B call relative to a 3B call
N_BOOT = 300

# ---------- load, merge, build features (same as router_v2) ----------
df = pd.read_csv("data/processed/labeled.csv")
for tag in ["3b", "1_5b"]:
    conf = pd.read_csv(f"results/confidence_{tag}.csv")
    conf = conf.rename(columns=lambda c: c if c == "id" else f"{c}_{tag}")
    df = df.merge(conf, on="id", how="left")


def neglog(x):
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
F["p15_on_3b"] = P15[np.arange(len(df)), idx3]

SET_A = ["lc_3b", "lm_3b", "ent_3b", "mass_3b"]
SET_B = SET_A + ["lc_1_5b", "lm_1_5b", "ent_1_5b", "mass_1_5b", "agree", "p15_on_3b"]

mask = df["split"].isin(["train", "val"]).to_numpy()
dev = df[mask].reset_index(drop=True)
Fd = F[mask].reset_index(drop=True)
y = dev["needs_strong_3b"].to_numpy()
cheap_ok = dev["3b_correct"].to_numpy()
strong_ok = dev["7b_correct"].to_numpy()
gain = strong_ok.astype(float) - cheap_ok.astype(float)
n = len(dev)


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"))


skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def oof(X):
    scores = np.zeros(n)
    for tr, te in skf.split(X, y):
        model = lr()
        model.fit(X[tr], y[tr])
        scores[te] = model.predict_proba(X[te])[:, 1]
    return scores


scores = {
    "conf3_raw": -Fd["lc_3b"].to_numpy(),
    "A_LR": oof(Fd[SET_A].to_numpy()),
    "B_LR": oof(Fd[SET_B].to_numpy()),
}
extra_cost = {"conf3_raw": 1.0, "A_LR": 1.0, "B_LR": 1.0 + P15_PRICE}
jitter = rng.random(n) * 1e-9

print(f"Development questions: {n}")
print(f"Always cheap (3B): {cheap_ok.mean() * 100:.1f}% | Always strong (7B): {strong_ok.mean() * 100:.1f}%")


# ---------- operating point: smallest share sent to 7B that stays within `slack` points ----------
def share_needed(s, slack, idx):
    ss = s[idx] + jitter[idx]
    order = np.argsort(-ss)
    cum = np.concatenate([[0.0], np.cumsum(gain[idx][order])])
    acc = (cheap_ok[idx].sum() + cum) / len(idx) * 100
    target = strong_ok[idx].mean() * 100 - slack - 1e-9
    k = int(np.argmax(acc >= target))  # first k that is good enough (k = all always qualifies)
    return k / len(idx)


everyone = np.arange(n)
boot = rng.integers(0, n, size=(N_BOOT, n))

print("\n=== Share of questions that must go to the 7B model (with 90% bootstrap range) ===")
print(f"{'method':<11}{'within':>8}{'share':>8}{'  90% range':>16}")
point = {}
for name, s in scores.items():
    for slack in (2.0, 1.0):
        share = share_needed(s, slack, everyone)
        draws = [share_needed(s, slack, b) for b in boot]
        lo, hi = np.percentile(draws, [5, 95])
        point[(name, slack)] = share
        print(f"{name:<11}{slack:>6.0f}pt{share * 100:>7.0f}%{f'{lo * 100:.0f}% - {hi * 100:.0f}%':>16}")

# random router for reference
gap = (strong_ok.mean() - cheap_ok.mean()) * 100
for slack in (2.0, 1.0):
    point[("random", slack)] = max(0.0, 1 - slack / gap)
    print(f"{'random':<11}{slack:>6.0f}pt{point[('random', slack)] * 100:>7.0f}%")

# ---------- money: saving vs always sending everything to 7B ----------
print("\n=== Cost saving % vs always-7B  (price of a 7B call = r x the price of a 3B call) ===")
print("negative = the cascade costs MORE than just using 7B")
for slack in (2.0, 1.0):
    print(f"\nStaying within {slack:.0f} point(s) of always-7B accuracy:")
    print(f"{'method':<11}{'break-even r':>13}" + "".join(f"{'r=' + str(r):>9}" for r in RATIOS))
    for name in ["conf3_raw", "A_LR", "B_LR", "random"]:
        p = point[(name, slack)]
        extra = extra_cost.get(name, 0.0)
        cheap_part = extra if name != "random" else (1 - p)
        if name == "random":
            savings = [(1 - ((1 - p) * 1 + p * r) / r) * 100 for r in RATIOS]
            breakeven = float("nan")
        else:
            savings = [(1 - (extra + p * r) / r) * 100 for r in RATIOS]
            breakeven = extra / (1 - p) if p < 1 else float("inf")
        be = "-" if np.isnan(breakeven) else f"{breakeven:.1f}x"
        print(f"{name:<11}{be:>13}" + "".join(f"{v:>8.0f}%" for v in savings))

# ---------- does machine learning beat the simple confidence rule? (paired bootstrap) ----------
print("\n=== Is B_LR really better than the no-ML confidence rule? (paired bootstrap, 90% range) ===")
auc_diff, share_diff = [], []
for b in boot:
    if y[b].min() == y[b].max():
        continue
    auc_diff.append(roc_auc_score(y[b], scores["B_LR"][b]) - roc_auc_score(y[b], scores["conf3_raw"][b]))
    share_diff.append(share_needed(scores["B_LR"], 2.0, b) - share_needed(scores["conf3_raw"], 2.0, b))
for label, d, scale, unit in [("AUC difference (B_LR - conf3_raw)", auc_diff, 1, ""),
                              ("Share sent to 7B, within 2 pts (B_LR - conf3_raw)", share_diff, 100, " points")]:
    lo, hi = np.percentile(d, [5, 95])
    print(f"{label}: mean {np.mean(d) * scale:+.3f}{unit}, range {lo * scale:+.3f} to {hi * scale:+.3f}")
print("If the range includes 0, the extra machinery has NOT clearly beaten the simple rule.")
