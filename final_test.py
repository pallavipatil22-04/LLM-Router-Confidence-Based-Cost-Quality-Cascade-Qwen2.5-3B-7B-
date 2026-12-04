r"""
Step 12: ONE-SHOT evaluation on the locked TEST split.

Run from the project root:  python src\final_test.py
Rules: thresholds are chosen on train + val ONLY, then applied unchanged to the test split.
Report whatever comes out. Do not edit and re-run this to improve the numbers.

Designs (frozen):
    conf3 : 3B confidence cascade, no ML.  Low 3B confidence -> also use the 7B answer.
    B_LR  : logistic regression on 3B + 1.5B confidence and agreement (needs both cheap calls).
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
rng = np.random.default_rng(SEED)
P15_PRICE = 0.5                 # assumed price of a 1.5B call relative to a 3B call
RATIOS = [2, 3, 5, 10, 20]      # price of a 7B call relative to a 3B call
N_BOOT = 1000

# ---------- load, merge, features (same as before) ----------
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

SET_B = ["lc_3b", "lm_3b", "ent_3b", "mass_3b", "lc_1_5b", "lm_1_5b", "ent_1_5b", "mass_1_5b", "agree", "p15_on_3b"]

dev_mask = df["split"].isin(["train", "val"]).to_numpy()
test_mask = (df["split"] == "test").to_numpy()
dev, test = df[dev_mask].reset_index(drop=True), df[test_mask].reset_index(drop=True)
Fd, Ft = F[dev_mask].reset_index(drop=True), F[test_mask].reset_index(drop=True)

y_dev = dev["needs_strong_3b"].to_numpy()
cheap_d, strong_d = dev["3b_correct"].to_numpy(), dev["7b_correct"].to_numpy()
cheap_t, strong_t = test["3b_correct"].to_numpy(), test["7b_correct"].to_numpy()
gain_d = strong_d.astype(float) - cheap_d.astype(float)
n_dev, n_test = len(dev), len(test)
jit_dev = rng.random(n_dev) * 1e-9


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"))


# ---------- scores on dev (out-of-fold) and test ----------
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
XB_dev, XB_test = Fd[SET_B].to_numpy(), Ft[SET_B].to_numpy()
oof_B = np.zeros(n_dev)
for tr, te in skf.split(XB_dev, y_dev):
    m = lr()
    m.fit(XB_dev[tr], y_dev[tr])
    oof_B[te] = m.predict_proba(XB_dev[te])[:, 1]
final_B = lr().fit(XB_dev, y_dev)

designs = {
    "conf3": {"dev": -Fd["lc_3b"].to_numpy(), "test": -Ft["lc_3b"].to_numpy(), "extra": 1.0},
    "B_LR": {"dev": oof_B, "test": final_B.predict_proba(XB_test)[:, 1], "extra": 1.0 + P15_PRICE},
}


# ---------- choose thresholds on DEV only ----------
def choose_threshold(s, slack):
    order = np.argsort(-(s + jit_dev))
    cum = np.concatenate([[0.0], np.cumsum(gain_d[order])])
    acc = (cheap_d.sum() + cum) / n_dev * 100
    k = int(np.argmax(acc >= strong_d.mean() * 100 - slack - 1e-9))
    return (np.inf, 0.0) if k == 0 else (s[order[k - 1]], k / n_dev)


print(f"Dev questions: {n_dev} | Test questions: {n_test}")
print("\n=== Thresholds chosen on train + val (frozen before looking at test) ===")
chosen = {}
for name, d in designs.items():
    for slack in (2.0, 1.0):
        thr, share = choose_threshold(d["dev"], slack)
        chosen[(name, slack)] = thr
        print(f"{name:<7} within {slack:.0f} pt: threshold = {thr:.4f}  (sends {share * 100:.0f}% of dev questions to 7B)")

# ---------- LOCKED TEST RESULTS ----------
print(f"\n=== LOCKED TEST RESULTS ({n_test} questions) ===")
print(f"Always cheap (3B): {cheap_t.mean() * 100:.1f}%   Always strong (7B): {strong_t.mean() * 100:.1f}%")
boot = rng.integers(0, n_test, size=(N_BOOT, n_test))
print(f"\n{'design':<8}{'within':>7}{'test acc %':>12}{'vs 7B (pts)':>30}{'sent to 7B %':>18}")
rows = {}
for name, d in designs.items():
    for slack in (2.0, 1.0):
        use = d["test"] >= chosen[(name, slack)]
        acc = np.where(use, strong_t, cheap_t)
        diff = acc.mean() * 100 - strong_t.mean() * 100
        diffs = [(acc[b].mean() - strong_t[b].mean()) * 100 for b in boot]
        shares = [use[b].mean() * 100 for b in boot]
        d_lo, d_hi = np.percentile(diffs, [5, 95])
        s_lo, s_hi = np.percentile(shares, [5, 95])
        rows[(name, slack)] = use.mean()
        print(
            f"{name:<8}{slack:>5.0f}pt{acc.mean() * 100:>12.1f}"
            f"{f'{diff:+.1f} ({d_lo:+.1f} to {d_hi:+.1f})':>30}"
            f"{f'{use.mean() * 100:.0f} ({s_lo:.0f}-{s_hi:.0f})':>18}"
        )

print("\n=== Cost saving % vs always-7B on the test split (price of 7B = r x price of 3B) ===")
print(f"{'design':<8}{'within':>7}{'break-even':>12}" + "".join(f"{'r=' + str(r):>8}" for r in RATIOS))
for (name, slack), share in rows.items():
    extra = designs[name]["extra"]
    be = extra / (1 - share) if share < 1 else float("inf")
    sav = [(1 - (extra + share * r) / r) * 100 for r in RATIOS]
    print(f"{name:<8}{slack:>5.0f}pt{be:>11.1f}x" + "".join(f"{v:>7.0f}%" for v in sav))

# ---------- test curve at fixed shares (for the README graph) ----------
print("\n=== Test accuracy % when a fixed X% of questions (highest score) go to 7B ===")
jit_t = rng.random(n_test) * 1e-9
gain_t = strong_t.astype(float) - cheap_t.astype(float)


def acc_at(s, share):
    k = int(round(share * n_test))
    order = np.argsort(-(s + jit_t))
    use = np.zeros(n_test, dtype=bool)
    use[order[:k]] = True
    return np.where(use, strong_t, cheap_t).mean() * 100


marks = [0, 10, 20, 30, 40, 50, 60, 80, 100]
print(f"{'strong %':<10}{'conf3':>9}{'B_LR':>9}{'random':>9}{'perfect':>9}")
for m in marks:
    p = m / 100
    rand = cheap_t.mean() * 100 + p * (strong_t.mean() - cheap_t.mean()) * 100
    print(
        f"{m:<10}{acc_at(designs['conf3']['test'], p):>9.1f}{acc_at(designs['B_LR']['test'], p):>9.1f}"
        f"{rand:>9.1f}{acc_at(gain_t, p):>9.1f}"
    )

print("\nDone. These are your final test numbers for this experiment - do not tune and re-run.")
