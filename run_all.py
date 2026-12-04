"""
Step 6: run all three models on ALL questions (train + val + test) and save every answer.

Run from the project root:  python src\run_all.py
Safe to stop and restart: finished questions are skipped on the next run.
Outputs:
    results/answers_<model>.csv   (one file per model, saved as it goes)
    results/all_answers.csv       (everything side by side)
"""

import os
import re
import time

import pandas as pd
import requests

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODELS = ["qwen2.5:1.5b", "qwen2.5:3b", "qwen2.5:7b"]

INSTRUCTION = (
    "Answer the following multiple-choice question. "
    "Reply with only the letter of the correct option (A, B, C, or D) and nothing else."
)


def tag(model):
    """qwen2.5:1.5b -> 1_5b"""
    return model.split(":")[1].replace(".", "_")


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
        "options": {"temperature": 0, "num_predict": 10},
    }
    for attempt in range(2):  # one retry if something hiccups
        try:
            start = time.time()
            response = requests.post(OLLAMA_URL, json=payload, timeout=600)
            response.raise_for_status()
            seconds = time.time() - start
            data = response.json()
            text = data["message"]["content"].strip()
            match = re.search(r"\b([ABCD])\b", text.upper())
            return {
                "letter": match.group(1) if match else "?",
                "raw": text,
                "seconds": round(seconds, 3),
                "prompt_tokens": data.get("prompt_eval_count") or 0,
                "output_tokens": data.get("eval_count") or 0,
            }
        except Exception as error:
            print("  retrying after error:", error)
            time.sleep(2)
    return {"letter": "?", "raw": "ERROR", "seconds": 0, "prompt_tokens": 0, "output_tokens": 0}


# ---------- load all questions ----------
frames = []
for split in ["train", "val", "test"]:
    part = pd.read_csv(f"data/processed/{split}.csv")
    part["split"] = split
    frames.append(part)
df = pd.concat(frames, ignore_index=True)
print("Total questions:", len(df))

os.makedirs("results", exist_ok=True)

# ---------- run each model (resumable) ----------
for model in MODELS:
    path = f"results/answers_{tag(model)}.csv"
    rows = pd.read_csv(path).to_dict("records") if os.path.exists(path) else []
    done = {r["id"] for r in rows}
    todo = df[~df["id"].isin(done)]
    print(f"\n=== {model}: {len(done)} already done, {len(todo)} to go ===")
    if len(todo) == 0:
        continue

    ask(model, build_prompt(todo.iloc[0]))  # warm-up (loads the model)
    started = time.time()

    for count, (_, row) in enumerate(todo.iterrows(), start=1):
        result = ask(model, build_prompt(row))
        result["id"] = row["id"]
        rows.append(result)
        if count % 200 == 0:
            pd.DataFrame(rows).to_csv(path, index=False)
            print(f"  {count}/{len(todo)} done  ({round(time.time() - started)}s)")

    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"  finished {model} in {round(time.time() - started)}s")

# ---------- combine side by side ----------
wide = df[["id", "split", "subject", "question", "A", "B", "C", "D", "answer"]].copy()
for model in MODELS:
    part = pd.read_csv(f"results/answers_{tag(model)}.csv")
    part = part.rename(columns={c: f"{tag(model)}_{c}" for c in part.columns if c != "id"})
    wide = wide.merge(part, on="id", how="left")
    wide[f"{tag(model)}_correct"] = (wide[f"{tag(model)}_letter"] == wide["answer"]).astype(int)

wide.to_csv("results/all_answers.csv", index=False)

# ---------- summary ----------
print("\n=== Accuracy % per model, per split ===")
acc = {}
for model in MODELS:
    t = tag(model)
    acc[model] = wide.groupby("split")[f"{t}_correct"].mean().mul(100).round(1)
    acc[model]["ALL"] = round(wide[f"{t}_correct"].mean() * 100, 1)
print(pd.DataFrame(acc).to_string())

print("\n=== Accuracy % per subject (all splits) ===")
print(
    pd.DataFrame(
        {m: wide.groupby("subject")[f"{tag(m)}_correct"].mean().mul(100).round(1) for m in MODELS}
    ).to_string()
)

print("\n=== Average seconds and tokens per question ===")
for model in MODELS:
    t = tag(model)
    print(
        f"{model:<14} seconds={wide[f'{t}_seconds'].mean():.3f}  "
        f"prompt_tokens={wide[f'{t}_prompt_tokens'].mean():.1f}  "
        f"unparsed={int((wide[f'{t}_letter'] == '?').sum())}"
    )

print("\n=== Cheap vs strong (all 1,620 questions) ===")
s = wide["7b_correct"] == 1
for cheap in ["1_5b", "3b"]:
    c = wide[f"{cheap}_correct"] == 1
    print(f"\ncheap = {cheap}  vs  strong = 7b")
    print("  both right               :", int((c & s).sum()))
    print("  cheap right, strong wrong:", int((c & ~s).sum()))
    print("  cheap wrong, strong right:", int((~c & s).sum()), " <- strong model really needed")
    print("  both wrong               :", int((~c & ~s).sum()))

print("\nSaved to results/all_answers.csv")
