"""
Step 5: pilot comparison of the candidate models on 100 TRAINING questions.

Run from the project root:  python src\pilot.py
Needs: Ollama running and these models pulled:
    ollama pull qwen2.5:1.5b
    ollama pull qwen2.5:3b
    ollama pull qwen2.5:7b
Only training data is used, so the validation and test sets stay untouched.
"""

import re
import time

import pandas as pd
import requests

# 127.0.0.1 instead of "localhost": avoids a slow IPv6 lookup delay on some Windows machines
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODELS = ["qwen2.5:1.5b", "qwen2.5:3b", "qwen2.5:7b"]
N_QUESTIONS = 100
SEED = 42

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
        "options": {"temperature": 0, "num_predict": 10},
    }
    start = time.time()
    response = requests.post(OLLAMA_URL, json=payload, timeout=600)
    response.raise_for_status()
    seconds = time.time() - start
    data = response.json()
    text = data["message"]["content"].strip()
    match = re.search(r"\b([ABCD])\b", text.upper())
    letter = match.group(1) if match else "?"
    return letter, seconds, data.get("prompt_eval_count") or 0


df = (
    pd.read_csv("data/processed/train.csv")
    .sample(n=N_QUESTIONS, random_state=SEED)
    .reset_index(drop=True)
)

results = df[["id", "subject", "answer"]].copy()
summary_rows = []

for model in MODELS:
    print(f"\n=== Running {model} on {N_QUESTIONS} questions ===")
    ask(model, build_prompt(df.iloc[0]))  # warm-up call (loads the model, not counted)

    letters, times, tokens = [], [], []
    for i, row in df.iterrows():
        letter, seconds, prompt_tokens = ask(model, build_prompt(row))
        letters.append(letter)
        times.append(seconds)
        tokens.append(prompt_tokens)
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{N_QUESTIONS} done")

    results[model] = letters
    correct = sum(l == a for l, a in zip(letters, df["answer"]))
    summary_rows.append(
        {
            "model": model,
            "accuracy_%": round(100 * correct / N_QUESTIONS, 1),
            "avg_seconds": round(sum(times) / len(times), 2),
            "avg_prompt_tokens": round(sum(tokens) / len(tokens), 1),
            "unparsed_answers": letters.count("?"),
        }
    )

print("\n=== Summary per model ===")
print(pd.DataFrame(summary_rows).to_string(index=False))

print("\n=== Cheap vs strong: how often does each combination happen? ===")
strong = "qwen2.5:7b"
for cheap in ["qwen2.5:1.5b", "qwen2.5:3b"]:
    c_ok = results[cheap] == results["answer"]
    s_ok = results[strong] == results["answer"]
    print(f"\ncheap = {cheap}  vs  strong = {strong}")
    print("  both right          :", int((c_ok & s_ok).sum()))
    print("  cheap right, strong wrong:", int((c_ok & ~s_ok).sum()))
    print("  cheap wrong, strong right:", int((~c_ok & s_ok).sum()), " <- the cases a router must catch")
    print("  both wrong          :", int((~c_ok & ~s_ok).sum()))

results.to_csv("results/pilot_results.csv", index=False)
print("\nSaved to results/pilot_results.csv")
