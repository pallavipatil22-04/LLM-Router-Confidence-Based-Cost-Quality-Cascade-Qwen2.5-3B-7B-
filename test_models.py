"""
Step 4: test the two local models (cheap and strong) through Ollama.

Run from the project root:  python src\test_models.py
Needs: Ollama running, and both models already pulled.
"""

import re
import time

import pandas as pd
import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
MODELS = {"cheap": "qwen2.5:3b", "strong": "qwen2.5:7b"}
N_QUESTIONS = 5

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
        "options": {"temperature": 0, "num_predict": 10},
    }
    start = time.time()
    response = requests.post(OLLAMA_URL, json=payload, timeout=300)
    response.raise_for_status()
    seconds = time.time() - start
    data = response.json()
    text = data["message"]["content"].strip()
    match = re.search(r"\b([ABCD])\b", text.upper())
    letter = match.group(1) if match else "?"
    return {
        "raw": text,
        "letter": letter,
        "seconds": round(seconds, 2),
        "prompt_tokens": data.get("prompt_eval_count"),
        "output_tokens": data.get("eval_count"),
    }


df = pd.read_csv("data/processed/train.csv").head(N_QUESTIONS)

for tier, model in MODELS.items():
    print(f"\n=== {tier.upper()} model: {model} ===")
    correct = 0
    for _, row in df.iterrows():
        result = ask(model, build_prompt(row))
        is_right = result["letter"] == row["answer"]
        correct += int(is_right)
        print(
            f"{row['id']:<45} model={result['letter']} truth={row['answer']} "
            f"{'OK ' if is_right else 'WRONG'} | {result['seconds']}s | "
            f"tokens in/out = {result['prompt_tokens']}/{result['output_tokens']} | raw={result['raw']!r}"
        )
    print(f"Correct: {correct}/{N_QUESTIONS}")

print("\nNote: the very first question of each model is slower because the model is loading.")
