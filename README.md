# LLM cost-quality cascade: when is the cheap model enough?

A small, fully local experiment on one question: **can a cheap LLM's own confidence tell us when to escalate to a stronger one?**

A 3B model (Qwen2.5-3B) answers first. If it is unsure, a 7B model (Qwen2.5-7B) takes over. Both run locally with [Ollama](https://ollama.com). Everything here was evaluated on multiple-choice questions with known answers, so correctness is exact (no LLM judge).

## Main findings

| Question | Result |
|---|---|
| Can the question text alone predict which questions the 3B will get wrong? | Barely. A text-only router reached AUC 0.559 (0.5 = random). |
| Can the 3B's answer confidence? | Yes. AUC 0.726 on finance questions, 0.810 on six unseen subjects. |
| Does it hold up on a locked test set? | Yes. See below. |
| Does it transfer to other subjects with the threshold frozen? | Yes. See below. |
| Does a machine-learning router beat the simple confidence rule? | Not clearly. It ranks slightly better (AUC +0.023) but needs a second cheap call and shows no clear gain at the operating point. |

### Locked test set (324 finance/business questions, thresholds chosen on train + val only)

Always 3B: 67.6%. Always 7B: 78.1%.

| Rule | Accuracy | Gap to 7B (90% range) | Questions sent to 7B |
|---|---|---|---|
| "within 2 points" | 75.9% | -2.2 (-3.7 to -0.3) | 42% |
| "within 1 point" | 77.2% | -0.9 (-2.2 to 0.0) | 48% |

### Unseen subjects (1,112 questions, same frozen thresholds, no retuning)

Always 3B: 72.8%. Always 7B: 82.3%.

| Rule | Accuracy | Gap to 7B (90% range) | Questions sent to 7B |
|---|---|---|---|
| "within 2 points" | 80.4% | -1.9 (-3.1 to -0.6) | 32% |
| "within 1 point" | 81.0% | -1.3 (-2.2 to -0.2) | 41% |

The rule sent far more statistics questions (the hardest subject for the 3B) to the 7B than history or sociology questions, without being told the subject.

### Simulated cost

The cascade always pays for the cheap call, so it only saves money if the strong model is sufficiently more expensive. Costs below are **simulated** from assumed price ratios, not real bills.

| Price of one 7B call vs one 3B call | Saving, finance test ("within 2") | Saving, unseen subjects ("within 2") |
|---|---|---|
| 3x | 25% | 35% |
| 5x | 38% | 48% |
| 10x | 48% | 58% |
| 20x | 53% | 63% |

Break-even is roughly 1.5x to 1.9x. Published prices for small models vary a lot between providers, so treat the ratio as a range, not a single number.

## Limitations (please read)

- Multiple-choice questions only, in one format, with one model family. Not tested on free-form generation.
- The strong model is a 7B, not a frontier model. Real routing setups often have much larger price gaps.
- The finance test set is small (324 questions), so every result has a wide range.
- The "within 2 points" rule landed 2.2 points below the 7B on the finance test set, and two unseen subjects (government, geography) landed slightly more than 2 points below.
- Part of the "needs the strong model" label is luck (a lucky guess looks like knowledge on 4-option questions), so no router can reach the perfect-router ceiling.
- Costs are simulated. The 1.5B call price in the two-model variant is an assumption.
- The 3B letters in the confidence run matched the earlier run on 98.6% of questions (small GPU numerical noise).

## How it was built (scripts in `src/`, in order)

| Script | What it does |
|---|---|
| `collect_data.py` | Downloads 7 finance/business MMLU subjects (1,620 questions) |
| `prepare_data.py` | Removes empty rows and exact duplicates, splits 60/20/20 by subject |
| `test_models.py`, `pilot.py` | Checks the local models, pilots 1.5B / 3B / 7B on 100 training questions |
| `run_all.py` | Runs all three models on all questions |
| `make_labels.py` | Label: "needs strong" = cheap wrong and strong right |
| `router_v1.py` | Text-only router baseline (embeddings + logistic regression) |
| `collect_confidence.py` | Reads the 3B and 1.5B answer-letter probabilities |
| `router_v2.py` | Confidence-based routers, 5-fold cross-validation on train + val |
| `cost_analysis.py` | Break-even price ratios and bootstrap ranges |
| `final_test.py` | One-shot evaluation on the locked test split |
| `generalization.py` | Applies the frozen thresholds to six unseen MMLU subjects |
| `api.py` | FastAPI service and demo page for the cascade |

## Run it yourself

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
ollama pull qwen2.5:1.5b
ollama pull qwen2.5:3b
ollama pull qwen2.5:7b
python src\collect_data.py
python src\prepare_data.py
python src\run_all.py
```

Then continue through the scripts in the order above. For the demo:

```
python src\api.py
```

and open http://127.0.0.1:8000.

## Notes

- Data comes from the public MMLU benchmark (`cais/mmlu` on Hugging Face). The `data/` folder is not committed; the scripts recreate it.
- The test split was evaluated once, after all design choices were frozen.
