# ekido-models

**Tasuki** (襷), Ekido's own base model for **Hindi and Hinglish**, made by fine-tuning an open-weight model. Every model a customer trains on Ekido will start from it, on our servers and on phones.

The name: Ekido comes from *ekiden*, the Japanese relay race, and the tasuki is the sash each runner hands to the next. Ekido hands work from device to device in the same way.

The first model is **Tasuki Stride** (about 2B). Later ones keep the running theme: Tasuki Sprint for phones, Tasuki Marathon when bigger.

**Status: research.** The plan: [docs/PLAN.md](docs/PLAN.md). No model has been trained here yet. Every result, a failed one too, goes into `results/` with its raw files.

## Why

On 30 December 2026 our trained Qwen2.5-1.5B review model got all 90 English test reviews right, but 100 of 120 Hinglish and 79 of 90 Hindi ones. 900 more Hinglish training reviews changed that by about one answer ([the run](https://github.com/ekido-ai/ekido-core/tree/main/experiments/results/review-sentiment-hinglish-20261230)). The base model has to know the languages better.

## The steps

| Step | What | Ends when |
|---|---|---|
| 0 | Candidate bases and open teacher models answer the same tests | A base is chosen by numbers |
| 1 | The base reads Hindi and Hinglish text | Hinglish and Hindi go up clearly, English doesn't go down |
| 2 | Instructions in Hindi and Hinglish | It answers well in all three |
| 3 | Name, fingerprint and model card with every source | Customer jobs can start from it |
| 4 | On a phone and on our server | Speed and memory are measured |

Candidates: Qwen3.5-2B and Gemma 4 E2B, both under Apache 2.0. Teachers, if used: open models under Apache 2.0, such as Gemma 4 26B-A4B or 31B.

## Rules

- **Only data with a clear licence.** Every source is in [`ekido_models/sources.py`](ekido_models/sources.py), with the page its licence was read on. CI fails for a training source whose licence isn't on the allowed list.
- **No answers of hosted models as training data** (Gemini and the like): their terms forbid training competing models.
- **No weights or datasets in git.** They live on Kaggle, Hugging Face or our own storage; CI refuses files over 2 MB.
- **Every number traces to a raw file** in `results/`. Measured on our own tests; no claim beyond what was measured.
- **GPUChain:** a finished base gets a fingerprint, and the signed terms of every job name it.

## Layout

```
ekido_models/   the data sources and the checks CI runs
eval/           the shared tests every candidate takes
notebooks/      Kaggle notebooks (GPU T4 x2)
results/        one folder per run: settings, every answer, a README with the limits
tests/          tests of the checks
```

## Run the checks

```
python -m unittest discover -s tests
python -m ekido_models.check
```

## Licence

The code in this repository: see [LICENSE](LICENSE). Weights made from an Apache 2.0 base keep that licence's notices; their own licence is decided before the first release.
