# Step 0: the base and the teacher (chosen 31 Dec 2026)

**Base for Tasuki Stride: `Qwen/Qwen3.5-2B`** (revision `15852e8c16360a2fea060d615a32b45270f8a8fc`).
**Teacher: Gemma 4 26B-A4B** (`ggml-org/gemma-4-26B-A4B-it-GGUF`, `gemma-4-26B-A4B-it-Q4_0.gguf`, revision `1ca99aae748b4b01f609fa51eb23682ee5f00b85`).

Every answer in the three result folders was scored again outside Kaggle with `ekido_core.recipes.passes`; all 16 totals match the notebooks.

## The candidates (step0b_candidates-20261230)

Both got the task training of 30 December (the same 1,001 rows and settings), on two T4s, one run each.

| 300 sealed reviews | Our model of 30 Dec | Qwen3.5-2B | Gemma 4 E2B | Bar in docs/PLAN.md |
|---|---:|---:|---:|---|
| Total | 268 | 282 | 283 | |
| Hinglish (of 120) | 100 | 109 | 109 | above 100 |
| Hindi (of 90) | 79 | 84 | 89 | above 79 |
| English (of 90) | 90 | 89 | 85 | not below 89 |
| Gain over our model, paired, 95% range | | +4.7 pp (1.0 to 8.7) | +5.0 pp (1.3 to 9.0) | above zero |

| | Qwen3.5-2B | Gemma 4 E2B |
|---|---:|---:|
| Peak GPU memory in training | 6.0 GB | 12.7 GB |
| Training tokens per second (T4) | 244 | 375 |
| Tokens per 100 characters: Hindi / Hinglish / English | 44 / 32 / 22 | 29 / 27 / 21 |
| Untrained, 300 sealed reviews | 93 | 68 |

Why Qwen: it is the only one that meets all four bars, and it needs half the memory, which leaves room for step 1 on a free T4 and for checking on our 8 GB server later. Gemma's real advantage is fewer Hindi tokens; research B (`notebooks/research_b_tokens.ipynb`) is about closing that gap.

## The teachers (step0a_teachers-20261230)

| | 300 sealed, no examples | 300 sealed, 6 examples | 150 older, 6 examples | Speed, one request |
|---|---:|---:|---:|---:|
| Gemma 4 31B | 299 | 299 | 147 | 5 tokens/s (2 with examples) |
| Gemma 4 26B-A4B | 294 | 298 | 148 | 20 tokens/s (9 with examples) |

Why 26B: one answer fewer on the sealed test, four times faster. Step 2 needs about 4 million generated tokens for its first round.

Both candidates also load in our pinned transformers 5.25.0 and llama.cpp `b1b770d` (`*-probe.json`, `qwen.json`, `gemma.json`).

## The reading material (step1a_data-20261230)

410.7 million characters in 204,257 documents; Hindi in Devanagari, Hindi in Latin letters and English each reached their target. Real Hinglish (COMI-LINGUA) gave only 5.7 of the planned 45 million characters: the source has no more. The shards themselves stay in the Kaggle output of `ekido-step1a-data`; `manifest.json` holds their sha256.

## What this can not show

- One training run per candidate; the one-answer gap in the totals is noise.
- Only the sentiment task. The other seller jobs come with step 2.
- Speeds are single requests on Kaggle's T4s; step 2 runs four at once.
- Teacher scores are on sentiment labels; how good its generated text is shows only in step 2's agreement rate.
