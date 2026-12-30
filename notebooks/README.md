# Notebooks

One Kaggle notebook per step. Nothing in them needs a key or a login: models and data come from their public pages, our code from the public repos at pinned commits.

## Step 0: choose the base and the teacher

| Notebook | What it does | Kaggle time |
|---|---|---|
| `step0a_teachers.ipynb` | Checks that our pinned versions (transformers 5.25, llama.cpp `b1b770d`) load Qwen3.5-2B and Gemma 4 E2B. Then Gemma 4 26B-A4B and Gemma 4 31B (4-bit, over both GPUs) answer the 300 sealed and the 150 older reviews, without and with 6 examples, and their speed is measured | about 3 to 5 hours |
| `step0b_candidates.ipynb` | Qwen3.5-2B and Gemma 4 E2B, one per GPU: scored untrained, trained exactly like our model of 30 Dec (1,001 rows, fp16), scored again, and compared row by row with that model (264 and 268 of 300) | about 2 to 4 hours |

## Step 1: read Hindi and Hinglish text

| Notebook | What it does | Accelerator | Kaggle time |
|---|---|---|---|
| `step1a_data.ipynb` | Streams about 450 million characters of Hindi (Sangraha verified), romanised Hindi (Sangraha synthetic `hin_Latn`), Hinglish (COMI-LINGUA `Sentences` column only) and English (FineWeb `sample-10BT`). Filters by length, script, duplicates, personal data and test contamination (300 sealed reviews, 150 older reviews and all COMI-LINGUA test sentences). Writes gzip JSON-lines shards (~100 MB each), `manifest.json` and `README.md` to `/kaggle/working/results/step1a_data/` | **CPU (no GPU needed)**, Internet on | about 20 to 45 minutes |

## Research track

| Notebook | What it does | Accelerator | Kaggle time |
|---|---|---|---|
| `research_a_loops.ipynb` | Retrofits recurrent depth into `Qwen/Qwen2.5-0.5B-Instruct` (layers `[6, 18)` looped with a gated re-entry bridge, arXiv:2608.11233, and a recurrence curriculum, arXiv:2511.07384). Runs `control` (`k=1`) and `loops` (curriculum over `{1, 2, 4}`) in parallel, one per T4: short reading sample (~8M tokens from Sangraha and COMI-LINGUA `Sentences` only), then the 1,001-row task training of 30 Dec in fp16. Scores the 300 sealed and 150 older reviews, Hinglish bits per character, speed and peak memory at `k=1, 2, 4, 6` | GPU T4 x2, Internet on | about 1 to 3 hours |

Every step records its own error and the notebook goes on, so a failure costs one part, not the whole session.

## How to run one

1. kaggle.com, sign in, **Create > New Notebook**, then **File > Import Notebook** and choose the `.ipynb` file from this folder.
2. On the right: **Accelerator: GPU T4 x2**, **Internet: on**. (Internet needs a phone-verified account.)
3. **Run all** (or **Save Version > Save & Run All** to run it in the background, so you can close the browser).
4. When it ends: the last cell prints a summary. Open the **Output** tab and download the folder `results/`. Send it to us; we put it into `results/` here with a README.

The two notebooks don't depend on each other. Running both in the same week uses about 6 to 9 of the roughly 30 free GPU hours.
| `research_b_tokens.ipynb` | Tests adding +2,000 and +8,000 Hindi/Hinglish tokens to `Qwen/Qwen2.5-0.5B-Instruct` by continued BPE (arXiv 2610.15373) with mean-of-pieces embedding init, two-stage adaptation (arXiv 2607.15232) and the 30 Dec task training, against a same-training control arm. Measures tokens/100 chars, held-out COMI-LINGUA bits per character, 300/150 scores with paired comparison, generation speed, peak memory, and `llama.cpp` `b1b770d` f16 GGUF conversion + 20-review agreement. Small reading sample (~3–3.5M base tokens/stage), far below the ~200M tokens where arXiv 2406.14670 finds recovery | **GPU T4 x2** (fp16), Internet on | about 2 to 4 hours |
