# Notebooks

One Kaggle notebook per step. Nothing in them needs a key or a login: models and data come from their public pages, our code from the public repos at pinned commits.

## Step 0: choose the base and the teacher

| Notebook | What it does | Kaggle time |
|---|---|---|
| `step0a_teachers.ipynb` | Checks that our pinned versions (transformers 5.25, llama.cpp `b1b770d`) load Qwen3.5-2B and Gemma 4 E2B. Then Gemma 4 26B-A4B and Gemma 4 31B (4-bit, over both GPUs) answer the 300 sealed and the 150 older reviews, without and with 6 examples, and their speed is measured | about 3 to 5 hours |
| `step0b_candidates.ipynb` | Qwen3.5-2B and Gemma 4 E2B, one per GPU: scored untrained, trained exactly like our model of 30 Dec (1,001 rows, fp16), scored again, and compared row by row with that model (264 and 268 of 300) | about 2 to 4 hours |

Every step records its own error and the notebook goes on, so a failure costs one part, not the whole session.

## How to run one

1. kaggle.com, sign in, **Create > New Notebook**, then **File > Import Notebook** and choose the `.ipynb` file from this folder.
2. On the right: **Accelerator: GPU T4 x2**, **Internet: on**. (Internet needs a phone-verified account.)
3. **Run all** (or **Save Version > Save & Run All** to run it in the background, so you can close the browser).
4. When it ends: the last cell prints a summary. Open the **Output** tab and download the folder `results/`. Send it to us; we put it into `results/` here with a README.

The two notebooks don't depend on each other. Running both in the same week uses about 6 to 9 of the roughly 30 free GPU hours.
