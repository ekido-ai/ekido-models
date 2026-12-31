# The plan for Tasuki (decided 30 Dec 2026)

## Context
On 30 Dec 2026 our trained Qwen2.5-1.5B got 90/90 English, but 100/120 Hinglish and 79/90 Hindi on 300 sealed reviews. 900 more Hinglish training rows changed it by about one answer (`ekido-core/experiments/results/review-sentiment-hinglish-20261230`). The base model has to know the languages better. Repo: `ekido-ai/ekido-models` (public code; no weights or data in git). The research behind it is in our private notes.

## Decided (30 Dec)
| Topic | Decision |
|---|---|
| Purpose | A base for our customer tasks (sentiment, tickets, product text, FAQ, invoices) in Hindi, Hinglish, English. No general chat assistant for now |
| Size | One model of about 2B first: Qwen3.5-2B or Gemma 4 E2B (both Apache 2.0). A smaller phone model later, from it |
| Compute | Kaggle, GPU T4 x2, free (~30 h a week). Rent only if that's too slow, with the price shown first |
| Weights | Private until step 1 is done; then Piyush decides open or closed |
| Hinglish data | Real text with a clear licence (COMI-LINGUA, Sangraha) plus text written by an open teacher (Gemma 4 26B-A4B or 31B, Apache 2.0). Never a hosted model's answers |
| Success, v0 | On the 300 sealed reviews: Hinglish above 100/120, Hindi above 79/90, English not below 89/90, the paired 95% range of the gain above zero. Then compared with Gemini (gate 1, Vaibhav) |
| Name | **Tasuki** (襷): the sash ekiden runners hand to the next runner, as Ekido hands work from device to device. The first model is **Tasuki Stride** (~2B). Later models keep the running theme in English: Tasuki Sprint (small, phones), Tasuki Marathon (bigger) |
| Today's 900 reviews | The open teacher rewrites them from the same brief (minutes on Kaggle). The source list stays complete and true; no source is left out of it |

## Steps
Every step: a Kaggle notebook in `tasuki/notebooks/`, a result folder in `tasuki/results/<what>-<date>/` with settings, every answer and the limits; a PR with the report. Piyush only opens the notebook, picks GPU T4 x2 and presses Run.

**Step 0: choose the base and the teacher (about 3 to 5 Kaggle hours)**
1. Check first: transformers 5.25 (pinned in ekido-workers) and our llama.cpp pin `b1b770d` load Qwen3.5-2B and Gemma 4 E2B. If not, that is a blocker to solve before step 3, and noted.
2. Teachers Gemma 4 26B-A4B and 31B (4-bit GGUF, 17 to 18 GB, across both T4s via llama.cpp) answer the 300 sealed + 150 older reviews. Speed measured. A teacher below our 268/300 is useless as a teacher.
3. Both candidates, untrained and after the same task training as on 30 Dec (`experiments/recipes/review-sentiment-more-hinglish/run.py` settings, 1,001 rows), on the same tests.
4. A Hinglish test from COMI-LINGUA, held out of all later training. Its "main language" labels turned out to be 4,945 Hindi to 55 English, useless as a score, so the measure is the loss on held-out real COMI-LINGUA sentences, split into Latin-letter and Devanagari Hinglish, next to our task tests.
Ends with: one base and one teacher picked by numbers.

**Step 1: the base reads Hindi and Hinglish (about 20 to 30 Kaggle hours)**
- The reading material is built by `notebooks/step1a_data.ipynb` (CPU only); COMI-LINGUA's translation (`MT`) and normalisation (`TN`) columns are excluded because they started from Llama 3.3 and GPT-OSS outputs, and Llama's licence requires "Llama" in the name of any model trained on its outputs.
- On 31 Dec Piyush added PHINC, human HinGE, Dakshina Hindi and human Hinglish-TOP in `notebooks/step1a_extra.ipynb`. Mount its output with step 1a for step 1b.
- Mix: Sangraha checked Hindi, Sangraha Latin-letter Hindi, COMI-LINGUA text (minus the test part), teacher-written Hinglish business text, and about 30% English so it doesn't forget.
- First size: about 100 million tokens, run in rounds by `notebooks/step1b_read.ipynb` (A: 10M, B: 30M, C: 100M, D: more only if the curve still rises; stop if English bits per character get more than 5% worse than before training). On 30 Dec the laptop did ~1,450 tokens/s for 1.5B; measure the T4 speed in step 0 and size from that.
- LoRA continued pre-training in fp16 (T4 has no bf16); watch for loss spikes, keep checkpoints.
- Every row carries its source; `ekido_models/sources.py` and its CI check decide what may go in.
- Sangraha's Latin-letter Hindi is machine-transliterated ("ack" for "ek", "haye" for "hai"); its share is checked against the real Hinglish loss and lowered if it teaches wrong spellings.
Ends with: Hinglish and Hindi up clearly on the sealed test and held-out COMI-LINGUA loss, English not down. If not, stop and rethink before step 2.

**Step 2: the sellers' work, at scale (the core of Tasuki Stride)**
- The job catalogue is `ekido_models/jobs.py` and the generator notebook is `notebooks/step2a_seller_data.ipynb`.
- About 30 to 50 seller jobs: sorting customer messages, drafting replies in the customer's language, reviews with their reason, listings from attributes (Hindi too), invoices and orders to JSON, returns, FAQs answered only from the seller's own text, Hinglish/Hindi/English translation.
- 5,000 to 20,000 rows per job, 200,000 to 1 million in all. Sources: the open teacher; our own generators in ekido-core (`experiments/recipes/generate_*.py`) rewritten into real-sounding text by the teacher; public sets after checking where they come from (IndicAlign, Aya); later real pilot data with the seller's written consent.
- Variety on purpose: product category, language and script, length, tone, typos, hard cases (sarcasm, two problems in one message).
- Quality: two teacher runs must agree on a label, the fact check (nothing invented), no duplicates, sealed tests per job that never go into training.
- Four behaviours trained and measured: invents nothing, keeps the asked format exactly (one label, valid JSON), answers in the customer's language, leaves personal data out.
- Grown in rounds (10,000, 50,000, 200,000 rows) and stopped when the scores flatten.
- The main measure: how few rows a customer needs for a passing model (30, 100, 300 rows per job) with Tasuki against the plain base.

**Step 3: make Tasuki an Ekido base**
- Fingerprint (commit hash of the weights repo), model card listing every source and licence.
- Stored privately (Kaggle model or a private Hugging Face repo; Piyush makes the account).
- Added to `ekido-core/packages/ekido_core/ekido_core/job_spec.py` `MODEL_REVISIONS` with its pinned revision, in a new core version; prices in `quotes.py`. The signed job terms name it, so each payout proof shows which Ekido base a model started from (GPUChain).
- Blocker to solve here: the live server (8 GB) can't check a 2B model yet (separate ticket).

**Step 4: phone and server**
- GGUF via `ekido-infra/server/inference/make_gguf.py`; speed and memory on the Nothing phone and on the server.

## Research track (alongside, so the main line still ships)
Two cheap experiments on Kaggle with Qwen2.5-0.5B (our current base), the same tests as always, each with its own result page.

| | Question | Kaggle time |
|---|---|---|
| **A: loops** | Retrofit recurrent depth (a shared middle block run several times, as in arXiv 2608.11233, which did it on Qwen2.5-0.5B): with 1, 2 and 4 loops, how do the 300 sealed reviews and the held-out Hinglish loss move, and how much slower is it? | 5 to 8 hours |
| **B: tokens** | Add Hindi and Hinglish tokens (continued BPE, new rows started from the mean of their pieces, embeddings trained first): how much shorter and faster, and does quality hold? | 3 to 5 hours |

If A works, Tasuki Stride gets a loop dial: the same weights, 1 loop on a phone, more on a PC or the server. Watched but not built yet: diffusion language models (fast for short answers, but small open models and phone support are rare) and merging adapters (TIES or DARE, not plain addition).

## Reuse
- Scoring: `ekido_core.recipes.passes`, `recipe()`; gate tests via `ekido-core/experiments/e1/ask_api.py` (`TASKS`, `rows()`, incl. `reviews-sealed`).
- Training: `ekido-workers/runtime/ekido_runtime/llm.py` (`build_llm`, `encode`, `generate_answers`) and `trainer.py` (`run_logical_step`).
- The paired comparison of 30 Dec (fixed/broke, bootstrap range) for every before/after.

## Risks
- New architectures may need newer transformers/llama.cpp than our pins; those pins decide scores, so a change needs its own check.
- fp16 on T4 can be unstable for Gemma; fallback: a rented GPU for step 1 only.
- 30 Kaggle hours a week: step 1 may take two weeks.
- Teacher text can teach the teacher's style; capped share, and real Hinglish stays in the test.
- A 2B model may still lose to Gemini; v0 is judged against our own model first.

## Verification
- Each notebook writes its result folder; I re-score every answer file locally with `passes()` and compare with the notebook's numbers.
- `tasuki` CI: unit tests and `python -m ekido_models.check` (licences, no file over 2 MB).
- The sealed test file's sha256 (`d97710c1...`) is checked in every run; no sealed row may appear in any training mix (checked by text).
- Before step 3: one customer-style job trained from the Ekido base on Kaggle, then served as GGUF and its answers compared with the notebook's.
