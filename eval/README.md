# Tests

Every candidate takes the same tests, before and after training:

1. The 300 sealed reviews (English, Hinglish, Hindi), in `ekido-core/experiments/recipes/review-sentiment-more-hinglish/test2.jsonl`.
2. A Hinglish test from COMI-LINGUA, removed from training first.
3. Ticket sorting and product descriptions, as in gate 1.
4. English must not get worse.

Always measured as well: tokens per 100 characters in each language, speed, and memory.
