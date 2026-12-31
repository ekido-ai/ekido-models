# Step 1a reading material

Built by `notebooks/step1a_data.ipynb` (CPU only, no keys, fixed seed 20261230).
Budgets are in **characters** (not tokens), so this dataset does not depend on which base model wins step 0.

## Format

Gzip JSON-lines shards (`<part>_<nnnn>.jsonl.gz`, target ~100 MB compressed each). Each line has:
`{"text", "source", "licence", "part"}`.
Exact file lists, pinned revisions, filter counts and every shard SHA-256 are in `manifest.json`.

## Mix

| Part | Source | Licence | Target chars | Kept chars | Shortfall | Docs kept |
|---|---|---|---:|---:|---:|---:|
| `hinglish` | LingoIITGN/COMI-LINGUA (Sentences column only) | `cc-by-4.0` | 45,000,000 | 5,690,365 | 39,309,635 | 53,945 |
| `hindi_deva` | ai4bharat/sangraha (verified/hin) | `cc-by-4.0` | 180,000,000 | 180,000,469 | 0 | 83,081 |
| `hindi_latn` | ai4bharat/sangraha (synthetic/hin_Latn) | `cc-by-4.0` | 90,000,000 | 90,003,933 | 0 | 21,936 |
| `english` | HuggingFaceFW/fineweb (sample/10BT) | `odc-by` | 135,000,000 | 135,005,323 | 0 | 45,295 |
| **Total** | | | **450,000,000** | **410,700,090** | | **204,257** |

## Sources and licences

- **Sangraha** (`ai4bharat/sangraha`, `cc-by-4.0`): `verified/hin/*.parquet` for Devanagari Hindi and `synthetic/hin_Latn/*.parquet` for romanised Hindi.
- **COMI-LINGUA** (`LingoIITGN/COMI-LINGUA`, `cc-by-4.0`): ONLY the original `Sentences` column of `*_train.csv` files. The translation (`MT`) and normalisation (`TN`) columns are never read because they started from Llama 3.3 and GPT-OSS outputs, and Llama's licence requires "Llama" in the name of any model trained on its outputs.
- **FineWeb (English)** (`HuggingFaceFW/fineweb`, `odc-by`): sample from `sample/10BT/*.parquet`. Licence: Open Data Commons Attribution License (ODC-By) v1.0 (`https://opendatacommons.org/licenses/by/1-0/`), also subject to CommonCrawl's Terms of Use (`https://commoncrawl.org/terms-of-use`).

## Filters (in order)

1. Streaming read over HTTP (range reads for Parquet row groups, streaming read for CSVs) with fixed seed.
2. Length: drop documents under 50 chars; split documents over 20,000 chars at sentence ends.
3. Script: `hindi_deva` >= 70% Devanagari letters; `hindi_latn` < 5% Devanagari and >= 70% Latin letters; `english` >= 80% Latin letters; `hinglish` >= 50% (Devanagari + Latin) letters.
4. Exact duplicates (lowercase, collapsed spaces) removed across all parts (`hinglish` processed first).
5. Personal data: drop documents matching email, Indian phone (`+91` or 10 digits starting 6-9), or Aadhaar-like 12-digit patterns.
6. Contamination: drop any document containing any of the 300 sealed reviews, 150 older reviews (`ekido-core` commit `686ce60498caacb5d87e5daf44bf9277ec5241d6`), or any COMI-LINGUA `*_test.csv` sentence.

## Limits

- Budgets are in characters, not tokens; actual token count depends on the chosen base tokenizer.
- COMI-LINGUA is smaller than its 45M-character target; the shortfall is recorded and not filled from another source.
- `sangraha` `synthetic/hin_Latn` is machine-transliterated Wikipedia text and contains non-standard spellings (for example, `ack` for `ek`, `haye` for `hai`).
- Duplicate removal is exact (after lowercasing and collapsing spaces), not fuzzy/near-duplicate.
- Regex personal-data checks can miss unusual formats and can drop harmless 10- or 12-digit IDs or timestamps.
- Contamination checks use normalized exact matching and substring containment; paraphrases are not caught.
- FineWeb is English web data and inherits CommonCrawl's Terms of Use.
