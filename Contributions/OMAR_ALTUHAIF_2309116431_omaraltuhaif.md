# Individual Contributions — NLP Project 4 (Dutch → Turkish MT)

**Name:** Omar Altuhaif (@omaraltuhaif)

**Project:** Dutch → Turkish Machine Translation — Direct vs. English-Pivot Routing (`facebook/nllb-200-distilled-600M`)

**Primary Roles:** Person 2 — Translation Pipeline: Test Split Validation, Direct & Pivot Translation Runs, Run Logging & Output Management

## 1. Dataset Validation

* **Test Split Validation (`data_loader.py`):** Regenerated the Dutch-to-Turkish (`nld_Latn → tur_Latn`) FLORES+ evaluation test split (`data/test.jsonl`, `500` items) locally and verified it against the frozen split before running any translations: its SHA-256 matches `data/FROZEN.json` (`eeb5ce68…fd6b2f`, CRLF line endings), and its LF form (`918d6a35…62c3dc`) is recorded as `test_sha256` in `outputs/run_log.jsonl`.

## 2. Machine Translation Execution

* **Translation Runs (`translate_routes.py`):** Executed both routes on Google Colab (T4 GPU) with `facebook/nllb-200-distilled-600M` (`num_beams = 4`, `max_new_tokens = 256`, `seed = 42`):

  * **Direct:** `nld_Latn → tur_Latn`

  * **English Pivot:** `nld_Latn → eng_Latn → tur_Latn`

## 3. Outputs & Repository Management

* **Run Logging (`outputs/run_log.jsonl`):** Logged run metadata (model, decoding configuration, seed, library versions, test SHA-256) and BLEU/chrF scores for the Direct, Pivot and Pivot Step 1 routes on branch `p2-translations` (merged via PR #1).

* **FLORES+ Licensing Compliance:** Committed only `run_log.jsonl`, in line with the `.gitignore` FLORES+ constraints, and shared the local output artifacts (`direct.jsonl`, `pivot.jsonl`, `test.jsonl`) with the evaluation team instead of hosting them publicly.
