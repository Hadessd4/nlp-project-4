# Individual Contributions — NLP Project 4 (Dutch → Turkish MT)

**Name:** Doruk Ünsal

**Project:** Dutch → Turkish Machine Translation — Direct vs. English-Pivot Routing (`facebook/nllb-200-distilled-600M`)

**Primary Roles:** Dataset Freezing & Automatic Evaluation, Blind Human Calibration, Error Analysis, Repository Maintenance & Final Presentation

## 1. Dataset Freezing & Automatic Evaluation Floor

* **Frozen Split Creation (`data_loader.py`):** Sampled and froze the FLORES+ (`nld_Latn`, `eng_Latn`, `tur_Latn`) splits (`50` dev in `data/dev.jsonl`, `500` test in `data/test.jsonl`) and generated `data/FROZEN.json` with SHA-256 hashes before any model outputs were inspected.

* **Automatic Metrics (`evaluate.py`):** Computed corpus-level BLEU and chrF scores (`outputs/nld_Latn-tur_Latn/bleu_report.json`) and generated `route_diffs.jsonl` for qualitative comparison:

  * **Direct (`nld_Latn → tur_Latn`):** `12.99` BLEU / `45.52` chrF *(Baseline)*

  * **Pivot (`nld_Latn → eng_Latn → tur_Latn`):** **`14.63` BLEU / `47.64` chrF** (`+1.64` BLEU / `+2.12` chrF)

  * **Pivot Step 1 (`nld_Latn → eng_Latn`):** `32.48` BLEU / `59.34` chrF

## 2. Blind Human Calibration & Judge Auditing

* **Blind Bilingual Evaluation (`n = 100`):** Evaluated 100 held-out Dutch → Turkish translation pairs (`human_sheet.csv`) without seeing system identities or judge outputs (49 Pivot, 39 Direct, 12 Tie).

* **Calibration Scoring (`calibrate.py score`):** Computed agreement metrics and confusion matrices for both judges against the blind human labels:

  * **Qwen2.5-7B (`llm_baseline`):** Raw agreement = **55.4%** (36/65), Cohen's $\kappa = 0.194$ *(slight)*.

  * **Jev (`jev`, Bonus):** Raw agreement = **63.6%** (42/66), Cohen's $\kappa = 0.320$ *(fair)* — an improvement of **+8.2 pts** raw agreement and **+0.126** $\kappa$.

* **Data Integrity Audit:** Detected that `jev/final.jsonl` initially contained a duplicate copy of `llm_baseline/final.jsonl` (producing identical calibration counts), coordinated replacement with the real Jev run (113 pivot / 104 review / 70 direct / 13 tie), re-scored `jev`, and verified distinct outputs.

## 3. Qualitative Error Analysis & Benchmark Diagnostics

* Audited `route_diffs.jsonl` and both `disagreements.csv` files (`llm_baseline` and `jev`) to move beyond corpus BLEU/chrF and explain *why* scores and kappas behaved as observed:

  * **Pivot Win (`devtest-760`):** Identified Direct multi-sentence truncation (dropping the entire second Dutch sentence).

  * **Direct Win (`devtest-842`):** Traced cascading two-hop English pivot error (*stijgbeugels* → *"Lift brackets"* → *asansör destekleri* / *otelin*).

  * **Judge Comparison (`devtest-395`):** Showed Jev catching a semantic inversion (*buiten* "outside" → *dışlanmıştı* "ostracized") blindly in Rounds 1–2, whereas Qwen only flagged a conflict in Round 3.

  * **Modest $\kappa$ Explanation (`devtest-195`):** Documented LLM judge tie aversion (Qwen 2.0%, Jev 4.3% vs. Human 12.0%).

  * **FLORES+ Reference Drift (`devtest-862`):** Identified English-hub reference drift where `Ref (TR)` injected *antika* absent from the Dutch source.

## 4. Repository Management & Reproducibility

* Maintained the GitHub repository (`main` branch), verified frozen split alignment (500 test IDs across Windows CRLF / Linux LF line endings), and ensured `httpx` was included in `requirements.txt` for the Jev backend.

* Verified and pushed all public evaluation artifacts (`bleu_report.json`, both `calibration.json` files, `README.md`, `LICENSE`) while keeping gated FLORES+ text files (`.jsonl`, `.csv`, `mapping.json`) local and excluded from public hosting.