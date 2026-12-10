# Project 4: Dutch -> Turkish, pivot vs direct (NLLB-200-distilled-600M)

Who needs it: the large Turkish-heritage community in the Netherlands and Belgium
(municipal letters, school and health information) and Dutch-Turkish business.

## Setup
    pip install -r requirements.txt
    hf auth login                  # (older: huggingface-cli login) FLORES+ is gated: accept terms on its HF page first
    export ANTHROPIC_API_KEY=...   # or OPENAI_API_KEY, depending on the judge backend

## Run order (nld_Latn -> tur_Latn; add --src tur_Latn --tgt nld_Latn for the reverse bonus)
| Step | Owner | Command | Output |
|---|---|---|---|
| 1. Freeze test set | P1 | `python data_loader.py` | data/test.jsonl, data/dev.jsonl, data/FROZEN.json (sha256) |
| 2. Both routes | P2 | `python translate_routes.py` | outputs/<dir>/direct.jsonl, pivot.jsonl (English saved), outputs/run_log.jsonl |
| 3. BLEU floor | P1 | `python evaluate.py` | bleu_report.json, route_diffs.jsonl |
| 4. Judge, 3 rounds | P3 | `python judge.py --backend anthropic --model <id> --limit 300` | judges/<name>/round1-3.jsonl, mapping.json |
| 5. Unmap + flag | P3 | `python analyze_judge.py --judge <name>` | final.jsonl, flagged_for_review.jsonl, summary.json |
| 6. Human sheet | P4 | `python calibrate.py export --judge <name> --n 100` | human_sheet.csv (reviewer fills human_choice: A/B/tie) |
| 7. Kappa | P4 | `python calibrate.py score --judge <name>` | calibration.json, disagreements.csv |
| Bonus: council | P3 | `python calibrate.py compare --judge <a> --other <b>` | kappa between judges |

## Rules to keep
- Freeze data/test.jsonl before looking at any output. Never tune on it (use data/dev.jsonl for the judge prompt).
- Do not open mapping.json or unmap until all three judge rounds are done.
- The reviewer must not see any judge output. Read disagreements.csv before trusting kappa.
- Report BLEU as the floor, then the judge results, kappa, and the problems you hit.
- Every run is logged in outputs/run_log.jsonl (model, beams, seed, date, versions, test hash, scores).
