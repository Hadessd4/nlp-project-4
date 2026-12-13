Dutch -> Turkish, Pivot vs. Direct (NLLB-200-distilled-600M)

**Who needs it:** The large Turkish-heritage community in the Netherlands and Belgium
(municipal letters, school, legal, and healthcare information) and Dutch–Turkish business,
where omissions or meaning inversions carry real-world consequences.

## Experimental Setup
- **Translation model:** `facebook/nllb-200-distilled-600M` (single shared checkpoint for both routes)
- **Routes & language tags:** Direct (`nld_Latn -> tur_Latn`) vs. Pivot (`nld_Latn -> eng_Latn -> tur_Latn`, forced via `forced_bos_token_id`; intermediate English saved)
- **Decoding & seed:** Beam search (`num_beams = 4`), `seed = 42`
- **Dataset:** FLORES+ (`openlanguagedata/flores_plus`, 2,009 parallel sentences: 997 `dev` + 1,012 `devtest`)
- **Frozen splits & evaluation funnel:** `50` dev (`data/dev.jsonl`) + `500` frozen test (`data/test.jsonl`) -> `500` BLEU/chrF -> `300` 3-round judged -> `100` blind human-calibrated
- **Judges:** Qwen2.5-7B (`llm_baseline`, baseline) and Jev / TypeSafe AI (`jev`, bonus)

## Results Summary

### 1. Automatic Floor (`n = 500`, `outputs/nld_Latn-tur_Latn/bleu_report.json`)
| Route | BLEU | chrF | Delta vs. Direct |
|---|---:|---:|---|
| Direct (`nld_Latn -> tur_Latn`) | 12.99 | 45.52 | Baseline |
| **Pivot (`nld_Latn -> eng_Latn -> tur_Latn`)** | **14.63** | **47.64** | **+1.64 BLEU / +2.12 chrF** |
| *Pivot Step 1 (`nld_Latn -> eng_Latn`)* | *32.48* | *59.34* | *Intermediate step (to English)* |

### 2. Three-Round Judge Comparison (`n = 300`)
| Metric | Qwen2.5-7B (`llm_baseline`) | Jev (`jev`, Bonus) |
|---|---:|---:|
| Final verdicts (Pivot / Direct / Tie / Review) | 89 / 84 / 6 / 121 | 113 / 70 / 13 / 104 |
| Chose Position A (Round 1 / Round 2) | 56.7% / 56.7% *(favors A)* | 36.7% / 34.3% *(favors B)* |
| Round 1–Round 2 swap consistency | 60.0% | **65.3%** |
| Round 3 reference conflicts | 34 | **16** |
| JSON parse errors | 16 | **0** |
| **Inter-judge agreement (`n = 124` decided)** | **Cohen's kappa = 0.747** *(substantial)* | |

### 3. Blind Human Calibration (`n = 100`; Human labels: 49 Pivot, 39 Direct, 12 Tie)
| Metric | Qwen2.5-7B (`llm_baseline`) | Jev (`jev`, Bonus) | Gain (Jev vs. Qwen) |
|---|---:|---:|---:|
| Judge abstained (`review`, skipped) | 35 | 34 | -1 |
| Items compared (`n_compared`) | 65 | 66 | +1 |
| Raw agreement | 55.4% (36/65) | **63.6% (42/66)** | **+8.2 pts** |
| **Cohen's kappa** | **0.194** *(slight)* | **0.320** *(fair)* | **+0.126** |

## Key Findings & Problems Hit
- **Pivot beats Direct across every metric:** Automatic scores (+1.64 BLEU / +2.12 chrF), both judges, and blind human review (49 vs. 39, 12 ties) consistently prefer English-pivot routing on NLLB-200-600M.
- **Complementary failure modes:** Direct frequently truncates multi-sentence Dutch inputs (e.g., `devtest-760` drops the entire second sentence), while Pivot risks two-hop lexical drift (`devtest-842`: NL *stijgbeugels* -> EN *"Lift brackets"* -> TR *asansör destekleri* / *otelin*). Saving the intermediate English text isolates which hop failed.
- **Why Jev beat Qwen:** Round 2 A/B swapping exposed opposite position biases (Qwen favored A; Jev favored B), and Jev's structured backend eliminated Qwen's 16 JSON parse errors while catching semantic inversions blindly (`devtest-395`: Direct flipped *buiten* "outside" to *dışlanmıştı* "ostracized").
- **Why human-judge kappa stays modest:** Both judges exhibit tie aversion (Qwen 2.0%, Jev 4.3% vs. Human 12.0%, e.g., `devtest-195`).
- **Benchmark & reproducibility checks:** Cross-OS line endings (Windows CRLF vs. Linux LF) shifted `FROZEN.json` SHA-256 hashes, so exact 500-ID ordering was verified directly. Inspecting `disagreements.csv` also caught FLORES+ English-hub reference drift (e.g., `devtest-862` injects *antika* absent from Dutch) and an earlier duplicated `jev/final.jsonl` before final calibration.

## Setup
```bash
pip install -r requirements.txt
hf auth login                  # (older: huggingface-cli login) FLORES+ is gated: accept terms on its HF page first
# Set the API key / endpoint env var required by your chosen judge backend (e.g., Jev, OpenAI, Anthropic, or local vLLM/Ollama)
