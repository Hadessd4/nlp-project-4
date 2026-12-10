"""Person 1: build and FREEZE the held-out test set from FLORES+ (multi-parallel).
Every row holds the same sentence in all languages, keyed by NLLB codes:
  {"id": "devtest-123", "nld_Latn": "...", "tur_Latn": "...", "eng_Latn": "..."}
The eng_Latn column is kept so you can check the pivot's first step.

FLORES+ is gated: accept the terms on
https://huggingface.co/datasets/openlanguagedata/flores_plus and log in (`hf auth login` or `huggingface-cli login`).
"""
import argparse
import json
import random
from pathlib import Path

from datasets import load_dataset

from config import PIVOT, SEED, SRC, TGT
from utils import now_iso, save_jsonl, sha256_file


def load_flores(split, langs):
    per_lang = {}
    for code in langs:
        try:
            ds = load_dataset("openlanguagedata/flores_plus", code, split=split)
        except Exception as e:
            raise SystemExit(
                f"Could not load FLORES+ ({code}, {split}): {e}\n"
                "Check that you (1) accepted the terms at "
                "https://huggingface.co/datasets/openlanguagedata/flores_plus and "
                "(2) are logged in: run `hf auth login` (or `huggingface-cli login`), "
                "or set the HF_TOKEN environment variable.")
        per_lang[code] = {row["id"]: row["text"].strip() for row in ds}
    ids = sorted(set.intersection(*[set(d) for d in per_lang.values()]))
    return [{"id": f"{split}-{i}", **{c: per_lang[c][i] for c in langs}} for i in ids]


def main(n_test=500, n_dev=50, out_dir="data", force=False):
    out = Path(out_dir)
    frozen = out / "FROZEN.json"
    if frozen.exists() and not force:
        raise SystemExit("Test set already frozen (data/FROZEN.json). Use --force only if "
                         "nobody has looked at any output yet.")
    langs = [SRC, TGT, PIVOT]
    rng = random.Random(SEED)

    devtest = load_flores("devtest", langs)
    rng.shuffle(devtest)
    test = devtest[:n_test]

    dev = load_flores("dev", langs)
    rng.shuffle(dev)
    dev = dev[:n_dev]  # use ONLY to develop the judge prompt, never for reporting

    save_jsonl(test, out / "test.jsonl")
    save_jsonl(dev, out / "dev.jsonl")
    meta = {"frozen_at": now_iso(), "seed": SEED, "n_test": len(test), "n_dev": len(dev),
            "languages": langs, "source": "openlanguagedata/flores_plus (devtest / dev)",
            "test_sha256": sha256_file(out / "test.jsonl")}
    frozen.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n_test", type=int, default=500)
    p.add_argument("--n_dev", type=int, default=50)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    main(a.n_test, a.n_dev, force=a.force)
