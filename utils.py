"""Shared helpers: JSONL IO, hashing, batched translation, BLEU/chrF, Cohen's kappa, run log."""
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import sacrebleu


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(rows, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(row, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def score(hyps, refs):
    """Corpus BLEU + chrF with the sacrebleu signature (report the signature in your slides)."""
    bleu_metric = sacrebleu.BLEU()
    bleu = bleu_metric.corpus_score(hyps, [refs])
    chrf = sacrebleu.corpus_chrf(hyps, [refs])
    return {
        "bleu": round(bleu.score, 2),
        "chrf": round(chrf.score, 2),
        "bleu_signature": str(bleu_metric.get_signature()),
    }


def translate(sources, tokenizer, model, device, batch_size=16, num_beams=4,
              max_new_tokens=256, **gen_kwargs):
    """Beam-search translation. Returns one string per source."""
    import torch
    from tqdm import tqdm

    model.eval()
    out = []
    with torch.no_grad():
        for i in tqdm(range(0, len(sources), batch_size)):
            batch = sources[i : i + batch_size]
            inputs = tokenizer(batch, return_tensors="pt", padding=True,
                               truncation=True, max_length=256).to(device)
            generated = model.generate(**inputs, num_beams=num_beams,
                                       max_new_tokens=max_new_tokens, **gen_kwargs)
            out.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))
    return out


def cohen_kappa(a, b):
    """Cohen's kappa between two equal-length label lists. None if undefined."""
    assert len(a) == len(b) and len(a) > 0
    n = len(a)
    labels = set(a) | set(b)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labels)
    if pe == 1:
        return None
    return (po - pe) / (1 - pe)


def env_info():
    import torch
    import transformers

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "sacrebleu": sacrebleu.__version__,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }


def log_run(record, path="outputs/run_log.jsonl"):
    """Append one row to the shared run log (the 'record table')."""
    record = {"timestamp": now_iso(), **record}
    append_jsonl(record, path)
