"""Person 1: BLEU floor for both routes + paired bootstrap + per-sentence chrF differences
(the sentences where the routes differ most are the ones worth reading for your story)."""
import argparse
import json
import random

import sacrebleu

from config import SRC, TGT, direction_dir
from utils import load_jsonl, save_jsonl, score


def paired_bootstrap(h1, h2, refs, n=1000, seed=42):
    rng = random.Random(seed)
    wins = 0
    for _ in range(n):
        s = [rng.randrange(len(refs)) for _ in refs]
        r = [[refs[i] for i in s]]
        b1 = sacrebleu.corpus_bleu([h1[i] for i in s], r).score
        b2 = sacrebleu.corpus_bleu([h2[i] for i in s], r).score
        wins += b1 > b2
    return wins / n


def main(src, tgt, bootstrap=1000):
    d = direction_dir(src, tgt)
    direct, pivot = load_jsonl(d / "direct.jsonl"), load_jsonl(d / "pivot.jsonl")
    refs = [r["ref"] for r in direct]
    hd, hp = [r["hyp"] for r in direct], [r["hyp"] for r in pivot]

    report = {"direction": f"{src}->{tgt}", "direct": score(hd, refs), "pivot": score(hp, refs)}
    if bootstrap:
        report["p_direct_bleu_better_than_pivot"] = paired_bootstrap(hd, hp, refs, bootstrap)

    diffs = []
    for a, b in zip(direct, pivot):
        cd = sacrebleu.sentence_chrf(a["hyp"], [a["ref"]]).score
        cp = sacrebleu.sentence_chrf(b["hyp"], [b["ref"]]).score
        diffs.append({"id": a["id"], "src": a["src"], "ref": a["ref"], "direct": a["hyp"],
                      "pivot": b["hyp"], "english": b["english"],
                      "chrf_direct": round(cd, 1), "chrf_pivot": round(cp, 1),
                      "chrf_diff": round(cd - cp, 1)})
    diffs.sort(key=lambda r: r["chrf_diff"])
    save_jsonl(diffs, d / "route_diffs.jsonl")  # top = pivot much better, bottom = direct much better

    (d / "bleu_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src", default=SRC)
    p.add_argument("--tgt", default=TGT)
    p.add_argument("--bootstrap", type=int, default=1000)
    a = p.parse_args()
    main(a.src, a.tgt, a.bootstrap)
