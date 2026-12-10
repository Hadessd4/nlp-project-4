"""Person 2: run BOTH routes with the SAME NLLB checkpoint on the SAME frozen items.
  direct: src -> tgt                        (one call)
  pivot : src -> eng_Latn -> tgt            (two calls; English string is saved)
Beam search, 4 beams, same for both. Settings, seed, date and test-set hash go to the run log.
Reverse direction (bonus):  python translate_routes.py --src tur_Latn --tgt nld_Latn
"""
import argparse
import random

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from config import MAX_NEW_TOKENS, MODEL, NUM_BEAMS, PIVOT, SEED, SRC, TGT, direction_dir
from utils import env_info, load_jsonl, log_run, save_jsonl, score, sha256_file, translate


def main(src, tgt, test_path="data/test.jsonl", batch_size=16):
    if PIVOT in (src, tgt):
        raise SystemExit("Both endpoints must be non-English.")
    random.seed(SEED)
    torch.manual_seed(SEED)
    env = env_info()
    device = env["device"]

    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL).to(device)
    toks = {c: AutoTokenizer.from_pretrained(MODEL, src_lang=c) for c in (src, PIVOT)}
    bos = {c: toks[src].convert_tokens_to_ids(c) for c in (tgt, PIVOT)}

    rows = load_jsonl(test_path)
    sources = [r[src] for r in rows]
    refs = [r[tgt] for r in rows]
    out_dir = direction_dir(src, tgt)
    test_hash = sha256_file(test_path)
    gen = dict(num_beams=NUM_BEAMS, max_new_tokens=MAX_NEW_TOKENS, batch_size=batch_size)

    # direct
    direct = translate(sources, toks[src], model, device, forced_bos_token_id=bos[tgt], **gen)
    # pivot: step 1 (src -> eng), step 2 (eng -> tgt)
    english = translate(sources, toks[src], model, device, forced_bos_token_id=bos[PIVOT], **gen)
    pivot = translate(english, toks[PIVOT], model, device, forced_bos_token_id=bos[tgt], **gen)

    save_jsonl([{"id": r["id"], "src": s, "ref": ref, "hyp": h}
                for r, s, ref, h in zip(rows, sources, refs, direct)], out_dir / "direct.jsonl")
    save_jsonl([{"id": r["id"], "src": s, "ref": ref, "english": e, "hyp": h}
                for r, s, ref, e, h in zip(rows, sources, refs, english, pivot)],
               out_dir / "pivot.jsonl")

    common = {"direction": f"{src}->{tgt}", "model": MODEL, "num_beams": NUM_BEAMS,
              "max_new_tokens": MAX_NEW_TOKENS, "seed": SEED, "n_items": len(rows),
              "test_sha256": test_hash, **env}
    for route, hyps in (("direct", direct), ("pivot", pivot)):
        m = score(hyps, refs)
        log_run({**common, "route": route, **m})
        print(f"{route:>6}: BLEU {m['bleu']:.2f} | chrF {m['chrf']:.2f}")

    if PIVOT in rows[0]:  # which step made the error? check step 1 against the English reference
        m1 = score(english, [r[PIVOT] for r in rows])
        log_run({**common, "route": "pivot_step1_src_to_eng", **m1})
        print(f"pivot step 1 ({src}->eng) vs English reference: "
              f"BLEU {m1['bleu']:.2f} | chrF {m1['chrf']:.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src", default=SRC)
    p.add_argument("--tgt", default=TGT)
    p.add_argument("--test", default="data/test.jsonl")
    a = p.parse_args()
    main(a.src, a.tgt, a.test)
