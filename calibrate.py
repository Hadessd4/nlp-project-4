"""Person 4: calibrate the judge against an independent bilingual reviewer.
  1) export : writes human_sheet.csv (no judge answers shown). Reviewer fills human_choice = A / B / tie.
  2) score  : Cohen's kappa judge vs reviewer for THIS direction + a file of disagreements to read.
  3) compare: Cohen's kappa between two judges (council-of-judges bonus).
Run separately for each direction."""
import argparse
import csv
import json
import random

from analyze_judge import to_system  # noqa: F401  (kept for reuse)
from config import SEED, SRC, TGT, direction_dir
from judge import other
from utils import cohen_kappa, load_jsonl


def paths(src, tgt, judge):
    d = direction_dir(src, tgt)
    return d, d / "judges" / judge


def export(src, tgt, judge, n):
    d, j = paths(src, tgt, judge)
    mapping = json.loads((j / "mapping.json").read_text(encoding="utf-8"))
    direct = {x["id"]: x for x in load_jsonl(d / "direct.jsonl")}
    pivot = {x["id"]: x for x in load_jsonl(d / "pivot.jsonl")}
    ids = list(mapping)
    random.Random(SEED + 1).shuffle(ids)
    ids = ids[:n]
    with open(j / "human_sheet.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "source", "option_A", "option_B", "human_choice", "notes"])
        for i in ids:
            a_sys = mapping[i]
            texts = {"direct": direct[i]["hyp"], "pivot": pivot[i]["hyp"]}
            w.writerow([i, direct[i]["src"], texts[a_sys], texts[other(a_sys)], "", ""])
    print(f"Wrote {j / 'human_sheet.csv'} ({len(ids)} items). Reviewer must NOT see judge outputs.")


def score_cmd(src, tgt, judge, sheet):
    d, j = paths(src, tgt, judge)
    mapping = json.loads((j / "mapping.json").read_text(encoding="utf-8"))
    final = {x["id"]: x["final"] for x in load_jsonl(j / "final.jsonl")}
    direct = {x["id"]: x for x in load_jsonl(d / "direct.jsonl")}
    pivot = {x["id"]: x for x in load_jsonl(d / "pivot.jsonl")}

    human, skipped_review = {}, 0
    with open(sheet, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            c = row["human_choice"].strip()
            if not c:
                continue
            c = c.upper() if c.upper() in ("A", "B") else c.lower()
            if c in ("A", "B"):
                a_sys = mapping[row["id"]]
                human[row["id"]] = a_sys if c == "A" else other(a_sys)
            elif c == "tie":
                human[row["id"]] = "tie"

    ids = [i for i in human if final[i] != "review"]
    skipped_review = sum(final[i] == "review" for i in human)
    h, jd = [human[i] for i in ids], [final[i] for i in ids]
    kappa = cohen_kappa(h, jd) if ids else None

    labels = ["direct", "pivot", "tie"]
    confusion = {f"human_{a}": {f"judge_{b}": sum(1 for x, y in zip(h, jd) if x == a and y == b)
                                for b in labels} for a in labels}
    report = {"direction": f"{src}->{tgt}", "judge": judge, "n_labelled_by_human": len(human),
              "judge_said_review_skipped": skipped_review, "n_compared": len(ids),
              "raw_agreement": round(sum(x == y for x, y in zip(h, jd)) / len(ids), 3) if ids else None,
              "cohens_kappa": round(kappa, 3) if kappa is not None else None,
              "confusion": confusion}
    (j / "calibration.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    with open(j / "disagreements.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "source", "direct", "pivot", "reference", "human", "judge"])
        for i in ids:
            if human[i] != final[i]:
                w.writerow([i, direct[i]["src"], direct[i]["hyp"], pivot[i]["hyp"],
                            direct[i]["ref"], human[i], final[i]])
    print(json.dumps(report, indent=2))
    print(f"Read {j / 'disagreements.csv'} before trusting the score.")


def compare_cmd(src, tgt, judge, other_judge):
    d = direction_dir(src, tgt)
    f1 = {x["id"]: x["final"] for x in load_jsonl(d / "judges" / judge / "final.jsonl")}
    f2 = {x["id"]: x["final"] for x in load_jsonl(d / "judges" / other_judge / "final.jsonl")}
    ids = [i for i in f1 if i in f2 and "review" not in (f1[i], f2[i])]
    k = cohen_kappa([f1[i] for i in ids], [f2[i] for i in ids]) if ids else None
    print(json.dumps({"judges": [judge, other_judge], "n_compared": len(ids),
                      "cohens_kappa": round(k, 3) if k is not None else None}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["export", "score", "compare"])
    p.add_argument("--src", default=SRC)
    p.add_argument("--tgt", default=TGT)
    p.add_argument("--judge", required=True)
    p.add_argument("--n", type=int, default=100, help="items for the human sheet")
    p.add_argument("--sheet", default=None, help="filled CSV (score)")
    p.add_argument("--other", default=None, help="second judge folder (compare)")
    a = p.parse_args()
    if a.command == "export":
        export(a.src, a.tgt, a.judge, a.n)
    elif a.command == "score":
        score_cmd(a.src, a.tgt, a.judge, a.sheet or str(paths(a.src, a.tgt, a.judge)[1] / "human_sheet.csv"))
    else:
        compare_cmd(a.src, a.tgt, a.judge, a.other)
