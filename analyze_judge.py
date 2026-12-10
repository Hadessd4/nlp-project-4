"""Person 3: unmap the judgments, measure position bias, flag items for bilingual review."""
import argparse
import json
from collections import Counter

from config import SRC, TGT, direction_dir
from judge import other
from utils import load_jsonl, save_jsonl


def to_system(choice, a_sys):
    if choice == "A":
        return a_sys
    if choice == "B":
        return other(a_sys)
    return choice  # tie / review


def main(src, tgt, judge_name):
    d = direction_dir(src, tgt)
    j = d / "judges" / judge_name
    mapping = json.loads((j / "mapping.json").read_text(encoding="utf-8"))
    r = {n: {x["id"]: x for x in load_jsonl(j / f"round{n}.jsonl")} for n in (1, 2, 3)}
    direct = {x["id"]: x for x in load_jsonl(d / "direct.jsonl")}
    pivot = {x["id"]: x for x in load_jsonl(d / "pivot.jsonl")}

    final_rows, flagged = [], []
    a_pick = {1: 0, 2: 0}
    consistent = 0
    for i, a1 in mapping.items():
        s1 = to_system(r[1][i]["choice"], a1)
        s2 = to_system(r[2][i]["choice"], other(a1))
        s3 = to_system(r[3][i]["choice"], a1)
        a_pick[1] += r[1][i]["choice"] == "A"
        a_pick[2] += r[2][i]["choice"] == "A"
        consistent += s1 == s2

        if "review" in (s1, s2) or s1 != s2:
            final = "review"  # judge unsure, or its answer depends on position
        else:
            final = s1
        r3_conflict = final != "review" and s3 != "review" and s3 != final
        parse_err = any(r[n][i]["parse_error"] for n in (1, 2, 3))
        needs_human = final == "review" or r3_conflict or parse_err

        row = {"id": i, "round1": s1, "round2": s2, "round3": s3, "final": final,
               "position_inconsistent": s1 != s2, "r3_conflict": r3_conflict,
               "parse_error": parse_err, "needs_human": needs_human}
        final_rows.append(row)
        if needs_human:
            flagged.append({**row, "src": direct[i]["src"], "ref": direct[i]["ref"],
                            "direct": direct[i]["hyp"], "pivot": pivot[i]["hyp"],
                            "english": pivot[i]["english"],
                            "reasons": [r[n][i]["reason"] for n in (1, 2, 3)]})

    n = len(final_rows)
    summary = {
        "judge": judge_name, "direction": f"{src}->{tgt}", "n": n,
        "final_counts": dict(Counter(x["final"] for x in final_rows)),
        "round1_counts": dict(Counter(x["round1"] for x in final_rows)),
        "round3_counts": dict(Counter(x["round3"] for x in final_rows)),
        "round1_round2_agreement": round(consistent / n, 3),   # 1.0 = no position bias
        "A_pick_rate_round1": round(a_pick[1] / n, 3),
        "A_pick_rate_round2": round(a_pick[2] / n, 3),          # both ~0.5 is healthy
        "r3_conflicts": sum(x["r3_conflict"] for x in final_rows),
        "needs_human": len(flagged),
    }
    save_jsonl(final_rows, j / "final.jsonl")
    save_jsonl(flagged, j / "flagged_for_review.jsonl")
    (j / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src", default=SRC)
    p.add_argument("--tgt", default=TGT)
    p.add_argument("--judge", required=True, help="judge folder name under outputs/<dir>/judges/")
    a = p.parse_args()
    main(a.src, a.tgt, a.judge)
