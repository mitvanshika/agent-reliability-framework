"""Do the LLM judges agree with a human? Compares your labels (label_traces.py) with the judges.

For every judged answer you labelled (an answer given in several runs counts once per run, because
each run was judged on its own), it compares your pass/fail with the judge's (final_score >= the
target's pass mark). "Positive" means FAIL, because the job of a judge is to catch bad answers:

    TPR (true positive rate)  of the answers YOU failed, how many the judge failed too
                              (low = the judge lets bad answers through)
    TNR (true negative rate)  of the answers YOU passed, how many the judge passed too
                              (low = the judge punishes good answers)
    Cohen's kappa             agreement beyond chance: 1 = perfect, 0 = no better than luck.
                              Needed because if almost everything passes, a judge that ALWAYS says
                              pass agrees most of the time and is still useless (its kappa is 0).

The same numbers per judge (each judge's own score >= the pass mark) show WHICH judge disagrees.

Held-out check: questions are split into two fixed halves, dev and test (by question, so the same
question never sits in both). Fix a judge using the dev disagreements only, then report the test
numbers: otherwise you're just tuning the judge to the answers you looked at. So the test half's
disagreements are hidden unless you ask (--show-test).

    python judge_agreement.py                    # financial_dd, its promoted baseline run
    python judge_agreement.py --run <run> --run <another run> --show-test

Writes labels/<target>_agreement.json. No LLM calls.
"""
import argparse
import hashlib
import json
import os

import label_traces

MIN_FAILS = 10       # below this many human fails, TPR rests on too few examples: say so


def splits(scenario_ids):
    """{question: 'dev' | 'test'}: two halves of equal size (±1), by question, the same every run.
    The questions are put in a fixed pseudo-random order (by a hash of their id) and dealt out
    alternately, so the halves don't follow the numbering (q01-q15 vs q16-q29)."""
    order = sorted(set(scenario_ids), key=lambda s: hashlib.md5(str(s).encode("utf-8")).hexdigest())
    return {s: ("dev" if i % 2 == 0 else "test") for i, s in enumerate(order)}


def pairs(items, labels, threshold):
    """One row per (labelled answer, run): your label, the judge's, and each judge's own verdict.
    The split is made over ALL questions (labelled or not), so it doesn't move as you label."""
    split = splits(i["scenario_id"] for i in items)
    out = []
    for item in items:
        lab = labels.get(item["key"])
        if not lab:
            continue
        for t in item["traces"]:
            out.append({
                "key": item["key"], "scenario_id": item["scenario_id"], "split": split[item["scenario_id"]],
                "run": t["run"], "human": lab["label"], "critique": lab.get("critique"),
                "judge": "pass" if t["final_score"] >= threshold else "fail", "final_score": t["final_score"],
                "judges": {n: {"verdict": "pass" if j["score"] >= threshold else "fail", **j}
                           for n, j in (t.get("judges") or {}).items()},
                "question": item["question"], "answer": item["answer"]})
    return out


def confusion(rows, judge=None):
    """{tp, fn, fp, tn} with FAIL as positive. judge=None: the overall verdict; a name: that judge only."""
    c = {"tp": 0, "fn": 0, "fp": 0, "tn": 0}
    for r in rows:
        if judge is None:
            j = r["judge"]
        elif judge in r["judges"]:
            j = r["judges"][judge]["verdict"]
        else:
            continue   # that judge didn't score this answer (N/A)
        h = r["human"]
        c[("tp" if j == "fail" else "fn") if h == "fail" else ("fp" if j == "fail" else "tn")] += 1
    return c


def tpr(c):
    return c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else None


def tnr(c):
    return c["tn"] / (c["tn"] + c["fp"]) if c["tn"] + c["fp"] else None


def kappa(c):
    """Cohen's kappa = (observed agreement - agreement expected by chance) / (1 - chance).
    None when chance agreement is 1 (you and the judge both gave a single label to everything)."""
    n = sum(c.values())
    if not n:
        return None
    po = (c["tp"] + c["tn"]) / n
    human_fail, judge_fail = (c["tp"] + c["fn"]) / n, (c["tp"] + c["fp"]) / n
    pe = human_fail * judge_fail + (1 - human_fail) * (1 - judge_fail)
    if pe >= 1:
        return None
    return (po - pe) / (1 - pe)


def summary(rows, judge=None):
    c = confusion(rows, judge)
    n = sum(c.values())
    return {"n": n, **c, "agreement": (c["tp"] + c["tn"]) / n if n else None,
            "tpr": tpr(c), "tnr": tnr(c), "kappa": kappa(c), "human_fails": c["tp"] + c["fn"]}


def disagreements(rows):
    """Where you and the overall verdict differ, with your critique beside each judge's reason."""
    out = []
    for r in rows:
        if r["human"] != r["judge"]:
            out.append({k: r[k] for k in ("scenario_id", "split", "run", "human", "judge", "final_score",
                                          "critique", "question", "answer")}
                       | {"judge_reasons": {n: f"{j['score']}: {j.get('reason')}" for n, j in r["judges"].items()}})
    return sorted(out, key=lambda d: (d["split"], d["scenario_id"], d["run"]))


def report(target, runs_dir=label_traces.RUNS_DIR, labels_dir=label_traces.LABELS_DIR, keys=None, threshold=None,
           runs=None):
    if threshold is None:
        import target_config
        threshold = target_config.threshold(target)
    items = label_traces.load_items(target, runs_dir, keys, runs)
    labels = label_traces.read_labels(label_traces.labels_path(target, labels_dir))
    rows = pairs(items, labels, threshold)
    judges = sorted({n for r in rows for n in r["judges"]})
    by_split = {s: [r for r in rows if s == "all" or r["split"] == s] for s in ("all", "dev", "test")}
    return {"target": target, "runs": runs or "all", "pass_threshold": threshold, "labelled": len({r["key"] for r in rows}),
            "to_label": len(items), "rows": len(rows),
            "overall": {s: summary(rs) for s, rs in by_split.items()},
            "per_judge": {n: summary(by_split["all"], n) for n in judges},
            "disagreements": disagreements(rows)}


def _f(x, pct=False):
    if x is None:
        return "  n/a"
    return f"{x:5.0%}" if pct else f"{x:5.2f}"


def print_report(rep, show_test=False):
    print(f"\nRuns: {', '.join(rep['runs']) if isinstance(rep['runs'], list) else rep['runs']}")
    print(f"{rep['target']}: {rep['labelled']} of {rep['to_label']} distinct answers labelled "
          f"({rep['rows']} judged answers across runs); pass mark {rep['pass_threshold']:g}")
    if not rep["rows"]:
        print("No labels yet: run  python label_traces.py  first.")
        return
    print("\nYou vs the judges (FAIL = positive)")
    print(f"  {'':8} {'n':>4} {'agree':>6} {'TPR':>6} {'TNR':>6} {'kappa':>6}   you fail & judge fail / you fail & judge pass / "
          "you pass & judge fail / both pass")
    for s, m in rep["overall"].items():
        print(f"  {s:8} {m['n']:4d} {_f(m['agreement'], True):>6} {_f(m['tpr'], True):>6} {_f(m['tnr'], True):>6} "
              f"{_f(m['kappa']):>6}   {m['tp']} / {m['fn']} / {m['fp']} / {m['tn']}")
    print("\nPer judge (all labelled answers)")
    for n, m in rep["per_judge"].items():
        print(f"  {n:20} n={m['n']:3d}  TPR {_f(m['tpr'], True)}  TNR {_f(m['tnr'], True)}  kappa {_f(m['kappa'])}")
    fails = rep["overall"]["all"]["human_fails"]
    if fails < MIN_FAILS:
        print(f"\n  ! You failed only {fails} answer(s): TPR rests on very few examples. Say so when you report it,"
              "\n    and add harder cases before trusting it.")
    shown = [d for d in rep["disagreements"] if show_test or d["split"] == "dev"]
    hidden = len(rep["disagreements"]) - len(shown)
    print(f"\nDisagreements ({len(shown)} shown" + (f", {hidden} in the test half hidden: fix judges using dev only; "
                                                   "--show-test to see them" if hidden else "") + ")")
    for d in shown:
        print(f"\n  {d['scenario_id']} [{d['split']}] {d['run']}: you {d['human'].upper()}, judge {d['judge'].upper()} "
              f"(final {d['final_score']:.2f})")
        print(f"    you:   {d['critique']}")
        for n, why in d["judge_reasons"].items():
            print(f"    {n}: {str(why)[:220]}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--target", default="financial_dd")
    ap.add_argument("--run", action="append", help="a run folder name (repeat for more); default: the promoted baseline run")
    ap.add_argument("--all-runs", action="store_true", help="every judged run of the target")
    ap.add_argument("--show-test", action="store_true", help="also show the test half's disagreements")
    a = ap.parse_args(argv)
    rep = report(a.target, runs=label_traces.pick_runs(a.target, a.run, a.all_runs))
    print_report(rep, a.show_test)
    os.makedirs(label_traces.LABELS_DIR, exist_ok=True)
    out = os.path.join(label_traces.LABELS_DIR, f"{a.target}_agreement.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print(f"\nSaved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
