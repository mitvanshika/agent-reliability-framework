"""Offline tests for label_traces.py (blind hand-labelling) and judge_agreement.py (TPR, TNR, kappa)."""
import json
import os
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.dirname(os.path.abspath(__file__))]

import judge_agreement as ja  # noqa: E402
import label_traces as lt  # noqa: E402

failures = []


def ok(label, cond, detail=""):
    print(f"  {'OK  ' if cond else 'FAIL'}  {label}" + (f"  -> {detail}" if detail else ""))
    if not cond:
        failures.append(label)


def write_run(runs_dir, name, target, answers):
    """answers: {scenario_id: (answer, final_score, correctness_score)}; one judged trace each."""
    d = os.path.join(runs_dir, name)
    os.makedirs(os.path.join(d, "judged"))
    with open(os.path.join(d, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"resolved_config": {"target": target}}, f)
    for sid, (answer, final, corr) in answers.items():
        t = {"scenario_id": sid, "question": f"question {sid}?", "category": "lookup", "answer": answer,
             "tool_outputs": [f"passage for {sid}"], "error": None, "judge_error": None, "final_score": final,
             "correctness_gt_result": {"score": corr, "reason": f"SECRET-REASON {sid}", "confidence": 0.9},
             "completeness_result": {"score": 10, "reason": "complete", "confidence": 0.9},
             "tool_match_result": {"na": True, "reason": "no tools"}}
        with open(os.path.join(d, "judged", f"{sid}.json"), "w", encoding="utf-8") as f:
            json.dump(t, f)


KEYS = {"q1": "key one", "q2": "key two", "q3": "key three", "q4": "key four"}

print("\nkappa, TPR, TNR (FAIL = positive):")
perfect = {"tp": 3, "fn": 0, "fp": 0, "tn": 7}
ok("perfect agreement -> kappa 1, TPR 1, TNR 1", ja.kappa(perfect) == 1 and ja.tpr(perfect) == 1 and ja.tnr(perfect) == 1)
# worked by hand: n=10, observed (2+6)/10 = .8; human fails .3, judge fails .3
# chance = .3*.3 + .7*.7 = .58; kappa = (.8-.58)/(1-.58) = .22/.42 = 0.5238
hand = {"tp": 2, "fn": 1, "fp": 1, "tn": 6}
ok("hand-worked example -> kappa 0.524", abs(ja.kappa(hand) - 0.22 / 0.42) < 1e-9, ja.kappa(hand))
ok("...TPR = 2 of your 3 fails caught, TNR = 6 of your 7 passes kept",
   abs(ja.tpr(hand) - 2 / 3) < 1e-9 and abs(ja.tnr(hand) - 6 / 7) < 1e-9)
always_pass = {"tp": 0, "fn": 1, "fp": 0, "tn": 9}
ok("a judge that ALWAYS says pass: 90% agreement but kappa 0 and TPR 0 (why kappa exists)",
   ja.kappa(always_pass) == 0 and ja.tpr(always_pass) == 0
   and (always_pass["tp"] + always_pass["tn"]) / 10 == 0.9)
ok("everyone passed everything -> kappa undefined (None), not a crash", ja.kappa({"tp": 0, "fn": 0, "fp": 0, "tn": 5}) is None)
ok("no fails from you -> TPR undefined (None)", ja.tpr({"tp": 0, "fn": 0, "fp": 1, "tn": 4}) is None)
ok("confusion counts FAIL as positive", ja.confusion([
    {"human": "fail", "judge": "fail", "judges": {}}, {"human": "fail", "judge": "pass", "judges": {}},
    {"human": "pass", "judge": "fail", "judges": {}}, {"human": "pass", "judge": "pass", "judges": {}}])
   == {"tp": 1, "fn": 1, "fp": 1, "tn": 1})

print("\nthe held-out split:")
sids = [f"fdd_q{i:02d}" for i in range(1, 30)]
sp = ja.splits(sids)
ok("every question is in exactly one half", set(sp) == set(sids) and set(sp.values()) == {"dev", "test"})
ok("the split is the same every time (and doesn't depend on the order given)", ja.splits(reversed(sids)) == sp)
ok("the halves are equal size (15 / 14)", sorted([list(sp.values()).count("dev"), list(sp.values()).count("test")]) == [14, 15], sp)
ok("the halves don't follow the numbering", [sp[s] for s in sids[:6]] not in (["dev"] * 6, ["test"] * 6))

with tempfile.TemporaryDirectory() as tmp:
    runs, labdir = os.path.join(tmp, "runs"), os.path.join(tmp, "labels")
    # the same answer to q1 in two runs (judged 9 and 6: judge noise), a different q2 answer per run
    write_run(runs, "fdd_a_1", "financial_dd", {"q1": ("Answer one.", 9.0, 9), "q2": ("Two, first try.", 8.0, 8),
                                                "q3": ("Three.", 3.0, 3)})
    write_run(runs, "fdd_b_1", "financial_dd", {"q1": ("Answer   one.", 6.0, 6), "q2": ("Two, second try.", 9.0, 9),
                                                "q4": ("Four.", 9.5, 10)})
    write_run(runs, "other_1", "configurable", {"q1": ("Not FDD.", 2.0, 2)})
    crashed = os.path.join(runs, "fdd_a_1", "judged", "q9.json")
    with open(crashed, "w", encoding="utf-8") as f:
        json.dump({"scenario_id": "q9", "answer": None, "error": "boom", "final_score": 0}, f)

    print("\nloading answers to label:")
    items = lt.load_items("financial_dd", runs, KEYS)
    by_sid = {}
    for i in items:
        by_sid.setdefault(i["scenario_id"], []).append(i)
    ok("only the target's runs", all(i["answer"] != "Not FDD." for i in items))
    ok("crashed answers are skipped (nothing to label)", "q9" not in by_sid)
    ok("the same answer in two runs is ONE item (whitespace ignored)...", len(by_sid["q1"]) == 1, by_sid["q1"])
    ok("...that keeps both runs' judge verdicts", sorted(t["final_score"] for t in by_sid["q1"][0]["traces"]) == [6.0, 9.0])
    ok("different answers to the same question are separate items", len(by_sid["q2"]) == 2)
    ok("the answer key comes along", by_sid["q3"][0]["answer_key"] == "key three")
    ok("N/A judges are left out", "tool_match" not in by_sid["q1"][0]["traces"][0]["judges"])
    one = lt.load_items("financial_dd", runs, KEYS, runs=["fdd_a_1"])
    ok("only the runs asked for: one answer per question", sorted(i["scenario_id"] for i in one) == ["q1", "q2", "q3"]
       and all(len(i["traces"]) == 1 for i in one))
    bdir = os.path.join(tmp, "baselines")
    os.makedirs(bdir)
    with open(os.path.join(bdir, "financial_dd.json"), "w", encoding="utf-8") as f:
        json.dump({"run_dir": "runs/fdd_a_1"}, f)
    ok("by default, the promoted baseline run", lt.pick_runs("financial_dd", baselines_dir=bdir) == ["fdd_a_1"])
    ok("--run names win; --all-runs takes every run",
       lt.pick_runs("financial_dd", ["x", "y"], baselines_dir=bdir) == ["x", "y"]
       and lt.pick_runs("financial_dd", all_runs=True, baselines_dir=bdir) is None)
    try:
        lt.pick_runs("financial_dd", baselines_dir=os.path.join(tmp, "none"))
        ok("no baseline and no --run -> a clear message", False)
    except SystemExit as e:
        ok("no baseline and no --run -> a clear message", "--run" in str(e))

    print("\nblind:")
    view = lt.blind_view(by_sid["q3"][0])
    flat = json.dumps(view)
    ok("the page data has no scores, reasons or run names",
       "traces" not in view and "SECRET-REASON" not in flat and "final_score" not in flat and "fdd_a_1" not in flat, view.keys())
    app = lt.make_app("financial_dd", runs, labdir, KEYS)
    client = app.test_client()
    html = client.get("/").get_data(as_text=True)
    ok("the page itself shows no judge reason or score", "SECRET-REASON" not in html and "9.0" not in html and "judge" not in html.lower()
       .replace("judge the answer", "").replace("judges' scores are hidden", ""), html[:200])
    ok("...but shows the question, the answer key and the answer",
       "question q" in html and "key " in html and "Answer key" in html and "answer</h2>" in html)

    print("\nsaving labels:")
    path = lt.labels_path("financial_dd", labdir)
    first = lt.next_item(items, {})
    r = client.post("/label", data={"key": first["key"], "label": "fail", "critique": ""})
    ok("a label without a critique is refused, with a message", r.status_code == 200 and "write one line" in r.get_data(as_text=True))
    ok("...and nothing was saved", lt.read_labels(path) == {})
    r = client.post("/label", data={"key": first["key"], "label": "fail", "critique": "misses the FY2025 number"})
    ok("a label with a critique is saved", r.status_code == 302 and lt.read_labels(path)[first["key"]]["label"] == "fail")
    try:
        lt.save_label(path, first, "maybe", "unsure")
        ok("only pass/fail allowed", False)
    except ValueError:
        ok("only pass/fail allowed", True)
    ok("labels survive a restart (read back from the file)", first["key"] in lt.read_labels(path))
    ok("the next item is a different one", lt.next_item(items, lt.read_labels(path))["key"] != first["key"])
    lt.save_label(path, first, "pass", "on second look it's fine")
    ok("changing your mind: the later label wins", lt.read_labels(path)[first["key"]]["label"] == "pass")
    print("\nstarting the page (main):")
    import contextlib
    import io
    from unittest import mock
    started = {}
    cwd = os.getcwd()
    os.chdir(tmp)
    try:
        with mock.patch.object(lt, "answer_keys", lambda target: KEYS), \
             mock.patch("flask.Flask.run", lambda self, **kw: started.update(app=self, **kw)), \
             contextlib.redirect_stdout(io.StringIO()):
            rc = lt.main(["--run", "fdd_a_1", "--port", "5099"])
    finally:
        os.chdir(cwd)
    ok("main() starts the page with the runs asked for (no crash)",
       rc == 0 and started.get("port") == 5099
       and sorted(i["scenario_id"] for i in started["app"].config["ITEMS"]) == ["q1", "q2", "q3"], started.keys())
    ok("the order is shuffled but the same every time", [i["key"] for i in lt.ordered(items)] == [i["key"] for i in lt.ordered(items)])

    print("\nthe agreement report:")
    rep0 = ja.report("financial_dd", runs, os.path.join(tmp, "nolabels"), KEYS, threshold=7)
    ok("no labels yet -> zero rows, no crash", rep0["rows"] == 0 and rep0["labelled"] == 0)
    # label everything: you fail q1 (the judge passed it once at 9, failed it once at 6) and q3; pass the rest
    for i in items:
        lab = "fail" if i["scenario_id"] in ("q1", "q3") else "pass"
        lt.save_label(path, i, lab, f"my reason for {i['scenario_id']}")
    rep = ja.report("financial_dd", runs, labdir, KEYS, threshold=7)
    allm = rep["overall"]["all"]
    ok("one row per run that gave the answer (q1 counts twice)", rep["rows"] == 6 and rep["labelled"] == 5, rep["rows"])
    ok("the counts: q1 run b + q3 caught, q1 run a missed, no false alarms",
       (allm["tp"], allm["fn"], allm["fp"], allm["tn"]) == (2, 1, 0, 3), allm)
    ok("per judge: correctness_gt gets the same verdicts here", rep["per_judge"]["correctness_gt"]["tp"] == 2)
    ok("per judge: completeness (always 10) catches nothing -> TPR 0", rep["per_judge"]["completeness"]["tpr"] == 0)
    dis = rep["disagreements"]
    ok("the disagreement is listed with your critique and the judge's reason",
       len(dis) == 1 and dis[0]["scenario_id"] == "q1" and dis[0]["critique"] == "my reason for q1"
       and "SECRET-REASON q1" in dis[0]["judge_reasons"]["correctness_gt"], dis)
    ok("dev + test add up to all", rep["overall"]["dev"]["n"] + rep["overall"]["test"]["n"] == allm["n"])

    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ja.print_report(rep, show_test=False)
    out = buf.getvalue()
    ok("few human fails -> a warning that TPR rests on very few examples", "very few examples" in out)
    hidden_split = ja.splits(i["scenario_id"] for i in items)["q1"]
    ok("test-half disagreements are hidden unless asked (don't tune on the test half)",
       ("my reason for q1" in out) == (hidden_split == "dev"), hidden_split)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ja.print_report(rep, show_test=True)
    ok("--show-test shows them", "my reason for q1" in buf.getvalue())

print("\nFAILED: " + ", ".join(failures) if failures else "\nPASS")
sys.exit(1 if failures else 0)
