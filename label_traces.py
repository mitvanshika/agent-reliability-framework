"""Label a target's judged answers pass/fail by hand, BLIND, with a one-line critique.

Why: every score in this project comes from LLM judges. Before trusting them, check that they agree
with a human (you). This page shows one answer at a time: the question, the answer key, the
system's answer and the passages it used. It never shows the judge's score or reasons, so your
label isn't influenced by them. You say Pass or Fail and write one line on WHY (the critique: Hamel
Husain's "critique shadowing"; the critiques later become examples for the judge prompt).

Then `python judge_agreement.py` compares your labels with the judges (TPR, TNR, Cohen's kappa).

    python label_traces.py                      # http://127.0.0.1:5001
    python label_traces.py --run fdd_baseline_20261124_135240 --run <another run>
    python label_traces.py --progress           # how many are labelled, no page

Which answers: by default the target's promoted baseline run (baselines/<target>.json), so each
question appears once. Add more runs with --run (e.g. a run of new questions); --all-runs takes
every judged run of the target. Answers with the same question and the exact same text are shown
once; the label counts for every run that gave it. Labels are saved after every click to
labels/<target>.jsonl (one line per label; a later line for the same answer replaces an earlier
one, so you can change your mind). No LLM calls, no API keys.
"""
import argparse
import glob
import hashlib
import json
import os
import random
from datetime import datetime

RUNS_DIR = "runs"
LABELS_DIR = "labels"
LABELS = ("pass", "fail")
ORDER_SEED = 0          # fixed, so the order is the same every time you open the page


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def run_target(run_dir):
    meta = _read_json(os.path.join(run_dir, "run_meta.json")) or {}
    return (meta.get("resolved_config") or {}).get("target") or meta.get("target")


def answer_keys(target):
    """{scenario_id: expected_answer} from the target's scenario files."""
    import target_config
    import tour
    return {sid: s.get("expected_answer") for sid, s in
            tour._scenarios(".", target_config.get(target)["scenarios"]).items()}


def item_key(scenario_id, answer):
    """Same question + same answer text = the same item (whitespace differences ignored)."""
    text = " ".join(str(answer or "").split())
    return hashlib.sha1(f"{scenario_id}\n{text}".encode("utf-8")).hexdigest()[:12]


def _judges(trace):
    """{judge: {score, reason}} for the judges that scored this answer (N/A ones left out)."""
    out = {}
    for k, v in trace.items():
        if k.endswith("_result") and isinstance(v, dict) and not v.get("na") and v.get("score") is not None:
            out[k[:-len("_result")]] = {"score": v.get("score"), "reason": v.get("reason")}
    return out


def baseline_run(target, baselines_dir="baselines"):
    """The run folder name of the target's promoted baseline, or None."""
    b = _read_json(os.path.join(baselines_dir, f"{target}.json")) or {}
    return os.path.basename(str(b.get("run_dir") or "").rstrip("/\\")) or None


def pick_runs(target, runs=None, all_runs=False, baselines_dir="baselines"):
    """Which runs to label: the ones named, or all of them, or (default) the promoted baseline run."""
    if all_runs:
        return None
    if runs:
        return list(runs)
    base = baseline_run(target, baselines_dir)
    if not base:
        raise SystemExit(f"No promoted baseline for {target}: name runs with --run, or use --all-runs.")
    return [base]


def load_items(target, runs_dir=RUNS_DIR, keys=None, runs=None):
    """One item per distinct (question, answer) in the target's judged runs (only `runs` if given:
    run folder names). Each item keeps every run that gave it (`traces`, with the judges' verdicts)
    for judge_agreement.py. Crashed or unjudged answers are skipped: there is nothing to compare."""
    keys = answer_keys(target) if keys is None else keys
    items = {}
    for run_dir in sorted(glob.glob(os.path.join(runs_dir, "*"))):
        if run_target(run_dir) != target or (runs is not None and os.path.basename(run_dir) not in runs):
            continue
        for f in sorted(glob.glob(os.path.join(run_dir, "judged", "*.json"))):
            t = _read_json(f) or {}
            if t.get("error") or t.get("judge_error") or t.get("final_score") is None:
                continue
            sid = t.get("scenario_id")
            k = item_key(sid, t.get("answer"))
            item = items.setdefault(k, {
                "key": k, "scenario_id": sid, "category": t.get("category"), "question": t.get("question"),
                "answer_key": keys.get(sid), "answer": t.get("answer"),
                "passages": [str(p) for p in t.get("tool_outputs") or []], "traces": []})
            item["traces"].append({"run": os.path.basename(run_dir), "final_score": t.get("final_score"),
                                   "judges": _judges(t)})
    return list(items.values())


def blind_view(item):
    """What the page may show: nothing about the judges' scores or reasons, nor which runs gave it."""
    return {k: item[k] for k in ("key", "scenario_id", "category", "question", "answer_key", "answer", "passages")}


def labels_path(target, labels_dir=LABELS_DIR):
    return os.path.join(labels_dir, f"{target}.jsonl")


def read_labels(path):
    """{key: label record}; a later line for the same key replaces an earlier one."""
    out = {}
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    if rec.get("key") and rec.get("label") in LABELS:
                        out[rec["key"]] = rec
    except OSError:
        pass
    return out


def save_label(path, item, label, critique, now=None):
    label = (label or "").strip().lower()
    critique = " ".join((critique or "").split())
    if label not in LABELS:
        raise ValueError(f"label must be one of {LABELS}, not {label!r}")
    if len(critique) < 3:
        raise ValueError("write one line on why (the critique): it's what makes the label useful")
    rec = {"key": item["key"], "scenario_id": item["scenario_id"], "label": label, "critique": critique,
           "time": (now or datetime.now()).isoformat(timespec="seconds")}
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def ordered(items, seed=ORDER_SEED):
    """Shuffled, but the same every time (so q01 from three runs isn't shown three times in a row)."""
    out = sorted(items, key=lambda i: i["key"])
    random.Random(seed).shuffle(out)
    return out


def next_item(items, labels):
    return next((i for i in ordered(items) if i["key"] not in labels), None)


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Label answers</title>
<style>
 body{font-family:system-ui,sans-serif;max-width:900px;margin:24px auto;padding:0 16px;color:#222;line-height:1.45}
 .bar{display:flex;justify-content:space-between;color:#666;font-size:14px}
 h2{font-size:15px;margin:18px 0 6px;color:#555;text-transform:uppercase;letter-spacing:.04em}
 .box{background:#f6f6f6;border-radius:8px;padding:12px 14px;white-space:pre-wrap}
 .key{background:#eef6ee}
 details{margin-top:6px} details div{background:#fafafa;border-left:3px solid #ddd;padding:6px 10px;margin:6px 0;white-space:pre-wrap;font-size:14px}
 textarea{width:100%;height:70px;font:inherit;padding:8px;box-sizing:border-box}
 .btns{display:flex;gap:12px;margin-top:10px}
 button{font-size:16px;padding:10px 28px;border-radius:8px;border:0;cursor:pointer;color:#fff}
 .p{background:#2e7d32}.f{background:#c62828}
 .err{color:#c62828;font-weight:600} .done{font-size:20px;margin-top:60px;text-align:center}
 .hint{color:#888;font-size:13px}
</style></head><body>
{% if not item %}
 <div class="done">All {{ total }} answers are labelled. 🎉<br><br>
 Next: <code>python judge_agreement.py</code></div>
{% else %}
 <div class="bar"><span>{{ done }} / {{ total }} labelled</span>
  <span>{{ item.scenario_id }}{% if item.category %} · {{ item.category }}{% endif %}</span></div>
 {% if error %}<p class="err">{{ error }}</p>{% endif %}
 <h2>Question</h2><div class="box">{{ item.question }}</div>
 <h2>Answer key (what a correct answer should contain)</h2><div class="box key">{{ item.answer_key or "(no answer key)" }}</div>
 <h2>The system's answer</h2><div class="box">{{ item.answer }}</div>
 <details><summary>Passages the system used ({{ item.passages|length }})</summary>
  {% for p in item.passages %}<div>{{ p }}</div>{% endfor %}</details>
 <form method="post" action="/label">
  <input type="hidden" name="key" value="{{ item.key }}">
  <h2>Why? (one line: what's right or wrong about it)</h2>
  <textarea name="critique" autofocus>{{ critique }}</textarea>
  <div class="btns">
   <button class="p" name="label" value="pass">Pass</button>
   <button class="f" name="label" value="fail">Fail</button>
  </div>
  <p class="hint">Would you accept this answer if it came from a colleague? Judge the answer against the
  question and the answer key, not its style. The judges' scores are hidden on purpose.</p>
 </form>
 {% if last %}<p class="hint">Last saved: {{ last.scenario_id }} → {{ last.label }}.
  <a href="/?key={{ last.key }}">Change it</a></p>{% endif %}
{% endif %}
</body></html>"""


def make_app(target, runs_dir=RUNS_DIR, labels_dir=LABELS_DIR, keys=None, runs=None):
    from flask import Flask, redirect, render_template_string, request

    app = Flask(__name__)
    items = load_items(target, runs_dir, keys, runs)
    by_key = {i["key"]: i for i in items}
    path = labels_path(target, labels_dir)
    state = {"last": None}

    def page(item=None, error=None, critique=""):
        labels = read_labels(path)
        if item is None and not error:
            item = by_key.get(request.args.get("key", "")) or next_item(items, labels)
            if item and item["key"] in labels:
                critique = labels[item["key"]]["critique"]
        return render_template_string(PAGE, item=blind_view(item) if item else None, total=len(items),
                                      done=len(set(labels) & set(by_key)), error=error, critique=critique,
                                      last=state["last"])

    @app.get("/")
    def index():
        return page()

    @app.post("/label")
    def label():
        item = by_key.get(request.form.get("key", ""))
        if not item:
            return redirect("/")
        try:
            state["last"] = save_label(path, item, request.form.get("label"), request.form.get("critique"))
        except ValueError as e:
            return page(item, error=str(e), critique=request.form.get("critique", ""))
        return redirect("/")

    app.config["ITEMS"] = items
    return app


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--target", default="financial_dd")
    ap.add_argument("--port", type=int, default=5001)
    ap.add_argument("--run", action="append", help="a run folder name to label (repeat for more); "
                    "default: the promoted baseline run")
    ap.add_argument("--all-runs", action="store_true", help="every judged run of the target")
    ap.add_argument("--progress", action="store_true", help="print how many answers are labelled and exit")
    a = ap.parse_args(argv)
    runs = pick_runs(a.target, a.run, a.all_runs)
    print("Runs: " + (", ".join(runs) if runs else "all judged runs"))
    items = load_items(a.target, runs=runs)
    labels = read_labels(labels_path(a.target))
    done = len(set(labels) & {i["key"] for i in items})
    n_judged = sum(len(i["traces"]) for i in items)
    print(f"{a.target}: {len(items)} distinct answers to label ({n_judged} judged answers across runs); {done} labelled")
    if not items:
        print("Nothing to label: run and judge the target first (run_experiment.py, judge_run.py).")
        return 1
    if a.progress:
        return 0
    print(f"Open http://127.0.0.1:{a.port}   (Ctrl+C to stop; every label is saved as you go)")
    make_app(a.target, runs=runs).run(port=a.port, debug=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
