"""
Test a suggested option before recommending it: run it, judge it, compare it with the baseline.

    plan(...)            which questions: the ones the option should fix + a few healthy ones
    run_trial(...)       one option, step by step; resumable (state saved in the option's "trial")
    evaluate(...)        fixed / still worse / broke, and how much of the change's gain is kept
    recommend(...)       the option the tests support (or none), with the reason

How an option is tested (the original system is never changed):
  setting option  -> experiments/trial_<...>.yaml: `extends` the experiment being tested, with the
                     option's settings on top. A normal experiment, so it's reproducible.
  code / prompt   -> a temporary COPY of the system's folder (without .venv, .git, caches), the patch
                     applied to the copy, and the system started from the copy (ARF_SOURCE_OVERRIDE;
                     the target's adapter must support it). The copy is deleted afterwards.
Then the same steps as any run: run_experiment.py (the system's own model and key), judge_run.py
(the target's judges, the framework's key), compare.py against the baseline. The model and the
judges are never switched for a test: a test must differ from the baseline in the option only.

Questions: the ones the option should fix, plus HEALTHY questions (unchanged in the tested run, not
jumpy in the A/A test), so a fix that breaks something else is caught. Scores are read against each
question's noise band: fixed = back within the band of the baseline; broke = a healthy question
dropped past its band.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COPY_IGNORE = shutil.ignore_patterns(".venv", "venv", "env", ".git", "__pycache__", "node_modules", "*.pyc",
                                     ".mypy_cache", ".pytest_cache", ".ruff_cache", ".idea", ".vscode")
HEALTHY = 3          # healthy questions per trial
RECOVERED = "fixed"


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _judged(run_dir):
    from trace_utils import load_latest_traces
    folder = os.path.join(run_dir, "judged")
    return load_latest_traces(folder) if os.path.isdir(folder) else {}


def _run_path(runs_dir, ref):
    return os.path.join(runs_dir, os.path.basename(str(ref or "").replace("\\", "/").rstrip("/")))


def categories(target):
    """{question id: category} from the target's scenario files (empty if unknown)."""
    try:
        import target_config
        import tour
        return {sid: (sc or {}).get("category") for sid, sc in
                tour._scenarios(REPO, target_config.get(target)["scenarios"]).items()}
    except Exception:  # noqa: BLE001
        return {}


def healthy_questions(comp, avoid, k=HEALTHY, moved_in_aa=(), cats=None):
    """Questions the tested run left unchanged and that weren't jumpy in the A/A test. First the same
    kind of question as the affected ones (a fix is most likely to break those), then other kinds,
    one per kind, so a few questions cover as much as they can."""
    cats = cats or {}
    want = {cats.get(q) for q in avoid if cats.get(q)}
    rows = {r["scenario_id"]: r for r in comp.get("rows") or []}
    cand = [r["scenario_id"] for r in rows.values() if r.get("direction") == "same" and r["scenario_id"] not in avoid
            and r["scenario_id"] not in moved_in_aa and r.get("run_passed") and not r.get("run_error_type")]
    cand.sort(key=lambda q: (cats.get(q) not in want, abs(rows[q].get("delta") or 0), q))
    picked, seen = [], set()
    for q in cand:                                  # one per kind first
        c = cats.get(q)
        if c not in seen or c is None:
            picked.append(q)
            seen.add(c)
        if len(picked) == k:
            return picked
    return (picked + [q for q in cand if q not in picked])[:k]


def plan(problem, option, comp, moved_in_aa=(), k=HEALTHY, cats=None):
    affected = list(dict.fromkeys((option.get("questions") or []) + list(problem.get("scenario_ids") or [])))
    rows = {r["scenario_id"] for r in comp.get("rows") or []}
    affected = [q for q in affected if q in rows] or list(problem.get("scenario_ids") or [])
    controls = healthy_questions(comp, affected, k, moved_in_aa,
                                 cats if cats is not None else categories(comp.get("target")))
    return {"affected": affected, "controls": controls, "questions": affected + controls}


def testable(option, source_dirs, adapter_supports_override):
    """(True, how) or (False, why not)."""
    ct = option.get("change_type")
    if ct == "setting":
        if isinstance(option.get("settings"), dict) and option["settings"]:
            return True, "settings"
        return False, "no exact settings given"
    if ct in ("code", "prompt"):
        if not option.get("patch"):
            return False, "no patch given"
        if not (option.get("patch_check") or {}).get("fits"):
            return False, "the patch doesn't fit the current code"
        if not source_dirs:
            return False, "the system's code isn't in a separate folder (source_dirs), so it can't be copied"
        if not adapter_supports_override:
            return False, "this system's adapter can't run from a copy yet (ARF_SOURCE_OVERRIDE)"
        return True, "code"
    return False, f"change type {ct!r} can't be tested"


def _slug(text):
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")[:40]


def write_trial_experiment(experiments_dir, tested_experiment, name, option, how):
    """experiments/<name>.yaml extending the tested experiment (with the option's settings, if any)."""
    import yaml
    path = os.path.join(experiments_dir, f"{name}.yaml")
    body = {"name": name, "extends": tested_experiment,
            "description": f"TRIAL of a suggested fix ({option.get('kind')}): {option.get('title')}"
                           + (" [code patch on a temporary copy]" if how == "code" else "")}
    if how == "settings":
        body["settings"] = option["settings"]
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8", newline="\r\n") as f:
            f.write("# Written by suggest_fixes.py --test: a suggested option, tested on top of the experiment it fixes.\n")
            yaml.safe_dump(body, f, sort_keys=False, allow_unicode=True)
    return path


def _call(args, env=None, runner=None):
    runner = runner or subprocess.run
    return runner([sys.executable, *args], cwd=REPO, env=env, capture_output=True, text=True,
                  encoding="utf-8", errors="replace")


def make_copy(source_dir, patch, root_name):
    """A temporary copy of the system with the patch applied. Returns (copy_dir, changed files)."""
    from suggest.tools import apply_patch_to_copy
    tmp = tempfile.mkdtemp(prefix="arf_trial_")
    copy_dir = os.path.join(tmp, os.path.basename(source_dir))
    shutil.copytree(source_dir, copy_dir, ignore=COPY_IGNORE)
    try:
        changed = apply_patch_to_copy(patch, root_name, copy_dir)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return copy_dir, changed


def _clean(d):
    """Settings without None values (None = 'not set'), for comparing configs."""
    if isinstance(d, dict):
        return {k: _clean(v) for k, v in d.items() if v is not None and _clean(v) != {}}
    return d


def _leaves(d, path=()):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from _leaves(v, path + (k,))
    else:
        yield path, d


def same_as_baseline(option, ctx):
    """True if the tested experiment + this option's settings IS the baseline's config: then the baseline
    run already is this test, and running it again would only spend tokens. Compared with the config the
    baseline actually ran with (the system's effective config, saved in its run_meta.json) when known, so
    'final_top_k: 6' counts as the baseline when the system's own default is 6."""
    from experiment_config import deep_merge
    if option.get("change_type") != "setting" or not isinstance(option.get("settings"), dict):
        return False
    tested, base = ctx.get("tested_settings"), ctx.get("baseline_settings")
    if tested is None or base is None:
        return False
    merged = _clean(deep_merge(tested, option["settings"]))
    effective = ctx.get("baseline_effective")
    if effective:
        for path, value in _leaves(merged):
            cur = effective
            for k in path:
                cur = cur.get(k) if isinstance(cur, dict) else None
            if cur != value:
                return False
        return True
    return merged == _clean(base)


def run_trial(option, problem, ctx, runner=None, log=print):
    """Advance one option's trial as far as it can go; the state is kept in option["trial"].
    ctx: run_dir, runs_dir, experiments_dir, comparison, tested_experiment, source_dirs, adapter_override,
    moved_in_aa. Returns the trial dict."""
    t = option.setdefault("trial", {})
    if t.get("status") == "done":
        return t
    ok_, how = testable(option, ctx.get("source_dirs"), ctx.get("adapter_override"))
    if not ok_:
        t.update(status="not_testable", why=how)
        return t
    if same_as_baseline(option, ctx):
        t.update(plan(problem, option, ctx["comparison"], ctx.get("moved_in_aa", ()), ctx.get("healthy", HEALTHY)),
                 how="known", known=True, run_dir=_run_path(ctx["runs_dir"], ctx["comparison"].get("baseline_run_dir")),
                 why="this is the baseline's own config, so the baseline run already is this test (no tokens spent)")
        t.update(evaluate(t, ctx), status="done")
        return t
    if not t.get("questions"):
        t.update(plan(problem, option, ctx["comparison"], ctx.get("moved_in_aa", ()), ctx.get("healthy", HEALTHY)),
                 how=how, status="planned",
                 name=f"trial_{_slug(ctx['tested_experiment'])}_{_slug('_'.join(t.get('affected') or problem['scenario_ids']))}"
                      f"_{_slug(option.get('kind'))}_{datetime.now():%m%d%H%M}")
        t["name"] = t["name"][:90]
    if t["status"] in ("planned", "run_failed"):
        path = write_trial_experiment(ctx["experiments_dir"], ctx["tested_experiment"], t["name"], option, how)
        t["experiment_file"] = os.path.relpath(path, REPO).replace("\\", "/")
        env, copy_dir = dict(os.environ), None
        try:
            if how == "code":
                src = ctx["source_dirs"][0]
                copy_dir, changed = make_copy(src, option["patch"], os.path.basename(src))
                env["ARF_SOURCE_OVERRIDE"] = copy_dir
                t["patched_files"] = changed
            log(f"      running {len(t['questions'])} questions ({', '.join(t['questions'])}) ...")
            out = _call(["run_experiment.py", path, "--scenarios", *t["questions"], "--yes"], env, runner)
        except ValueError as e:
            t.update(status="not_testable", why=str(e))
            return t
        finally:
            if copy_dir:
                shutil.rmtree(os.path.dirname(copy_dir), ignore_errors=True)
        m = re.search(r"Saved (\S+)", out.stdout or "")
        if out.returncode != 0 or not m:
            t.update(status="run_failed", why=((out.stderr or out.stdout or "").strip().splitlines() or ["?"])[-1][:300])
            return t
        t.update(status="ran", run_dir=m.group(1).replace("\\", "/"))
        traces = _traces(t["run_dir"])
        bad = [tr.get("error_type") for tr in traces.values() if tr.get("error_type") in ("rate_limit", "timeout", "auth")]
        if traces and all(tr.get("error") for tr in traces.values()):
            first = next(iter(traces.values()))
            t.update(status="run_failed", why=f"every question failed: {str(first.get('error'))[:200]}")
            return t
        if bad:
            t.update(status="run_failed", why=f"{len(bad)} question(s) failed with {', '.join(sorted(set(bad)))}: "
                                              "run --test again later")
            return t
    if t["status"] == "ran":
        log(f"      judging {t['run_dir']} ...")
        out = _call(["judge_run.py", t["run_dir"], "--yes"], None, runner)
        if out.returncode != 0 or len(_judged(_abs(t["run_dir"]))) < len(t["questions"]):
            t["why"] = "judging stopped (daily limit?): run --test again to continue"
            return t
        t["status"] = "judged"
    if t["status"] == "judged":
        _call(["compare.py", t["run_dir"]], None, runner)      # the standard comparison, for the dashboard
        t.update(evaluate(t, ctx), status="done")
    return t


def _abs(run_dir):
    return run_dir if os.path.isabs(run_dir) else os.path.join(REPO, run_dir)


def _traces(run_dir):
    from trace_utils import load_latest_traces
    folder = os.path.join(_abs(run_dir), "traces")
    return load_latest_traces(folder) if os.path.isdir(folder) else {}


def _tokens(traces, ids):
    vals = [((traces.get(q) or {}).get("usage") or {}).get("total_tokens") for q in ids]
    return sum(vals) if vals and all(v is not None for v in vals) else None


def evaluate(t, ctx):
    """Per question: baseline -> tested run -> trial. fixed / still_worse for the affected questions,
    broke for the healthy ones (beyond the noise band); tokens on the same questions in all three."""
    comp = ctx["comparison"]
    rows = {r["scenario_id"]: r for r in comp.get("rows") or []}
    trial = _judged(_abs(t["run_dir"]))
    base_dir = _run_path(ctx["runs_dir"], comp.get("baseline_run_dir"))
    base, tested = _judged(base_dir), _judged(ctx["run_dir"])
    per, fixed, still, broke = {}, [], [], []
    for q in t["questions"]:
        r = rows.get(q) or {}
        band = r.get("band") or 1.0
        b = r.get("baseline_score", (base.get(q) or {}).get("final_score"))
        tr = (trial.get(q) or {}).get("final_score")
        per[q] = {"baseline": b, "tested": r.get("run_score"), "trial": tr, "band": band,
                  "role": "affected" if q in t["affected"] else "healthy"}
        if tr is None or b is None:
            continue
        if q in t["affected"]:
            (fixed if tr >= b - band else still).append(q)
        elif tr < b - band:
            broke.append(q)
    tok = {"baseline": _tokens(base, t["questions"]), "tested": _tokens(tested, t["questions"]),
           "trial": _tokens(trial, t["questions"])}
    kept = None
    if None not in tok.values() and tok["baseline"] > tok["tested"]:
        kept = round(100 * (tok["baseline"] - tok["trial"]) / (tok["baseline"] - tok["tested"]))
    verdict = ("works" if fixed and not still and not broke else
               "partly" if fixed and not broke else
               "breaks something" if broke else "doesn't fix it")
    return {"per_question": per, "fixed": fixed, "still_worse": still, "broke": broke, "tokens": tok,
            "gain_kept_pct": kept, "result": verdict}


def recommend(item, overall=None):
    """The option the tests support: works > partly; keep_gain over undo when the change was a good
    trade; then the most saving kept. None if no tested option works or partly works."""
    order = {"works": 0, "partly": 1}
    tried = [(i, o) for i, o in enumerate((item.get("suggestion") or {}).get("options") or [])
             if (o.get("trial") or {}).get("status") == "done"]
    good = [(i, o) for i, o in tried if o["trial"]["result"] in order]
    if not good:
        return {"option": None, "why": "no tested option fixed it without breaking something" if tried
                else "no option has been tested yet (run with --test)"}
    good_trade = bool((overall or {}).get("good_trade"))

    def rank(io):
        o = io[1]
        kept = o["trial"].get("gain_kept_pct")
        return (order[o["trial"]["result"]], good_trade and o.get("kind") == "undo", -(kept if kept is not None else -999))
    i, o = sorted(good, key=rank)[0]
    tr = o["trial"]
    why = (f"option {i + 1} ({o.get('kind')}) {tr['result']}: fixed {', '.join(tr['fixed']) or 'none'}"
           + (f", still worse {', '.join(tr['still_worse'])}" if tr["still_worse"] else "")
           + f", no healthy question broke" + (f", keeps {tr['gain_kept_pct']}% of the token saving"
                                                if tr.get("gain_kept_pct") is not None else ""))
    return {"option": i, "why": why}
