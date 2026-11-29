"""
Suggest fixes for the problems a run found. Never edits, runs or applies anything:
it writes suggestions for a human to read and decide on.

    python suggest_fixes.py runs/<run> --list          # the problems it would look at (0 API calls)
    python suggest_fixes.py runs/<run>                 # investigate them (asks first; framework key)
    python suggest_fixes.py runs/<run> --only fdd_q20  # just the problems on these questions
    python suggest_fixes.py runs/<run> --redo          # look again at problems already done

Problems (suggest/problems.py): crashes, failed LLM/tool calls inside an answer, and drops that
diagnose.py explained with a fixable cause. INFRA / CONFIG / UNCLEAR drops are listed as skipped,
with the reason. A drop on a question that also moved in an A/A test is marked "maybe noise".

For each problem a model (one fixed model, temperature 0) reads the evidence and the code with
read-only tools, then submits: what's wrong in plain words, the evidence (file:line), the change
(a patch, a prompt change or a setting), confidence, how to check it and the risks. Each patch is
checked against the current files (fits / doesn't fit); nothing is applied.

What the model can read: the framework's folder plus the system's own source folders
(targets.yaml `source_dirs`, or the target module's source_dirs() function). Never .env files,
keys, virtual environments, .git, runs/ or data files. Parts of that code and the problem's
evidence are sent to the model's provider, so the command says which folders before asking.

Budgets: --max problems per run (default 5), --max-steps model calls and --max-tokens tokens per
problem. Results: runs/<run>/suggestions.json and suggestions.md, saved after each problem, so a
stop (daily limit, Ctrl+C) loses nothing and a re-run continues.
"""

import argparse
import json
import os
import sys
from datetime import datetime

from suggest import problems as problems_mod
from suggest.agent import DEFAULT_MODEL, public, suggest_one
from suggest.tools import Sandbox

REPO = os.path.dirname(os.path.abspath(__file__))


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def source_dirs(target):
    """The system's own code folders: targets.yaml source_dirs, else the target module's source_dirs()."""
    import importlib

    import target_config
    try:
        cfg, entry = target_config.get(target), target_config._targets().get(target) or {}
    except Exception:  # noqa: BLE001  (an unknown target: framework folder only)
        return []
    dirs = [os.path.expandvars(os.path.expanduser(d)) for d in (cfg.get("source_dirs") or [])]
    if not dirs and entry.get("module"):
        try:
            mod = importlib.import_module(entry["module"])
            dirs = list(mod.source_dirs()) if hasattr(mod, "source_dirs") else []
        except Exception:  # noqa: BLE001
            dirs = []
    return [os.path.abspath(d) for d in dirs if d and os.path.isdir(d)]


def system_info(target, run_dir):
    import target_config
    meta = _read_json(os.path.join(run_dir, "run_meta.json")) or {}
    try:
        cfg, entry = target_config.get(target), target_config._targets().get(target) or {}
    except Exception:  # noqa: BLE001
        cfg, entry = {}, {}
    return {"target": target,
            "entry_point": f"{entry.get('module')}.{entry.get('function')}" if entry.get("module") else None,
            "description": cfg.get("about") or cfg.get("description"),
            "experiment": meta.get("experiment"), "settings": (meta.get("resolved_config") or {}).get("settings")}


def load_report(run_dir):
    return _read_json(os.path.join(run_dir, "suggestions.json")) or {"items": []}


def save_report(run_dir, report):
    report["updated_at"] = datetime.now().isoformat(timespec="seconds")
    tmp = os.path.join(run_dir, "suggestions.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    os.replace(tmp, os.path.join(run_dir, "suggestions.json"))
    with open(os.path.join(run_dir, "suggestions.md"), "w", encoding="utf-8") as f:
        f.write(to_markdown(report))


def to_markdown(report):
    out = [f"# Suggested fixes: {report.get('run')}", "",
           f"Model {report.get('model')} · {len(report['items'])} problem(s) looked at · updated {report.get('updated_at')}.",
           "Nothing here was applied. Patches were only checked against the current code; quotes were checked "
           "against the evidence. The owner chooses.", ""]
    for pt in report.get("patterns") or []:
        out.append(f"- **Pattern:** {pt['cause']} on {', '.join(pt['scenario_ids'])}: one fix could help all of them.")
    if report.get("patterns"):
        out.append("")
    for it in report["items"]:
        s, p = it.get("suggestion") or {}, it["problem"]
        out += [f"## {s.get('title') or p['title']}", "",
                f"{p['title']} · questions: {', '.join(p['scenario_ids'])} · status: **{it['status']}**"
                + (f" · confidence: {s.get('confidence')}" if s.get("confidence") else "")
                + (" · maybe noise (also moved in the A/A test)" if p.get("maybe_noise") else ""), ""]
        if it["status"] == "stopped":
            out += [f"Stopped: {it.get('reason')}", ""]
            continue
        rec = it.get("recommended") or {}
        if rec:
            out += [f"**Recommended after testing:** {rec['why']}" if rec.get("option") is not None
                    else f"**No recommendation yet:** {rec.get('why')}", ""]
        if s.get("confidence_note"):
            out += [f"_Confidence {s['confidence_note']}._", ""]
        if s.get("what_is_wrong"):
            out += [s["what_is_wrong"], ""]
        out += [f"- {e}" for e in s.get("evidence") or []] + [""]
        for c in s.get("claim_check") or []:
            out.append(f"> **Check:** \"{c['quote']}\" {c['why']}.")
        if s.get("claim_check"):
            out.append("")
        if s.get("missing"):
            out += [f"> **Missing:** {s['missing']}", ""]
        for i, o in enumerate(s.get("options") or [], 1):
            out += [f"### Option {i} ({o.get('kind')}): {o.get('title')}", "",
                    f"{o.get('change_type')} change · confidence {o.get('confidence')}"
                    + (f" ({o['confidence_note']})" if o.get("confidence_note") else ""), ""]
            for k, label in (("setting_change", "Setting"), ("expected_quality", "Quality"), ("expected_cost", "Cost")):
                if o.get(k):
                    out.append(f"- **{label}:** {o[k]}")
            out += [f"- {e}" for e in o.get("evidence") or []] + [""]
            out += _trial_lines(o.get("trial"))
            if o.get("patch"):
                pc = o.get("patch_check") or {}
                out += [f"**Patch** ({'fits the current code' if pc.get('fits') else 'does NOT fit: ' + str(pc.get('why'))}):", "",
                        "```diff", o["patch"].rstrip(), "```", ""]
        for k, label in (("how_to_check", "How to check"), ("risks", "Risks")):
            if s.get(k):
                out += [f"**{label}:** {s[k]}", ""]
        out += [f"_{it['steps']} model calls, {it['tokens']:,} tokens; read: {', '.join(it.get('files_read') or []) or 'nothing'}_", ""]
    if report.get("skipped"):
        out += ["## Skipped (not something code can fix)", ""] + [
            f"- {s.get('scenario_id')}: {s.get('cause') or s.get('kind')}: {s['why']}" for s in report["skipped"]]
    return "\n".join(out) + "\n"


def _trial_lines(t):
    if not t:
        return ["_Not tested yet (run with --test)._", ""]
    if t.get("status") != "done":
        return [f"_Test: {t.get('status')}" + (f": {t['why']}" if t.get("why") else "") + "._", ""]
    out = [f"**Tested** on {', '.join(t['affected'])} + healthy {', '.join(t['controls'])} "
           f"(run `{t.get('run_dir')}`{', reused' if t.get('reused') else ''}): **{t['result']}**", "",
           "| question | role | baseline | tested run | with this option |", "|---|---|---|---|---|"]
    for q, v in (t.get("per_question") or {}).items():
        out.append(f"| {q} | {v['role']} | {_f(v['baseline'])} | {_f(v['tested'])} | {_f(v['trial'])} |")
    tok = t.get("tokens") or {}
    out += ["", f"Tokens on these questions: baseline {_n(tok.get('baseline'))}, tested run {_n(tok.get('tested'))}, "
                f"with this option {_n(tok.get('trial'))}"
            + (f" (keeps {t['gain_kept_pct']}% of the saving)" if t.get("gain_kept_pct") is not None else "") + ".", ""]
    return out


def _f(x):
    return "-" if x is None else f"{x:.1f}"


def _n(x):
    return "?" if x is None else f"{x:,}"


def make_client(model=None):
    """The thinking step's model chain: Groq, then Gemini if GEMINI_API_KEY is set (suggest/models.py)."""
    from dotenv import load_dotenv

    from suggest.models import chain_client
    load_dotenv(os.path.join(REPO, ".env"))
    chain = chain_client()
    if model:
        chain.links[0]["model"] = model if chain.links[0]["name"] == "groq" else chain.links[0]["model"]
    return chain


def main(argv=None, client=None, runner=None):
    ap = argparse.ArgumentParser(description="Suggest fixes for a run's problems (never applies them).")
    ap.add_argument("run_dir")
    ap.add_argument("--list", action="store_true", help="show the problems only (0 API calls)")
    ap.add_argument("--only", default="", help="comma-separated question ids")
    ap.add_argument("--max", type=int, default=5, help="problems to look at in this run (default 5)")
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=30_000)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--redo", action="store_true", help="look again at problems already done")
    ap.add_argument("--yes", action="store_true", help="don't ask before the API calls")
    ap.add_argument("--test", action="store_true",
                    help="test the suggested options: run each on the affected + a few healthy questions, judge, compare")
    ap.add_argument("--test-max", type=int, default=3, help="options to test in this call (default 3)")
    ap.add_argument("--healthy", type=int, default=3, help="healthy questions per test (default 3)")
    args = ap.parse_args(argv)

    run_dir = args.run_dir.rstrip("/\\")
    if not os.path.isfile(os.path.join(run_dir, "run_meta.json")):
        print(f"{run_dir}: not a run folder (no run_meta.json)")
        return 1
    found, skipped = problems_mod.problems(run_dir)
    only = {x.strip() for x in args.only.split(",") if x.strip()}
    if only:
        found = [p for p in found if only & set(p["scenario_ids"])]
    report = load_report(run_dir)
    done = {it["problem"]["id"] for it in report["items"] if it["status"] in ("suggested", "no_fix")}
    todo = [p for p in found if args.redo or p["id"] not in done]

    print(f"{len(found)} problem(s) in {os.path.basename(run_dir)}"
          + (f" ({len(found) - len(todo)} already have a suggestion)" if len(found) != len(todo) else "") + ":")
    for p in found:
        mark = "done" if p["id"] in done and not args.redo else "    "
        print(f"  {mark}  {p['title']}  [{', '.join(p['scenario_ids'])}]" + ("  (maybe noise)" if p.get("maybe_noise") else ""))
    for s in skipped:
        print(f"  skip  {s.get('scenario_id')}: {s.get('cause') or s.get('kind')}: {s['why']}")
    for pt in problems_mod.patterns(found):
        print(f"  pattern: {pt['cause']} on {', '.join(pt['scenario_ids'])} (one fix could help all of them)")
    if args.list or not todo:
        if not todo and not args.list:
            print("Nothing new to look at (use --redo to look again).")
        if args.test and not args.list:
            return test_options(run_dir, report, args, runner)
        return 0

    todo = todo[:args.max]
    target = found[0]["target"] if found else None
    box = Sandbox([REPO] + source_dirs(target))
    from suggest.models import describe as models_available
    chain = ", then ".join(models_available()) or args.model
    print(f"\nWill investigate {len(todo)} problem(s) with {chain}, at most {args.max_steps} calls and "
          f"{args.max_tokens:,} tokens each (at most {len(todo) * args.max_tokens:,} tokens, usually far fewer).")
    print("On a free Groq account (about 8,000 tokens a minute) expect about 1 to 2 minutes per call; "
          "progress is printed as it goes.")
    print("It reads (never .env, keys, venvs, .git, runs/ or data files) and sends parts of this code to the model:")
    for d in box.describe():
        print(f"  {d['path']}")
    if not args.yes and input("Continue? [y/N] ").strip().lower() not in ("y", "yes"):
        print("Nothing sent.")
        return 0

    import rate_limit

    from suggest.models import QuotaUsedUp
    client = client or make_client(args.model)
    report.update({"run": os.path.basename(run_dir), "target": target, "model": args.model,
                   "skipped": skipped, "patterns": problems_mod.patterns(found),
                   "folders": [d["path"] for d in box.describe()]})
    info = system_info(target, run_dir)
    for i, p in enumerate(todo, 1):
        print(f"\n[{i}/{len(todo)}] {p['title']} ...")
        box.reads = []
        before = len(getattr(client, "used", []))
        try:
            res = suggest_one(p, box, client, args.model, info, args.max_steps, args.max_tokens,
                              on_step=lambda n, what, tok: print(f"    call {n}: {what}  ({tok:,} tokens so far)", flush=True))
        except KeyboardInterrupt:
            print("Stopped. What's done is saved; run the same command to continue.")
            return 1
        except Exception as e:  # noqa: BLE001
            if isinstance(e, QuotaUsedUp) or rate_limit.is_daily_limit_error(e):
                print("Every model's daily quota is used up. What's done is saved; run the same command tomorrow to continue.")
                return 1
            res = {"status": "stopped", "suggestion": None, "reason": f"{type(e).__name__}: {str(e)[:300]}",
                   "steps": 0, "tokens": 0, "files_read": [], "patch_check": None}
        res["models"] = sorted(set(getattr(client, "used", [])[before:])) or [args.model]
        report["items"] = [it for it in report["items"] if it["problem"]["id"] != p["id"]] + [{"problem": public(p), **res}]
        save_report(run_dir, report)
        s = res.get("suggestion") or {}
        print(f"  {res['status']}: {s.get('title') or res.get('reason')}"
              + (f"  [confidence {s.get('confidence')}]" if s.get("confidence") else ""))
        if s.get("confidence_note"):
            print(f"    confidence {s['confidence_note']}")
        for o in s.get("options") or []:
            pc = o.get("patch_check")
            print(f"    option ({o.get('kind')}, {o.get('change_type')}, confidence {o.get('confidence')}): {o.get('title')}"
                  + (f"\n      patch: {'fits the current code' if pc['fits'] else 'does NOT fit: ' + pc['why']}" if pc else ""))
        for c in s.get("claim_check") or []:
            print(f"    CHECK \"{c['quote']}\": {c['why']}")
        if s.get("missing"):
            print(f"    missing: {s['missing']}")
        print(f"    {res['steps']} calls, {res['tokens']:,} tokens ({', '.join(res['models'])})")
    print(f"\nSaved: {os.path.join(run_dir, 'suggestions.md')} (and on the dashboard: Experiments -> this run)")
    if args.test:
        return test_options(run_dir, report, args, runner)
    if any((it.get("suggestion") or {}).get("options") for it in report["items"]):
        print(f"Next: test the options before trusting them: python suggest_fixes.py {run_dir} --test")
    return 0


def _change_key(o):
    return json.dumps({"settings": o.get("settings"), "patch": o.get("patch")}, sort_keys=True)


def test_options(run_dir, report, args, runner=None):
    """Test suggested options (suggest/trial.py): each on the affected + a few healthy questions, with the
    system's own model and the target's judges (never switched), then compared with the baseline."""
    import importlib

    import target_config
    from suggest import trial
    comp = _read_json(os.path.join(run_dir, "comparison.json")) or {}
    meta = _read_json(os.path.join(run_dir, "run_meta.json")) or {}
    target = report.get("target") or comp.get("target")
    runs_dir = os.path.dirname(os.path.normpath(run_dir)) or "runs"
    entry = target_config._targets().get(target) or {}
    try:
        override = bool(getattr(importlib.import_module(entry["module"]), "SUPPORTS_SOURCE_OVERRIDE", False))
    except Exception:  # noqa: BLE001
        override = False
    tested_settings = baseline_settings = None
    try:
        import experiment_config
        exp_dir = os.path.join(REPO, "experiments")
        tested_settings = experiment_config.load_experiment(
            os.path.join(exp_dir, f"{meta.get('experiment')}.yaml"))["settings"]
        baseline_settings = experiment_config.load_experiment(
            os.path.join(exp_dir, f"{comp.get('baseline_experiment')}.yaml"))["settings"]
    except Exception:  # noqa: BLE001  (unknown: every option is run)
        pass
    ctx = {"run_dir": run_dir, "runs_dir": runs_dir, "experiments_dir": os.path.join(REPO, "experiments"),
           "tested_settings": tested_settings, "baseline_settings": baseline_settings,
           "baseline_effective": ((_read_json(os.path.join(trial._run_path(runs_dir, comp.get("baseline_run_dir")),
                                                           "run_meta.json")) or {}).get("system") or {}).get("effective_config"),
           "comparison": comp, "tested_experiment": meta.get("experiment"), "source_dirs": source_dirs(target),
           "adapter_override": override, "moved_in_aa": problems_mod.aa_moved(runs_dir, target), "healthy": args.healthy}
    todo, done_by_key = [], {}
    only = {x.strip() for x in (getattr(args, "only", "") or "").split(",") if x.strip()}
    for it in report["items"]:
        if only and not only & set(it["problem"].get("scenario_ids") or []):
            continue
        for o in (it.get("suggestion") or {}).get("options") or []:
            st = (o.get("trial") or {}).get("status")
            if st == "done":
                done_by_key.setdefault(_change_key(o), o["trial"])
            elif st != "not_testable":
                todo.append((it, o))
    if not todo:
        print("\nNo untested options." if report["items"] else "\nNo suggestions yet: run without --test first.")
        _finish_recommendations(run_dir, report)
        return 0
    plans = []
    for it, o in todo:
        ok_, how = trial.testable(o, ctx["source_dirs"], override)
        p = trial.plan(it["problem"], o, comp, ctx["moved_in_aa"], args.healthy) if ok_ else None
        plans.append((it, o, ok_, how, p))
    runnable = [x for x in plans if x[2]][:args.test_max]
    print(f"\nOptions to test ({len(runnable)} now, at most {args.test_max} per call):")
    for it, o, ok_, how, p in plans:
        known = ok_ and trial.same_as_baseline(o, ctx)
        print(f"  {'known' if known else 'test' if (it, o, ok_, how, p) in runnable else 'skip'}  {it['problem']['title']}: "
              f"({o.get('kind')}) {o.get('title')}" + (f"\n        questions: {', '.join(p['affected'])} + healthy "
                                                        f"{', '.join(p['controls'])}  [{how}]" if ok_ else f"  [{how}]"))
    for it, o, ok_, how, p in plans:
        if not ok_:
            o["trial"] = {"status": "not_testable", "why": how}
    if not runnable:
        save_report(run_dir, report)
        return 0
    tested_traces = trial._traces(run_dir)
    est = sum(((tested_traces.get(q) or {}).get("usage") or {}).get("total_tokens") or 0
              for _, o, _, _, p in runnable if not trial.same_as_baseline(o, ctx) for q in p["questions"])
    print(f"Each test runs the system on those questions with its own model and key (about {est:,} tokens in all, "
          "from the tested run), then judges them with the framework's key. The model and judges are never switched "
          "for a test. Code options run on a temporary copy; the original folder is never changed.")
    if not args.yes and input("Run these tests? [y/N] ").strip().lower() not in ("y", "yes"):
        save_report(run_dir, report)
        print("Nothing run.")
        return 0
    for it, o, _, how, _ in runnable:
        print(f"\n  testing: ({o.get('kind')}) {o.get('title')}")
        same = done_by_key.get(_change_key(o))
        if same and set(trial.plan(it["problem"], o, comp, ctx["moved_in_aa"], args.healthy)["affected"]) <= set(same["questions"]):
            o["trial"] = dict(same, reused=True)
            print("      same change already tested on these questions: reusing that result")
        else:
            t = trial.run_trial(o, it["problem"], ctx, runner=runner,
                                log=lambda m: print(m, flush=True))
            if t.get("status") == "done":
                done_by_key[_change_key(o)] = t
        t = o["trial"]
        if t.get("status") == "done":
            print(f"      {t['result']}: fixed {', '.join(t['fixed']) or 'none'}"
                  + (f"; still worse {', '.join(t['still_worse'])}" if t["still_worse"] else "")
                  + (f"; BROKE {', '.join(t['broke'])}" if t["broke"] else "; no healthy question broke")
                  + (f"; keeps {t['gain_kept_pct']}% of the token saving" if t.get("gain_kept_pct") is not None else ""))
        else:
            print(f"      {t.get('status')}: {t.get('why')}")
        save_report(run_dir, report)
    _finish_recommendations(run_dir, report)
    return 0


def _finish_recommendations(run_dir, report):
    from suggest import trial
    print()
    for it in report["items"]:
        if not (it.get("suggestion") or {}).get("options"):
            continue
        it["recommended"] = trial.recommend(it, (it["problem"].get("evidence") or {}).get("overall"))
        print(f"  {it['problem']['title']}: " + (f"RECOMMENDED {it['recommended']['why']}"
                                                  if it["recommended"]["option"] is not None else it["recommended"]["why"]))
    save_report(run_dir, report)


if __name__ == "__main__":
    sys.exit(main())
