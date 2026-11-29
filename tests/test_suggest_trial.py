"""
Tests for testing suggested options (suggest/trial.py, suggest_fixes.py --test), the thinking step's
model chain (suggest/models.py) and running a system from a patched copy (ARF_SOURCE_OVERRIDE).
No API calls: run_experiment/judge_run/compare are played by a fake runner.
    python tests/test_suggest_trial.py
"""

import builtins
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.dirname(os.path.abspath(__file__))]
os.environ.setdefault("GROQ_API_KEY", "offline-test")

from suggest import models, trial  # noqa: E402

failures = []


def ok(label, cond, detail=""):
    detail = str(detail).encode("ascii", "backslashreplace").decode() if detail else ""
    print(f"  {'OK  ' if cond else 'FAIL'}  {label}" + (f"  -> {detail[:400]}" if detail and not cond else ""))
    if not cond:
        failures.append(label)


def write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(data if isinstance(data, str) else json.dumps(data))


root = tempfile.mkdtemp()
runs, exps = os.path.join(root, "runs"), os.path.join(root, "experiments")
QS = ["q1", "q2", "q3", "q4", "q5", "q6"]
BASE = {q: 10.0 for q in QS}
TESTED = {**BASE, "q2": 8.0, "q3": 9.2}             # q2, q3 dipped
TOK = {"base": 1000, "tested": 700}                  # tokens per question


def make_run(name, scores, tok):
    for q, sc in scores.items():
        t = {"scenario_id": q, "question": f"{q}?", "answer": "a", "error": None, "timestamp": "2026-11-29T10:00:00",
             "usage": {"total_tokens": tok}, "final_score": sc}
        write(os.path.join(runs, name, "traces", f"{q}.json"), t)
        write(os.path.join(runs, name, "judged", f"{q}.json"), t)


make_run("base", BASE, TOK["base"])
make_run("tested", TESTED, TOK["tested"])
comp = {"target": "toy", "baseline_run_dir": "runs/base", "verdict": "NO REAL DIFFERENCE",
        "rows": [{"scenario_id": q, "baseline_score": BASE[q], "run_score": TESTED[q], "delta": TESTED[q] - BASE[q],
                  "band": 0.5, "direction": "down" if TESTED[q] < BASE[q] - 0.5 else "same", "run_passed": True}
                 for q in QS]}
write(os.path.join(exps, "toy_exp.yaml"), "name: toy_exp\nextends: toy_base\n")
ctx = {"run_dir": os.path.join(runs, "tested"), "runs_dir": runs, "experiments_dir": exps, "comparison": comp,
       "tested_experiment": "toy_exp", "source_dirs": [], "adapter_override": False, "moved_in_aa": {"q4"}, "healthy": 3}
problem = {"id": "drop:q2", "title": "q2 got worse", "scenario_ids": ["q2"], "cause": "RAG (the change being tested)",
           "evidence": {"overall": {"good_trade": True}}}


class FakeRunner:
    """Plays run_experiment.py / judge_run.py / compare.py. trial_scores: what the trial run scores."""

    def __init__(self, trial_scores, tok=750, judge_ok=True, errors=None):
        self.trial_scores, self.tok, self.judge_ok, self.errors, self.calls = trial_scores, tok, judge_ok, errors or {}, []

    def __call__(self, cmd, cwd=None, env=None, **kw):
        script = os.path.basename(cmd[1])
        self.calls.append((script, cmd[2:], dict(env or {})))
        if script == "run_experiment.py":
            qs = cmd[cmd.index("--scenarios") + 1:cmd.index("--yes")]
            name = json.load(open(cmd[2], encoding="utf-8")) if cmd[2].endswith(".json") else None  # noqa: F841
            run_dir = os.path.join(runs, f"trial_{len(self.calls)}")
            for q in qs:
                write(os.path.join(run_dir, "traces", f"{q}.json"),
                      {"scenario_id": q, "question": q, "answer": "a", "timestamp": "2026-11-29T11:00:00",
                       "error": self.errors.get(q), "error_type": "rate_limit" if q in self.errors else None,
                       "usage": {"total_tokens": self.tok}})
            self.last_env = env
            return SimpleNamespace(returncode=0, stdout=f"...\nSaved {run_dir}\n", stderr="")
        if script == "judge_run.py":
            run_dir = cmd[2]
            if self.judge_ok:
                for q in os.listdir(os.path.join(run_dir, "traces")):
                    t = json.load(open(os.path.join(run_dir, "traces", q), encoding="utf-8"))
                    t["final_score"] = self.trial_scores[t["scenario_id"]]
                    write(os.path.join(run_dir, "judged", q), t)
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            return SimpleNamespace(returncode=1, stdout="", stderr="daily limit")
        return SimpleNamespace(returncode=0, stdout="", stderr="")


print("which questions a test uses:")
opt = {"kind": "keep_gain", "title": "4 passages", "change_type": "setting", "settings": {"retrieval": {"final_top_k": 4}},
       "questions": ["q2", "q3"]}
p = trial.plan(problem, opt, comp, {"q4"}, 3)
ok("the option's questions + the problem's, then 3 healthy ones", p["affected"] == ["q2", "q3"] and len(p["controls"]) == 3, p)
ok("healthy = unchanged and not jumpy in the A/A test (q4 avoided)", "q4" not in p["controls"]
   and not set(p["controls"]) & {"q2", "q3"}, p)

cats = {"q1": "trend", "q2": "trend", "q3": "lookup", "q5": "lookup", "q6": "other", "q4": "trend"}
hq = trial.healthy_questions(comp, ["q2"], 3, {"q4"}, cats)
ok("healthy questions: the affected kind first (q1 trend), then one per other kind", hq[0] == "q1"
   and {cats[q] for q in hq} == {"trend", "lookup", "other"}, hq)

print("\nwhat can be tested:")
ok("a setting option with exact settings", trial.testable(opt, [], False) == (True, "settings"))
ok("a setting option without settings: no", not trial.testable({"change_type": "setting"}, [], False)[0])
code_opt = {"kind": "keep_gain", "title": "fix", "change_type": "code", "patch": "x", "patch_check": {"fits": True}}
ok("a code option needs the system's own folder", "source_dirs" in trial.testable(code_opt, [], True)[1])
ok("...and an adapter that can run a copy", "ARF_SOURCE_OVERRIDE" in trial.testable(code_opt, ["/x"], False)[1])
ok("...and a patch that fits", "doesn't fit" in trial.testable({**code_opt, "patch_check": {"fits": False}}, ["/x"], True)[1])

print("\na setting option that works:")
run = FakeRunner({"q2": 10.0, "q3": 10.0, **{q: 10.0 for q in QS}}, tok=760)
o = json.loads(json.dumps(opt))
t = trial.run_trial(o, problem, ctx, runner=run, log=lambda m: None)
ok("ran, judged, compared: done", t["status"] == "done" and [c[0] for c in run.calls]
   == ["run_experiment.py", "judge_run.py", "compare.py"], (t, [c[0] for c in run.calls]))
yaml_text = open(os.path.join(exps, t["name"] + ".yaml"), encoding="utf-8").read()
ok("the trial is a normal experiment extending the tested one, with the option's settings",
   "extends: toy_exp" in yaml_text and "final_top_k: 4" in yaml_text and "TRIAL" in yaml_text, yaml_text)
ok("only the planned questions were run", run.calls[0][1][1:-1][1:] == t["questions"]
   or set(run.calls[0][1]) >= set(t["questions"]), run.calls[0][1])
ok("works: q2 and q3 fixed, no healthy question broke", t["result"] == "works" and t["fixed"] == ["q2", "q3"]
   and t["broke"] == [], t)
ok("tokens on the same questions in all three runs", t["tokens"] == {"baseline": 5000, "tested": 3500, "trial": 3800}, t["tokens"])
ok("...so it keeps 80% of the saving", t["gain_kept_pct"] == 80, t["gain_kept_pct"])
ok("run again: already done, nothing re-run", trial.run_trial(o, problem, ctx, runner=FakeRunner({}), log=lambda m: None)
   is t)

print("\none that breaks a healthy question:")
o2 = json.loads(json.dumps(opt))
controls = trial.plan(problem, o2, comp, {"q4"}, 3)["controls"]
t2 = trial.run_trial(o2, problem, ctx, runner=FakeRunner({**{q: 10.0 for q in QS}, controls[0]: 7.0}), log=lambda m: None)
ok("breaks something: the healthy question that dropped is named", t2["result"] == "breaks something"
   and t2["broke"] == [controls[0]], t2)
o3 = json.loads(json.dumps(opt))
t3 = trial.run_trial(o3, problem, ctx, runner=FakeRunner({**{q: 10.0 for q in QS}, "q3": 8.0}), log=lambda m: None)
ok("partly: q2 fixed, q3 still worse", t3["result"] == "partly" and t3["still_worse"] == ["q3"], t3)

print("\nstops and continues:")
o4 = json.loads(json.dumps(opt))
r4 = FakeRunner({q: 10.0 for q in QS}, judge_ok=False)
t4 = trial.run_trial(o4, problem, ctx, runner=r4, log=lambda m: None)
ok("judging hits the daily limit: stays 'ran', says to run --test again", t4["status"] == "ran" and "again" in t4["why"], t4)
r4.judge_ok = True
t4 = trial.run_trial(o4, problem, ctx, runner=r4, log=lambda m: None)
ok("...next time it continues with judging (no re-run of the system)", t4["status"] == "done"
   and [c[0] for c in r4.calls].count("run_experiment.py") == 1, [c[0] for c in r4.calls])
o5 = json.loads(json.dumps(opt))
t5 = trial.run_trial(o5, problem, ctx, runner=FakeRunner({q: 10.0 for q in QS}, errors={"q2": "429"}), log=lambda m: None)
ok("the system hit its rate limit: run_failed, not judged", t5["status"] == "run_failed" and "rate_limit" in t5["why"], t5)

print("\nundo = the baseline: known, not re-run:")
kctx = {**ctx, "tested_settings": {"retrieval": {"final_top_k": 3}}, "baseline_settings": {},
        "baseline_effective": {"retrieval": {"final_top_k": 6, "rrf_k": 60}}}
for sett in ({"retrieval": {"final_top_k": 6}}, {"retrieval": {"final_top_k": None}}):
    u = {"kind": "undo", "title": "back", "change_type": "setting", "settings": sett}
    nr = FakeRunner({})
    tu = trial.run_trial(u, problem, kctx, runner=nr, log=lambda m: None)
    ok(f"undo {sett['retrieval']}: filled in from the baseline run, nothing run", tu.get("known") and nr.calls == []
       and tu["status"] == "done" and tu["result"] == "works" and tu["gain_kept_pct"] == 0, tu)
ok("a different value (5) is a real test", not trial.same_as_baseline(
   {"change_type": "setting", "settings": {"retrieval": {"final_top_k": 5}}}, kctx))
ok("unknown effective config: compared with the experiment files", trial.same_as_baseline(
   {"change_type": "setting", "settings": {"retrieval": {"final_top_k": None}}},
   {**kctx, "baseline_effective": None}))

print("\nthe recommendation:")
undo = {"kind": "undo", "title": "back to 6", "trial": {"status": "done", "result": "works", "fixed": ["q2"],
                                                         "still_worse": [], "broke": [], "gain_kept_pct": 0}}
keep = {"kind": "keep_gain", "title": "4", "trial": {"status": "done", "result": "works", "fixed": ["q2"],
                                                       "still_worse": [], "broke": [], "gain_kept_pct": 80}}
bad = {"kind": "keep_gain", "title": "3+rerank", "trial": {"status": "done", "result": "breaks something", "fixed": ["q2"],
                                                             "still_worse": [], "broke": ["q5"], "gain_kept_pct": 95}}
item = {"suggestion": {"options": [undo, bad, keep]}}
rec = trial.recommend(item, {"good_trade": True})
ok("good trade: the keep_gain that works wins over undo; the one that breaks something is never picked",
   rec["option"] == 2 and "80%" in rec["why"], rec)
ok("nothing works -> no recommendation, says so", trial.recommend({"suggestion": {"options": [bad]}})["option"] is None)
ok("nothing tested yet -> says to run --test", "--test" in trial.recommend({"suggestion": {"options": [opt]}})["why"])

print("\na code option: patched COPY, original untouched:")
src = os.path.join(root, "Their-System")
write(os.path.join(src, "dd", "__init__.py"), "")
write(os.path.join(src, "dd", "retrieval.py"), "TOP_K = 3\n")
write(os.path.join(src, ".env"), "GROQ_API_KEY=gsk_their_key_1234567890")
write(os.path.join(src, ".venv", "big.bin"), "x")
patch = "--- a/Their-System/dd/retrieval.py\n+++ b/Their-System/dd/retrieval.py\n@@ -1 +1 @@\n-TOP_K = 3\n+TOP_K = 4\n"
copo = {"kind": "keep_gain", "title": "fix", "change_type": "code", "patch": patch, "patch_check": {"fits": True},
        "questions": ["q2"]}
seen = {}


class CopyCheck(FakeRunner):
    def __call__(self, cmd, cwd=None, env=None, **kw):
        if os.path.basename(cmd[1]) == "run_experiment.py":
            c = (env or {}).get("ARF_SOURCE_OVERRIDE")
            seen.update(copy=c, patched=open(os.path.join(c, "dd", "retrieval.py")).read() if c else None,
                        venv=os.path.exists(os.path.join(c, ".venv")) if c else None,
                        env_file=os.path.exists(os.path.join(c, ".env")) if c else None)
        return super().__call__(cmd, cwd, env, **kw)


cctx = {**ctx, "source_dirs": [src], "adapter_override": True}
tc = trial.run_trial(copo, problem, cctx, runner=CopyCheck({q: 10.0 for q in QS}), log=lambda m: None)
ok("the system ran from a copy with the patch applied", seen.get("patched") == "TOP_K = 4\n", seen)
ok("the copy has no .venv but keeps the system's own .env (its key)", seen.get("venv") is False and seen.get("env_file"), seen)
ok("the original file is unchanged", open(os.path.join(src, "dd", "retrieval.py")).read() == "TOP_K = 3\n")
ok("the copy is deleted afterwards", seen.get("copy") and not os.path.exists(seen["copy"]), seen.get("copy"))
ok("the trial records which files were patched", tc.get("patched_files") == ["dd/retrieval.py"] and tc["status"] == "done", tc)
bad_patch = dict({k: v for k, v in copo.items() if k != "trial"}, patch="--- a/adapters/x.py\n+++ b/adapters/x.py\n@@ -1 +1 @@\n-a\n+b\n")
tb = trial.run_trial(bad_patch, problem, cctx, runner=CopyCheck({}), log=lambda m: None)
ok("a patch on the framework (not the system) isn't tested", tb["status"] == "not_testable"
   and "system's own code" in tb["why"], tb)

print("\nthe adapter runs the copy's code first (ARF_SOURCE_OVERRIDE):")
import adapters.financial_dd as fdd  # noqa: E402
env = fdd.worker_env({"ARF_SOURCE_OVERRIDE": src, "PYTHONPATH": "/orig", "PATH": os.environ.get("PATH", "")}, env_file="/none")
ok("PYTHONPATH starts with the copy", env["PYTHONPATH"].split(os.pathsep)[0] == src and "/orig" in env["PYTHONPATH"], env["PYTHONPATH"])
orig = os.path.join(root, "orig")
write(os.path.join(orig, "dd", "__init__.py"), "")
out = subprocess.run([sys.executable, "-c", "import dd, os; print(os.path.realpath(dd.__file__))"],
                     env={**env, "PYTHONPATH": os.pathsep.join([src, orig])}, capture_output=True, text=True)
ok("python imports dd from the copy, not the original", out.stdout.strip().startswith(os.path.realpath(src)), out)
ok("the adapter says it supports this", fdd.SUPPORTS_SOURCE_OVERRIDE is True)
worker = open(os.path.join(REPO, "adapters", "financial_dd_worker.py"), encoding="utf-8").read()
ok("the worker refuses to run the original when a copy was asked for", "sys.exit(3)" in worker
   and "ARF_SOURCE_OVERRIDE" in worker)

print("\nthe thinking step's model chain (Groq -> Gemini):")


class Fake:
    def __init__(self, name, fail=None):
        self.name, self.fail, self.models = name, fail, []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kw):
        self.models.append(kw["model"])
        if self.fail:
            raise RuntimeError(self.fail)
        return f"answer from {self.name}"


g = Fake("groq", fail="Error code: 429 - Rate limit reached for model on tokens per day (TPD): Limit 200000")
m = Fake("gemini")
chain = models.ChainClient([{"name": "groq", "model": "gpt-oss", "client": g}, {"name": "gemini", "model": "gemini-x", "client": m}])
with contextlib.redirect_stdout(io.StringIO()) as said:
    r = chain.create(model="ignored", messages=[])
ok("Groq out of daily quota -> the same call goes to Gemini, with Gemini's model", r == "answer from gemini"
   and m.models == ["gemini-x"] and "switching to gemini" in said.getvalue(), (r, m.models, said.getvalue()))
ok("the rest of the run stays on Gemini", chain.create(model="x", messages=[]) == "answer from gemini" and g.models == ["gpt-oss"])
ok("which model answered is recorded", chain.used == ["gemini:gemini-x", "gemini:gemini-x"], chain.used)
g2 = Fake("groq", fail="Error code: 400 - bad request")
c2 = models.ChainClient([{"name": "groq", "model": "a", "client": g2}, {"name": "gemini", "model": "b", "client": Fake("g")}])
try:
    c2.create(model="x", messages=[])
    ok("an ordinary error does NOT switch provider", False)
except RuntimeError:
    ok("an ordinary error does NOT switch provider", True)
c3 = models.ChainClient([{"name": "groq", "model": "a", "client": g}, {"name": "gemini", "model": "b",
                         "client": Fake("gem", fail='{"error": {"status": "RESOURCE_EXHAUSTED", "message": "quota exceeded"}}')}])
try:
    with contextlib.redirect_stdout(io.StringIO()):
        c3.create(model="x", messages=[])
    ok("all out of quota -> QuotaUsedUp", False)
except models.QuotaUsedUp:
    ok("all out of quota -> QuotaUsedUp", True)
ok("Gemini's per-minute limit is not a daily quota", not models.is_quota_error(Exception("429 quota exceeded per minute")))
links = models.chain_client({"GROQ_API_KEY": "x", "GEMINI_API_KEY": "y"}).links
ok("both keys -> Groq first, then Gemini", [l_["name"] for l_ in links] == ["groq", "gemini"])
ok("no Gemini key -> Groq only", [l_["name"] for l_ in models.chain_client({"GROQ_API_KEY": "x"}).links] == ["groq"])
ok("one entry per provider (no rotating accounts)", len({p_["name"] for p_ in models.PROVIDERS}) == len(models.PROVIDERS))
ok("the judges never use the chain", "suggest.models" not in open(os.path.join(REPO, "run_judges.py"), encoding="utf-8").read()
   and "suggest.models" not in open(os.path.join(REPO, "suggest", "trial.py"), encoding="utf-8").read())

print("\nthe command: --test")
import suggest_fixes  # noqa: E402
rd = os.path.join(runs, "tested")
write(os.path.join(rd, "run_meta.json"), {"experiment": "toy_exp", "resolved_config": {"target": "toy"}})
write(os.path.join(rd, "comparison.json"), comp)
rep = {"run": "tested", "target": "toy", "model": "m", "items": [{"problem": problem, "status": "suggested", "steps": 1,
       "tokens": 1, "suggestion": {"title": "t", "options": [json.loads(json.dumps(opt)),
                                                             {"kind": "undo", "title": "u", "change_type": "setting",
                                                              "settings": {"retrieval": {"final_top_k": 6}}}]}}]}
suggest_fixes.save_report(rd, rep)
real_source, real_exp = suggest_fixes.source_dirs, None
suggest_fixes.source_dirs = lambda target: []
suggest_fixes.REPO_EXPERIMENTS = exps
real_input = builtins.input


def cli(argv, runner, answer="y"):
    builtins.input = lambda prompt="": answer
    try:
        with contextlib.redirect_stdout(io.StringIO()) as o_:
            code = suggest_fixes.main(argv, runner=runner)
    finally:
        builtins.input = real_input
    return code, o_.getvalue()


import suggest.trial as trial_mod  # noqa: E402
real_ctx_dir = os.path.join(REPO, "experiments")
orig_test_options = suggest_fixes.test_options


def patched_test_options(run_dir, report, args, runner=None):
    # point the trials at this test's experiments folder instead of the repo's
    real = os.path.join
    suggest_fixes.os.path.join = lambda *a: exps if a == (suggest_fixes.REPO, "experiments") else real(*a)
    try:
        return orig_test_options(run_dir, report, args, runner)
    finally:
        suggest_fixes.os.path.join = real


suggest_fixes.test_options = patched_test_options
code_, out = cli([rd, "--test", "--only", "q9"], FakeRunner({q: 10.0 for q in QS}), answer="n")
ok("--test --only q9: no options for that question", "No untested options" in out, out)
code_, out = cli([rd, "--test"], FakeRunner({q: 10.0 for q in QS}), answer="n")
ok("--test lists the options and their questions, asks first; 'no' runs nothing",
   "questions: q2, q3 + healthy" in out and "Nothing run" in out, out)
runner = FakeRunner({q: 10.0 for q in QS}, tok=760)
code_, out = cli([rd, "--test", "--yes"], runner)
saved = json.load(open(os.path.join(rd, "suggestions.json"), encoding="utf-8"))
item = saved["items"][0]
ok("both options tested and saved", all((o_.get("trial") or {}).get("status") == "done" for o_ in item["suggestion"]["options"]), out)
ok("good trade: the keep_gain option is recommended over undo", item["recommended"]["option"] == 0
   and "RECOMMENDED" in out, (item.get("recommended"), out[-600:]))
md = open(os.path.join(rd, "suggestions.md"), encoding="utf-8").read()
ok("suggestions.md shows the test table and the recommendation", "**Tested** on" in md and "| q2 | affected |" in md
   and "Recommended after testing" in md, md[:800])
suggest_fixes.test_options = orig_test_options
suggest_fixes.source_dirs = real_source

shutil.rmtree(root, ignore_errors=True)
print("\nPASS" if not failures else f"\nFAIL: {failures}")
sys.exit(1 if failures else 0)
