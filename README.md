# Agent Reliability & Regression Testing Framework

**[Live demo](https://agent-reliability-framework.onrender.com)**: a read-only dashboard of real recorded runs (free hosting, so the first load can take about a minute).

A framework that answers one question: **did my AI system get worse after I changed something?** And if it did: which answers moved, by how much, and why.

When you tweak a prompt, swap a model or change a retrieval setting, an LLM-powered system can silently get worse in ways that are easy to miss by eyeballing a few outputs. And the same system gives different answers on different runs, so one bad answer can be pure chance. This framework runs a fixed set of test questions through the old and the new version, scores every answer with a panel of LLM judges against an answer key, and uses paired statistics, checked against noise measured from runs where nothing changed, to decide whether the difference is real.

**What it has found so far** (all from recorded runs; details in [Results](#results)):

- A shorter system prompt cut tokens by 26% but dropped the pass rate from **27/31 to 17/31**: DECLINED, McNemar p = 0.002.
- The same configuration run twice, with **nothing changed**, moved the pass rate from 87% to 77%. That noise is why single runs and raw pass rates aren't trusted here.
- One of its own judges **rewarded invented answers** (10/10) and punished honest "I don't know" ones. Found, fixed, re-measured.
- Checked against 29 hand labels, the judges agreed with a human on **93%** of answers, but **Cohen's kappa was about 0**: they disagreed on the only two answers either side failed. Averaging the judges had hidden a correctness failure.

It has been tested on two systems: a tool-using customer-support agent (built here) and a separate financial-filings RAG system, plugged in without changing its code.

## Contents

[Quick start](#quick-start) · [Architecture](#architecture) · [How a run works](#how-a-run-works-end-to-end) · [The judges](#the-judges) · [The statistics](#the-statistics) · [Results](#results) · [Diagnosis and suggested fixes](#diagnosis) · [Safety for agents that act](#making-any-agents-actions-safe) · [Limitations](#limitations) · [Future plans](#future-plans) · [Plug in your own system](#plug-in-your-own-system) · [Dashboards](#dashboards) · [Project structure](#project-structure)

## Quick start

Python 3.11.

```bash
pip install -r requirements.txt
python tests/run_all.py               # all offline tests (fake judges, no API key, no tokens): what CI runs

# Add to .env:
# GROQ_API_KEY=your_key
# GEMINI_API_KEY=your_key (optional: backup model for suggest_fixes.py's thinking step)
# SLACK_WEBHOOK_URL=your_webhook (optional)
python list_models.py                 # free key check: lists the models your GROQ_API_KEY can use

python experiment_pipeline.py experiments/baseline.yaml --scenarios normal_01 gen_004   # a 2-question run, end to end
python app.py                         # dashboards at localhost:5000
DEMO_MODE=1 python app.py             # the read-only live-demo version, from demo_data/
```

Every command that calls an API first prints an estimate of the calls and asks for confirmation (`--yes` skips it).

## Architecture

```mermaid
flowchart TD
  T["targets.yaml<br/>which system, which judges"] --> B
  A["experiments/*.yaml<br/>one version of the system (extends + settings)"] --> B["run_experiment.py<br/>adapter → system under test"]
  B --> C["judge_run.py<br/>LLM judges in parallel + code checks"]
  C --> D{"compare.py<br/>paired McNemar + Wilcoxon<br/>per-question noise bands"}
  P["promote_baseline.py<br/>the trusted baseline (a person decides)"] --> D
  N["calibrate_noise.py<br/>A/A runs: noise when nothing changes"] --> D
  D --> E["diagnose.py<br/>likely cause per ▼ question"]
  E --> F["suggest_fixes.py --test<br/>fix options, tried in a sandbox"]
  F -. a tested option is a new experiment .-> A
  B & C & D & E & F --> R[("runs/&lt;experiment&gt;_&lt;timestamp&gt;/")]
  R --> S["app.py dashboard<br/>publish.py → read-only site"]
```

- **The framework never imports the system it tests.** The contract is one function: question in, answer (plus optional evidence, steps and token usage) out. A system with clashing dependencies runs in its own Python environment behind a small worker process (`adapters/financial_dd.py` + `adapters/financial_dd_worker.py`).
- **A version of a system is a config file, not a code edit.** One change per experiment file, so every result traces back to one cause.
- **Every step writes into one run folder**, so every number on the dashboard can be traced back to a file.
- **Nothing is ever applied automatically.** Promoting a baseline and accepting a fix are a person's decisions.

*History: the first version (Track 1: `pipeline.py`, `run_suite.py`, `run_judges.py`, `detect_regressions.py`) compared two hard-coded agents with Fisher's exact and Mann-Whitney U tests. Those treat the runs as independent samples; the current design pairs every question with itself, which is more powerful on the same data. Track 1 is kept for reference.*

## How a run works, end to end

One command:

```bash
python experiment_pipeline.py experiments/fdd_exp_01_top_k3.yaml [--scenarios id ...] [--yes] [--alert]
#   run_experiment -> judge_run -> compare -> diagnose; exit 0 ok, 1 DECLINED, 2 a step failed
```

The exit code lets CI block a change that makes the system measurably worse. Or step by step:

```bash
python run_experiment.py experiments/baseline.yaml          # 1. run the scenarios -> runs/baseline_<ts>/
python judge_run.py runs/baseline_<ts>                      # 2. judge every answer
python promote_baseline.py runs/baseline_<ts> --note "..."  # 3. make it the baseline (asks first, never automatic)
python calibrate_noise.py --experiment experiments/baseline.yaml --runs 3   # 4. measure natural wobble (once)
python run_experiment.py experiments/exp_01_weak_prompt.yaml
python judge_run.py runs/exp_01_weak_prompt_<ts>
python compare.py runs/exp_01_weak_prompt_<ts>              # 5. question by question vs the baseline
python diagnose.py runs/exp_01_weak_prompt_<ts> --draft     # 6. why it got worse + a draft next experiment
python suggest_fixes.py runs/exp_01_weak_prompt_<ts>         # 7. suggested fixes per problem (never applied)
python suggest_fixes.py runs/exp_01_weak_prompt_<ts> --test  # 8. test them: affected + healthy questions vs the baseline
```

| Command | Reads | Writes |
|---|---|---|
| `run_experiment.py` | `experiments/*.yaml`, the target's scenarios | `runs/<exp>_<ts>/traces/`, `run_meta.json` |
| `judge_run.py` | the run's traces, the answer key in the scenarios | `judged/`, `summary.json` |
| `promote_baseline.py` | a judged run | `baselines/<target>.json` (+ `baselines/history/`) |
| `calibrate_noise.py --experiment` | an experiment, or `--from-runs` existing runs | `noise/<target>_noise.json` |
| `compare.py` | a judged run + its baseline + noise file | `comparison.json` |
| `diagnose.py` | `comparison.json`, `runs/` | `diagnosis.json`, optional `experiments/draft_*.yaml` |
| `suggest_fixes.py` | the run's traces, `comparison.json`, the system's code (read-only) | `suggestions.json`, `suggestions.md` |
| `experiment_pipeline.py` | an experiment | all of the above for one run + `pipeline.json` |

### 1. A version of the system is a small config file

```yaml
# experiments/fdd_exp_01_top_k3.yaml
name: fdd_exp_01_top_k3
extends: fdd_baseline         # start from the baseline, override only what's below
settings:
  retrieval: {final_top_k: 3}
```

`experiment_config.py` follows the `extends` chain and deep-merges the settings, so anything not mentioned is kept. It refuses unknown keys (with a "did you mean" hint), `extends` loops, and a `name` that differs from the file name, so the experiment file, its parent link and its run folder always mean the same thing. `settings` is passed to the system untouched; the framework never interprets it, so each system uses its own keys.

### 2. Run: every question through the system

`run_experiment.py` asks every scenario through the target's adapter and saves one **trace** per question: the answer, the tool outputs or retrieved passages, the steps (`trajectory`), the tokens per LLM call, latency and any error type. `run_meta.json` records the resolved settings, what changed versus the parent experiment, and the git commit of both the framework and the system under test. It stops cleanly at an API's daily limit, so a run can be resumed.

Tokens are counted even when the system doesn't report them: `adapters/token_meter.py` wraps the LLM client's `create` call. If any call can't be counted, usage is recorded as *not measured*, never a total that is too low.

### 3–6. Judge, compare, diagnose, suggest

Covered below: [The judges](#the-judges), [The statistics](#the-statistics), [Diagnosis](#diagnosis), [Suggested fixes](#suggested-fixes).

`compare.py` also records what changed in the **system itself** between the baseline and the run (its git commit, uncommitted edits, its own config file). If the system's code changed as well as the experiment's settings, it warns that the comparison mixes the two. So the framework works both ways: test a deliberate settings change, or check that new code didn't break anything.

## The judges

Each answer is scored 0–10 by several LLM judges, **each checking one thing**, plus code checks. An answer passes at a final score of 7 or more (`pass_threshold` per target).

| Judge | Question it asks | What it sees |
|---|---|---|
| `correctness_gt` | Does the answer say what the answer key says? | question, answer, answer key |
| `completeness` (v2) | Did it answer every part, or honestly say it can't? | question, answer, tool outputs, answer key |
| `groundedness` | Is every claim backed by what the tools returned? | answer, tool outputs |
| `tool_efficiency` | The right tools, no missing or wasted calls? | the tool calls |
| `context_relevance` | Did the retrieval bring back what's needed? N/A when nothing was retrieved | question, retrieved text |
| `tool_match` (code) | Did it call the tools the answer key lists? Shown, never part of the score | tool calls |

- **Model and settings:** `openai/gpt-oss-120b` via Groq, temperature 0, JSON-mode structured output (`score`, `reason`, `confidence`); invalid replies are retried, never silently accepted (`judges/base.py`, `judges/schema.py`).
- **Parallel:** a LangGraph fan-out runs the judges at the same time (`judge_experiment.py`).
- **Final score:** the confidence-weighted average of the judges that apply. A judge that doesn't apply is recorded N/A and left out, not counted as 0. Two flags for a human: **disagreement** (judges 4+ points apart) and **low confidence** (a judge below 0.5).
- **Judge sets:** `experiment_v2` (the support bot's wording), `generic_v2` (domain-neutral, used for the financial RAG system: no tool judges), `deepeval_v1` (DeepEval metrics, see [below](#using-deepeval-metrics-inside-this-framework)).
- **Scores are only compared like with like.** A judge set has an identity and the answer keys have a fingerprint; `compare.py` refuses to compare runs judged differently. `regrade.py` re-runs only a changed judge on old answers, with no new system calls.

**Why one judge per dimension:** "is every claim supported by this text?" is an easier, more accurate task for a model than "is this good?", and when a score drops you can see which dimension fell. Diagnosis depends on that. The cost is 5 calls per answer instead of 1.

### A judge that rewarded hallucination

The known-bad test exposed a bug in the judges themselves ([write-up](evidence/judge_fix_completeness.md)). `completeness` v1 saw only the question and the answer, so it couldn't tell a made-up, complete-looking answer from an honest "I don't have that":

- it **rewarded invention**: on the weak-prompt run, gen_005 went 4 → 10 and rag_06 1 → 10 while groundedness fell 9 → 1;
- it **punished honesty**: the good agent's correct escalations scored 2 (gen_015) and 1 (rag_06).

`completeness` v2 also sees the tool outputs and the answer key: "I don't know" is complete when the information really wasn't there, and an invented answer isn't. Honest answers now score 10 and invented ones 0; rag_06's invented answer went from a final 8.22 to 3.01, and the known-bad verdict got stronger (Wilcoxon p 0.053 → 0.019). v1 and v2 scores are never compared with each other.

### Do the judges agree with a human?

`label_traces.py` shows each answer **blind** (no judge score or reason on the page) and records a pass/fail plus a one-line critique. `judge_agreement.py` compares those labels with the judges: TPR (of the answers the human failed, how many the judge failed), TNR (of the answers the human passed, how many the judge passed) and Cohen's kappa (agreement beyond chance). Questions are split into fixed dev/test halves by question, so a judge can be fixed on one half and checked on the other. Results: [Results](#results).

## The statistics

`compare.py` decides with **two paired tests**, checked against **per-question noise bands**.

**Paired:** both versions answer the same questions, so each question is compared with itself. That removes the biggest source of variation (some questions are simply harder).

**McNemar (exact), on pass/fail flips.** Let b = questions that went pass → fail and c = fail → pass. If the change did nothing, each flip is a coin toss: p = binomtest(min(b, c), b + c, 0.5), two-sided; no flips → p = 1. With every flip in one direction it needs **at least 6 flips** to reach p < 0.05 (2 × 0.5⁶ = 0.031; 5 flips give 0.0625).

**Wilcoxon signed-rank, on the paired score differences.** Zeros are dropped, and it asks whether the drops outweigh the rises, using how much scores moved, not only whether they crossed the pass mark. It needs at least 6 non-zero differences to be able to reach p < 0.05.

**Why both:** McNemar only sees the pass mark (7.1 → 6.9 is a flip; 9.8 → 7.2 is not); Wilcoxon ignores it (many small drops can be significant with nothing failing).

| Verdict (alpha = 0.05) | When |
|---|---|
| NOT ENOUGH DATA | fewer than 5 paired questions |
| DECLINED | a test shows a significant decline (exit code 1, `--alert` posts to Slack) |
| IMPROVED | significant improvement and no question went ▼ |
| IMPROVED WITH REGRESSIONS | significant improvement, but some questions went ▼ |
| NO REAL DIFFERENCE | nothing significant (any ▼ questions are still listed) |

When the two tests disagree, **the more cautious verdict wins** (DECLINED before NO REAL DIFFERENCE before IMPROVED WITH REGRESSIONS before IMPROVED): for a regression gate, a false all-clear costs more than a false alarm. A crashed answer counts as a fail with score 0; a judge error excludes that pair (it isn't the system's fault). Exit codes: 0 ok, 1 DECLINED, 2 refused (targets, judge sets or answer keys differ).

**Noise bands.** The same configuration run twice (an **A/A** run) still gives different scores. `calibrate_noise.py` measures, per question, the score range across runs where nothing changed: re-running the system and judges (default), re-judging fixed answers only (`--judge-only`, pure judge noise), or from existing runs (`--from-runs`, 0 API calls). A question is marked ▲ or ▼ only if it moved more than its band. Bands are **floored at 0.5** (a few runs underestimate the spread), default to 1.0 for a question without one, and are saved with the configuration fingerprint and judge set, so `compare.py` ignores **stale** bands. The ▲/▼ list is evidence per question, not a hypothesis test; the two paired tests make the overall call.

`stability.py` explains why a noisy question moved between two identical runs: **SYSTEM** (the system found different evidence), **JUDGE** (the same answer scored differently) or **WORDING** (same evidence, reworded answer), plus *borderline* when a small move crossed the pass mark.

## Results

Every row is a **truth test**: a run whose right answer was known in advance, so it checks the framework itself. Numbers come from each run's `comparison.json` and the write-ups in [`evidence/`](evidence/). Each experiment was run once, on Groq's free tier.

| Test | Compared | Questions | Judges | Verdict | Statistics | Takeaway |
|---|---|---|---|---|---|---|
| Smoke | the pipeline end to end | 2 | experiment set | PASS | 2/2 judged, 0 errors, mean 9.61 | the plumbing works |
| Known-bad (support bot) | full prompt vs an 8-word weak prompt | 31 | `experiment_v2` | **DECLINED** | pass 27/31 → 17/31; flips 10 / 0; McNemar p = 0.002; Wilcoxon p = 0.019; ▲4 ▼11 ═16 | catches a real regression, even though tokens fell 26% |
| A/A (support bot) | the same config twice | 31 | `experiment_v2` | NO REAL DIFFERENCE | flips 3 / 0; McNemar p = 0.25; Wilcoxon p = 0.50; pass 87% → 77% | stays quiet when nothing changed, though 3 flips came from noise alone |
| Judge fix | `completeness` v1 vs v2 on the same answers | 31 | v1 vs v2 | fixed | invented answers 10 → 0, honest answers 10; known-bad Wilcoxon 0.053 → 0.019 | the judge rewarded hallucination; fixing it sharpened the verdict |
| A/A (financial RAG) | the same config twice | 29 | `generic_v2` | NO REAL DIFFERENCE | flips 2 / 1; McNemar p = 1.0; Wilcoxon p = 0.37 | noise is real on a second system: fdd_q20 went 9.09 → 4.04 (only 8% of its evidence overlapped) |
| top_k 6 → 3 (financial RAG) | retrieve 3 chunks instead of 6 | 29 | `generic_v2` | NO REAL DIFFERENCE | flips 0 / 0; McNemar p = 1.0; Wilcoxon p = 0.70; ▲2 ▼2 (q11, q23) | 22.8% fewer tokens and 24% faster with no measurable quality loss: a good trade |
| Suggested fix, tested | top_k 5, proposed by `suggest_fixes.py` | 5 | `generic_v2` | works | q23, q11 and 3 healthy questions all scored 10; 18,706 tokens vs 20,942 (top_k 6) and 15,921 (top_k 3) | keeps 45% of the saving with no dip; 5 questions and 1 run, so a hint, not proof |
| Judges vs a human (financial RAG baseline) | 29 blind hand labels vs the judges' pass/fail | 29 | `generic_v2` | low agreement beyond chance | agreement 27/29 (93%); TPR 0/1; TNR 27/28 (96%); **Cohen's kappa −0.04** | see below |

### What the human-agreement result means

The human failed 1 answer (fdd_q18) and the judges failed 1 (fdd_q10): **they disagreed on both**. High raw agreement with kappa near 0 is exactly the trap kappa exists for: when almost everything passes, agreeing on passes says little.

- **fdd_q18** ("why did diluted EPS grow faster than net income?"): the answer named the mechanism (fewer diluted shares) but not the cause the answer key requires (share buybacks). `correctness_gt` caught it (**6/10**), but `completeness` (10) and `groundedness` (10) were averaged in and the final score was **8.38, a pass**. The average hid the correctness failure.
- **fdd_q10** (cybersecurity risks): the human passed it; `correctness_gt` gave 3 for omitting details from the answer key (e.g. encryption and multi-factor authentication). Strict versus lenient grading against the key is a judgement call the judge and the human made differently.

Per judge against the same labels: `correctness_gt` alone catches the human's fail (TPR 1/1) but fails 4 answers the human passed (TNR 24/28, kappa 0.29); the other judges almost never fail anything. **Caveats:** one human fail means TPR rests on a single example, and any judge change tuned on these 29 has to be confirmed on new questions.

### Prepared, not run yet

- **Truth test 4, a planted bug** (the refund window checks 10 days instead of 30, on 14 questions: 8 that should flip, 6 controls; [plan](evidence/test4_test5_plan.md)). About 100k tokens.
- **Truth test 5, paraphrases** (embedding search vs substring search on questions that avoid the FAQ's words). Needs `fastembed` installed.

## Diagnosis

`diagnose.py runs/<run>` explains every ▼ question with the most likely cause, its evidence (the judge deltas) and a suggested next experiment, checking in this order:

| Signal | Cause |
|---|---|
| rate_limit / timeout error | INFRA: not system quality, re-run |
| auth error | CONFIG: check the key / model |
| loop_limit error | TOOLS/PROMPT: stuck calling tools |
| context_relevance dropped | RAG: retrieval fetched the wrong information |
| context fine, correctness_gt / groundedness (or completeness) dropped, and the experiment changed retrieval | RAG (the change being tested): a needed passage may be missing. context_relevance only checks that what was found is relevant; it can't see what wasn't found |
| ... and the experiment changed the model (model, temperature, effort) | MODEL (the change being tested) |
| ... and the experiment changed any other setting (e.g. `self_healing.max_attempts`) | SETTING (the change being tested): that setting triggered the drop. A trigger, not a verdict: if it's a good trade, keep it and fix the loss another way |
| context fine, correctness_gt / groundedness dropped (no retrieval or model change) | PROMPT: had the information, used it badly |
| tool_efficiency / tool_match dropped | TOOL DESCRIPTIONS |
| completeness dropped | PROMPT: missed part of the question |
| judges disagreed / low confidence | MEASUREMENT UNSURE: check by hand |
| several judges dropped about equally | UNCLEAR: lists them |

Errors are checked first because a rate-limited answer scores terribly, and blaming the prompt for an API outage sends the owner the wrong way. Thresholds are constants at the top of the file. `--draft` writes `experiments/draft_<cause>_<timestamp>.yaml` extending the run's experiment with a TODO on the setting to change; it is never run automatically. Diagnosis also scans `runs/`: a scenario that failed under 3 or more different prompt settings is flagged as a **fine-tuning candidate** (prompting isn't fixing it).

The rules see symptoms, not always root causes: on the known-bad run, gen_004 is labelled RAG, but the search worked; the weak agent simply stopped searching after two tries. The dashboard says so next to the label.

## Suggested fixes

`diagnose.py` says *what kind* of problem a question has; `suggest_fixes.py runs/<run>` goes one step further: *what to change, where, and why*. It never edits, runs or applies anything. The owner reads the suggestion and decides (the framework tracks and suggests; it doesn't judge what a system should do).

- **Problems it looks at** (from the run's own files, `--list` shows them for 0 calls): crashes; LLM or tool calls inside an answer that failed (grouped: the same failure in 5 questions is one problem); and drops `diagnose.py` explained with a fixable cause (PROMPT, RAG, MODEL, SETTING, TOOL DESCRIPTIONS, TOOLS/PROMPT, SAFETY, AGENT CRASH). INFRA, CONFIG, MEASUREMENT UNSURE and UNCLEAR are listed as skipped, with the reason. A drop on a question that also moved in an A/A test is marked **maybe noise**, and the model is told to say so.
- **The big picture first**: each problem carries the run's overall result (verdict over all questions, what changed, tokens and time). If the change was a **good trade** (quality held up and it saved tokens or time), the model must propose a `keep_gain` option: keep the change and fix the few questions that dipped, rather than undo it.
- **How**: for each problem one fixed model (temperature 0, the framework's key) gets the evidence (both answers, the answer key, the judge reasons, the steps, the config change, and what the baseline found that the run didn't) and three read-only tools: `list_files`, `read_file`, `search_code`. Its instructions fit the evidence: when the system reported passages, it first checks whether a passage only the baseline found holds a fact the answer key needs; otherwise it compares the two runs' steps, finds where they first differ, and looks up what the changed setting controls in the code. It ends with `submit_suggestion`: what's wrong in plain words, evidence with `file:line`, and **1-3 options of different kinds** (`undo`: go back to what worked; `keep_gain`: keep what the change was for, e.g. fewer tokens, and fix the loss; `root_cause`), each with its change (a unified-diff patch, a prompt change or a setting), its expected effect on quality *and* cost, and its confidence. When the cause is the change being tested, an `undo` and a `keep_gain` option are required: a submission without them is sent back once. Questions that dropped for the same cause are listed to the model (`same_cause_elsewhere`) and as patterns in the report, so one fix can cover them all.
- **Its answer is checked, for free**: anything it puts in quotes must appear in the evidence or in a file it read, and a quote it says a passage or document *contains* must be in what the system actually found (otherwise flagged, e.g. a phrase that only appears in the answer key). Confidence is capped: `low` if the question also moved in an A/A test, at most `medium` if the drop passed its noise band by less than the band itself, with the reason shown.
- **What it can read**: the framework's folder and the system's own code (`source_dirs` in `targets.yaml`, or the target module's `source_dirs()`). Never `.env` files, keys, virtual environments, `.git`, `runs/` or data files; anything that looks like an API key is redacted. Parts of that code are sent to the model's provider, and the command names the folders before asking.
- **Checked, not applied**: every patch is matched against the current files (*fits* / *doesn't fit*, with the reason).
- **Tested before it's recommended** (`--test`): each option is run on the questions it should fix plus a few **healthy** questions (unchanged in the tested run, not jumpy in the A/A test; the same kind of question first), judged, and compared with the baseline. A setting option becomes `experiments/trial_<...>.yaml` (extends the tested experiment, so it's reproducible); a code option runs on a temporary **copy** of the system with the patch applied (the target's adapter must support `ARF_SOURCE_OVERRIDE`; the financial RAG worker refuses to start if it isn't really running the copy), and the copy is deleted afterwards. Results per question are read against the noise bands: *works* (all fixed, nothing broke) / *partly* / *breaks something* / *doesn't fix it*, plus how much of the token saving it keeps. The recommendation is the option the tests support (a `keep_gain` that works beats `undo` after a good trade); nothing is recommended if none works. A test uses the system's own model and the target's judges, never switched, so it differs from the baseline in the option only.
- **Models for the thinking step**: Groq first, then Gemini (`GEMINI_API_KEY` in `.env`) when Groq's daily quota is used up; each suggestion records which model wrote it. Only this step switches: the ideas are then tested the same way whichever model had them.
- **Budgets and speed**: `--max` problems per call (default 5), `--max-steps` model calls (default 8) and `--max-tokens` (default 30,000) per problem; near the end only `submit_suggestion` is offered, so the model submits what it has. Only the last 3 tool results stay in full, and results are saved after each problem, so a stop or a daily limit loses nothing and the same command continues.
- Rules the model is given: cite what it read; the smallest change; never change the tests, judges, answer keys or scoring to make results look better.

## Making any agent's actions safe

Reading tools are harmless if they run twice. Tools that ACT (send an email, refund, pay, delete) are not: agents re-run graphs after API errors, models call the same tool twice, users double-click. Two reusable guards, for any plain function or LangChain tool, nothing tool-specific:

- **`@idempotent`** (`idempotent.py`): acts at most once per request. Key = sha256(tool name + normalized arguments + request id). The key is claimed in SQLite (an INSERT) before acting, so even simultaneous callers can't both act; a repeat gets the stored result. Without a request id the call is refused: "once ever" is almost never what you want, and guessing silently is worse.
- **`requires_approval` / `safe_action`** (`approval.py`): ask an approver before acting. `safe_action` = approval + idempotency in the only safe order:
  1. already done for this request? return the stored result (nobody is asked twice)
  2. ask the approver; a reject is passed to the model ("not approved ... Nothing was done") and NOT stored
  3. claim the key, act once, store the result

```python
from approval import safe_action
refund = safe_action(issue_refund_tool, approver="dashboard",          # or "cli", "deny", a function, "langgraph"
                     describe=lambda a: f"Refund order {a['order_id']}")
```

| approver | how it decides |
|---|---|
| `deny` (default) | always no: an unattended run never acts |
| `cli` | asks on the terminal; only `y` / `yes` approves |
| `dashboard` | shows it on `/approvals` (Approve / Reject); no decision within the timeout = reject. Deciding needs `APPROVALS_TOKEN` (header `X-Approval-Token`) or a request from the same machine |
| a function | `fn(request) -> bool` or `Decision`: a chat bot, a policy check |
| `langgraph` | pauses a LangGraph run at a checkpoint (`interrupt`); `run_with_approvals(app, input, approver, config)` asks the approver and resumes |

Anything unclear fails closed: an approver that raises or answers "maybe" is a reject. Every decision is logged (`approval_log`), including replays that needed none. The request id comes from `request_context(...)`; `run_experiment.py` sets one per scenario, and inside LangGraph the run's `request_id` / `thread_id` is used.

**LangGraph detail that matters:** LangGraph hands resume values to `interrupt()` by position within a step, and an action that is already done no longer interrupts, so positions shift: in testing, a rejected refund received another action's approval and was executed. Fixed: every decision carries its action's key, is filed by key, and each action looks up its own; resume values without a key are refused. Stress-tested on all 8 approve/reject patterns of 3 parallel actions.

**Declare and check them per target:**
```yaml
my_target:
  tools: my_module:get_tools
  action_tools:
    - name: send_email
      test_args: {to: "test@example.com", body: "hi"}
  actions_sandbox: my_module:sandbox     # fn(tmpdir) -> restore(): side effects go to a temp folder during checks
```
```
python check_actions.py my_target       # no LLM: protected, blocked by deny, reject = nothing, approve = once,
                                        # retry = still once, new request = again, 5 concurrent = once, LangGraph
```

**Bad inputs.** `validated_tool.py` checks a tool's arguments against Pydantic rules (e.g. `days_since_purchase >= 0`) and turns bad input into a readable error the model can recover from; it never raises, and what the model is told about the tool stays unchanged. `fuzz_tools.py <target>` calls every tool with bad inputs generated from each argument's type (no LLM) and classifies each call as CRASH (fails the check), CLEAN (returned an error) or ACCEPTED (a warning: whether 0 is a valid amount is a business question). `fuzz_tools.py` never calls an action tool: junk input must not trigger a real action.

**First user: the support bot.** `experiments/exp_09_actions.yaml` (`actions: enabled`, one change from the baseline) adds `issue_refund(order_id)` from `support_actions.py`: it refuses orders older than 30 days and writes to its own `refunds.db` ledger, never to `store.db`. Its approver is the `approver` setting (`deny` by default, `cli` or `dashboard`). The baseline has no action tool and is unchanged. `python check_actions.py configurable` passes every check. Limits: a LangGraph pause lasts while the process runs (MemorySaver; install `langgraph-checkpoint-sqlite` to survive restarts), and an action interrupted by a crash stays "in progress" and is refused until cleared by hand.

## Limitations

- **Judge–human agreement is low beyond chance** (kappa −0.04 on 29 labels, above). With one human fail, TPR rests on a single example: more labels, and harder questions that actually fail, are needed before the judges can be called validated.
- **The judge is the same model as the systems it grades** (`gpt-oss-120b`). LLM judges are known to favour their own model's outputs (self-preference bias); a judge from another model family has not been compared yet.
- **Averaging can hide a critical failure.** fdd_q18 failed correctness (6/10) and still passed overall (8.38). A gate (fail if correctness fails, whatever the average) is the obvious fix; it has to be tested on new questions, not tuned on these 29.
- **0–10 scores with a pass mark of 7** are a convention, not a calibrated scale. Binary pass/fail per criterion with a written reason is easier to validate against humans. LLM-stated confidence, used for weighting, isn't calibrated either.
- **Small test sets: only large effects are detectable.** 31 and 29 questions; McNemar needs at least 6 one-way flips, so a change that touches 5 questions can't be called significant on its own. The ▲/▼ list is the evidence there.
- **Noise bands come from 2 runs**, which underestimates the spread (hence the 0.5 floor). 3–5 A/A runs would make every ▼ more trustworthy.
- **One run per experiment**, because of API rate limits (Groq's free tier allows about 200k tokens a day). The paired tests and noise bands exist because a single run is noisy.
- **Diagnosis rules see symptoms, not always root causes** (gen_004 above).
- **Judge identity.** A judge set is identified by its judges' names, versions and model; editing a judge's prompt text without a new version does not change that identity, so re-judge the baseline after such edits.
- **Cost covers the system under test only.** Judge tokens are not counted in the estimated cost.
- **Toy backend for the support bot.** Its data (orders, FAQs) is a small seeded SQLite database: intentional, since the framework is what's being demonstrated. The second system is real code, tested unchanged.

## Future plans

In rough order:

1. **Validate the judges properly.** More blind labels, including questions built to fail; a correctness gate tested on the held-out half; a second judge from a different model family scored against the same labels, to measure self-preference.
2. **Error bars and power.** Report a confidence interval with every result, and a power analysis that says the smallest drop each test set can detect (following Miller, *Adding Error Bars to Evals*, 2024). Correct the judges' pass rate with their measured TPR/TNR and report it with an interval.
3. **Bigger, harder test sets.** More questions per system, paraphrases (truth test 5), adversarial questions (`scenarios_adversarial/` + `judges/safety.py`, built, not yet run), and the planted-bug truth test 4.
4. **Code graders for non-text outputs.** A numeric or exact-match grader for systems whose answers are numbers or labels, where an LLM judge only adds noise.
5. **Reliability over repeated tries.** Plug in a tool-using benchmark (τ-bench) and measure pass^k: does the agent succeed on *all* of k attempts, not just once? Tag failures (wrong tool, wrong argument, gave up, policy violation) and compare one-change experiments with paired tests.
6. **Fine-tuning, measured on this framework.** A small open model fine-tuned (LoRA) on synthetic data, compared with its base model on the same questions, with noise bands and paired tests, so the result says whether fine-tuning helped, not just that it ran.
7. **A paper-style write-up** of the method (paired tests, A/A noise, judge validation, tested fix suggestions) and its results.

## Plug in your own system

Anything that turns an input into an output can be plugged in: a chatbot, a RAG pipeline, a summarizer, a classifier, an agent with or without tools. `examples/summarizer/` is a complete example that needed **zero framework edits** (`tests/test_summarizer_example.py` checks that from git).

1. **Expose one function** that takes the question and your settings:
   ```python
   # my_rag/entry.py
   def answer(question: str, settings: dict) -> dict:
       ...
       return {"answer": text,                                # required
               "tools_used": [...], "tool_outputs": [...],    # optional: retrieved chunks etc.
               "error": None, "error_type": None,             # optional: "rate_limit", "timeout", ...
               "usage": {"input_tokens": n, "output_tokens": m, "total_tokens": n + m},  # optional
               "llm_calls": [{"label": ..., "model": ..., "total_tokens": ..., "seconds": ...}],  # optional
               "trajectory": [{"type": "tool", "name": ..., "args": {...}, "output": ...}, ...],  # optional: steps for
                                                    # the step timeline + step_checks.py (see trajectory.py)
               "messages": [...]}                             # optional: full chat, for fine-tune export
   ```
   A plain string return also works (answer only).
2. **Register it** in `targets.yaml`. The summarizer's real entry (`tests/test_readme.py` checks it matches the file):
   ```yaml
   summarizer:
     module: examples.summarizer.summarizer
     function: summarize
     description: "summarises a short news article in at most two sentences"
     judge_set: generic_v1                                  # domain-neutral judge wording
     judges: [correctness_gt, completeness, groundedness]   # no tools: tool judges are N/A
     pass_threshold: 7
     scenarios: examples/summarizer/scenarios
   ```
   A system that takes settings (say a financial-filings RAG pipeline) needs only three keys to start:
   ```yaml
   financial_dd:
     module: my_rag.entry
     function: answer
     accepts_settings: true     # the harness calls answer(question, settings=...)
   ```
3. **Optional: fail fast on bad settings.** Define `validate_settings(settings)` in the same module; `run_experiment.py` calls it before any API call.
4. **Describe versions as experiments.** `settings` is passed through untouched, so use whatever keys your system needs:
   ```yaml
   # experiments/my_rag_baseline.yaml
   name: my_rag_baseline
   target: financial_dd
   settings: {}
   ```
   ```yaml
   # experiments/my_rag_bigger_chunks.yaml
   name: my_rag_bigger_chunks
   extends: my_rag_baseline
   settings: {retrieval: {chunk_size: 1024}}
   ```
5. **Write scenarios**: one YAML file per test with `id`, `question` and `expected_answer` (what a correct output must contain, and what it must not claim), optionally `expected_tools`.
6. **Check, then run**:
   ```
   python check_target.py financial_dd                # conformance checks, no API calls (--call: one test call)
   python experiment_pipeline.py experiments/my_rag_baseline.yaml
   python promote_baseline.py runs/<that run>         # once; every later run is compared with it
   ```

If your system reports `tool_outputs`, the context_relevance judge scores your retrieval. If it reports `usage` and you add a `pricing.yaml`, you get cost per run.

**No usage in your system's output? Meter it.** `adapters/token_meter.py` (standard library only, so it also works inside your system's own environment) counts the tokens of every `groq`, `openai` (chat + Responses, so also OpenAI-compatible servers such as vLLM, Ollama, Together) and `anthropic` call made inside a block:
```python
import token_meter
with token_meter.measure() as meter:
    text = my_rag(question)
return {"answer": text, "usage": meter.usage()}
```
`meter.usage()` is `None` (not measured) when a call came back without usage (e.g. `stream=True`) or no call was seen, never a number that is too low. Other libraries and raw HTTP calls are not seen. You only need this when your system runs in its own process (like `adapters/financial_dd_worker.py`). `run_experiment.py` already runs every target call inside a meter: if your system reports no `usage`, the meter's count is used (`usage_source: meter` in the trace), and every trace gets `llm_calls`, one entry per LLM call with its label, model, tokens and seconds.

**Per-target settings in `targets.yaml`** (all optional; left out = the behaviour of the support bot):

| key | what it does | default |
|---|---|---|
| `description` | one line about the system; given to the judges (generic sets, safety), the `scope` addon and `generate_adversarial.py` | none |
| `judge_set` | judge wording: `generic_v2` (domain-neutral, for most systems; `generic_v1` = its earlier completeness wording), `experiment_v2` (the support-bot wording) or `deepeval_v1` (DeepEval metrics, separate environment) | `experiment_v2` |
| `judges` | which judges apply; the others are recorded N/A and left out of final_score | all of the set |
| `pass_threshold` | final_score at or above this counts as a pass | 7 |
| `scenarios` | the target's own scenario folder (its main suite, baseline `baselines/<target>.json`) | `scenarios/` |
| `non_retrieval_tools` | tools whose output is not retrieved information (ignored by context_relevance) | none |
| `tools` | `module:function` returning the tools, opts in to `fuzz_tools.py` | not fuzzed |
| `action_tools` | tools that act: must be `approval.safe_action`, checked by `check_actions.py`, never fuzzed | none |
| `max_steps` | `step_checks.py`: more LLM turns or tool calls per answer than this is a finding | 8 |
| `max_seconds` | time limit per question, set by the system's owner: past it the question is recorded as `error_type: timeout` and the run moves on. If the target's module has `cancel()` it is called to stop the work (`adapters/financial_dd.py` kills its worker); otherwise the call may finish unseen in the background | no limit |
| `title` | a short name for the guided tour page (`/tour`); never shown to the judges | the target's name |
| `about` | a plain description of the system for visitors on the tour page; never shown to the judges | its `description` |
| `tour_question` | the question the tour shows up close (steps, judges, reasons) | the one that wobbled most between identical runs |
| `source_dirs` | folders with the system's own code, for `suggest_fixes.py` (read-only; `$VARS` expanded) | the target module's `source_dirs()`, else none |
| `actions_sandbox` | `module:function(tmpdir)` that points side effects at a temp folder during `check_actions.py` | none |

`python check_target.py <target>` checks all of this before you spend a token.

**Sample-agent only.** These files belong to the demo support bot and are support-specific on purpose; your system does not need them: `test_agent.py`, `agent_v2_weak.py`, `agent_configurable.py` (with `prompts/`, `docstrings/`, `scenarios/`), `store.py`, `retrieval.py`, `support_actions.py`, `generate.py`, `export_finetune.py`, and the Track 1 scripts (`pipeline.py`, `run_suite.py`, `run_judges.py`, `detect_regressions.py`).

## The test questions

- **Support bot** (`scenarios/`, 31 questions, each with an answer key and expected tools): 15 written by an LLM (`generate.py`, so the suite isn't only the builder's own questions), 6 policy questions that need the FAQ search, 5 hand-written tricky cases, 5 everyday questions. Some ask about things the store has no data on, where the right answer is "I don't know" or escalating to a human.
- **Financial RAG** (`scenarios_fdd/`, 29 questions): converted once from that system's own eval set (`adapters/convert_fdd_eval.py`), so it is graded against its owner's answer keys, not the framework builder's.
- **Summarizer** (`examples/summarizer/scenarios/`, 3 questions): proves the plug-in contract is minimal.

The support bot's settings: `model`, `temperature`, `prompt` (a text file), `docstrings` (tool descriptions), `recursion_limit`, and `retrieval: {method: substring | bm25 | embeddings, top_k, min_score}` (`retrieval.py`; embeddings need `pip install -r requirements-rag.txt`). `experiments/baseline.yaml` is provably identical to the original strong agent (`python tests/test_prompt_equivalence.py`).

## Using DeepEval metrics inside this framework

[DeepEval](https://github.com/confident-ai/deepeval) metrics can be used as judges through the judge set `deepeval_v1`: **`de_faithfulness`** (DeepEval's FaithfulnessMetric: are the answer's claims supported by the retrieved context, i.e. the tool outputs? N/A without tool outputs) and **`de_answer_relevancy`** (AnswerRelevancyMetric: do the answer's statements address the question?). They run on Groq through DeepEval's custom-model interface (`GroqModel` in `deepeval_worker.py`), with the same groq client and rate limiter as everything else, at temperature 0.

**DeepEval lives in its own environment.** It pulls in 22 packages and would downgrade click, rich and tabulate, so it is never installed into the main Python. The framework talks to `deepeval_worker.py` in that environment over stdin/stdout (`judges/deepeval_bridge.py`). One-time setup (about 170 MB):
```
python -m venv .venv-deepeval
.venv-deepeval/Scripts/python -m pip install -r requirements-deepeval.txt
```
(`.venv-deepeval/bin/python` on Linux/macOS, or point `DEEPEVAL_PYTHON` at any Python that has it.) Telemetry is off: the worker sets `DEEPEVAL_TELEMETRY_OPT_OUT=1` and keeps DeepEval's local state inside `.venv-deepeval/`; `tests/deepeval_env/check_deepeval_env.py` runs the real metrics with all network access blocked and checks that nothing connects.

DeepEval scores 0-1 and gives no confidence: scores are scaled to 0-10 and weighted with a fixed confidence (0.8) in `final_score`. A run judged with `deepeval_v1` is only compared with a baseline judged the same way. Its metrics make about 7 calls per answer, against 5 for `experiment_v2`.

## Fine-tuning data

`python export_finetune.py [--dry-run] [--yes]` turns clearly good answers into chat-format training data (`finetune/train_<ts>.jsonl`, with tool calls and tool schemas). Only scenarios marked `split: train` are ever exported (missing = test), and only answers with final_score ≥ 9, no errors, no judge disagreement or low confidence, judged against the current answer key. Test scenarios are refused: they are the exam `compare.py` grades, and training on them would let the model memorise the answers. A review file (`finetune/review_<ts>.md`) is always written first; the JSONL only after you confirm.

## CI

- **`tests.yml`**: every push and PR, any branch: installs `requirements.txt` and runs `python tests/run_all.py` (all offline tests: fake judges and fake targets, no API key, no tokens). Pull requests are merged only after it passes.
- **`regression-check.yml`** (Track 1): runs `pipeline.py` on pushes to master, PRs, nightly and on demand; fails on a significant strong-vs-weak regression.
- **`experiment-check.yml`**: on PRs that touch prompts, docstrings, experiments, scenarios, baselines, the agent, judges or retrieval, runs `experiment_pipeline.py` on `experiments/baseline.yaml` and compares it with the committed `baselines/<target>.json`. Fails if DECLINED; writes the report to the job summary and uploads `comparison.json` as an artifact. Without a `GROQ_API_KEY` secret (e.g. PRs from forks) it skips with a notice. The repo variable `EXPERIMENT_CI_SCENARIOS` sets the call budget (space-separated scenario ids, or `all`; the default is 10 scenarios).

## Dashboards

`python app.py`, then open localhost:5000. A top nav links every page:

- **`/` Overview**: a guided, scrollable story for a first-time visitor, told with real recorded runs (`story.py`): the agent and one real conversation step by step; the 31 test questions with answer keys; how an answer is scored and two versions compared; the change tested, prompt v1 vs weak side by side; the result (DECLINED, pass rate, flips, p-values in plain words, tokens); gen_004 up close, with every judge's score and written reason; the diagnosis per ▼ question, with an honest note where the label is a symptom; why to trust it (A/A, judge noise, the judge fix). Dotted terms have plain-English tooltips. Below the story: the truth-test table and the latest verdict per experiment. Every number is read from the run files (`overview.py`); nothing is typed into the page.
- **`/tour` Guided tour**: `/tour/<target>` tells one system's evaluation as 8 steps for a visitor. Nothing in it is written for a particular system: what it says about the system comes from the target's `title` / `about` / `tour_question` in `targets.yaml`, and everything else from its run files.
- **`/experiments`**: every run with its pass rate, score, tokens, cost and verdict; a quality-vs-cost scatter; click a run for its ▲/▼/═ comparison, diagnosis, suggested fixes and step timelines (`/runs/<run>/<scenario>`).
  - **Ask box**: plain-language answers (citing scenario ids and scores) to questions like *"Why did exp_01 decline?"*. The server builds the context from the run files (`ask_context.py`); the browser sends only the question. Rate-limited per IP (10/minute).
- **`/evidence`**: the write-ups in `evidence/*.md`, one page each.
- **`/systems`**: every target in `targets.yaml` with its description, judge set and judges, scenario count, pass threshold and baseline.
- **`/approvals`**: actions waiting for a human.
- **`/track1`**: the original strong-vs-weak investigator (not in the live demo).

## Live demo

A read-only copy of the dashboard runs with `DEMO_MODE=1`: [live demo](https://agent-reliability-framework.onrender.com).

- It reads only `demo_data/`, a committed snapshot of real runs (both systems' truth tests, the summarizer run), baselines, noise bands, evidence and the config files those runs used. To update the live site after new runs: `python publish.py` refreshes the snapshot, shows what changed, and (after you say yes) commits only `demo_data/` and pushes; on master, Render redeploys. The site can't run evaluations itself: the systems under test, the API keys and hours-long runs stay on the owner's machine.
- The Ask box serves only recorded answers to its suggestion cards (`demo_data/ask_cache.json`); any other question gets a "read-only demo" message, so no LLM is ever called and no key is configured on the server.
- Approval decisions are disabled; every page shows a read-only banner.
- No LLM client, LangChain or SciPy is imported in demo mode: about **45 MB per worker** (`python tests/measure_demo_memory.py`), well inside Render's free 512 MB.

**Deploy on Render** (Web Service, from this repo):

| setting | value |
|---|---|
| Runtime | Python 3 |
| Build command | `pip install -r requirements-demo.txt` |
| Start command | `gunicorn app:app` |
| Environment | `DEMO_MODE=1`, `TRUST_PROXY=1`, `PYTHON_VERSION=3.11.9` (no `GROQ_API_KEY`) |
| Health check path | `/` |

## Tech stack

**Core:** Python, LangGraph, LangChain, Groq API (structured LLM outputs), Gemini (fallback for the fix suggester's thinking step)
**Data:** SQLite (the support bot's backend, the action store), Pydantic (schema validation)
**Retrieval:** BM25 (in-house), fastembed + bge-small-en-v1.5 (optional, ONNX)
**Statistics:** SciPy (McNemar exact via the binomial test, Wilcoxon signed-rank; Fisher's exact and Mann-Whitney U in Track 1)
**Web:** Flask, vanilla HTML/CSS/JS, gunicorn on Render
**Automation:** GitHub Actions, Slack webhooks

## Project structure

```
targets.yaml / target_config.py     which systems can be tested, and how (validated on load)
experiments/*.yaml                  versions of a system as settings (extends)
experiment_config.py                loads experiments, resolves extends, "what changed"
adapters/                           the financial RAG adapter + worker (its own environment), the token meter, steps
run_experiment.py                   runs one experiment -> runs/<exp>_<ts>/
judges/                             LLM judges + code checks (tool_match, safety, DeepEval bridge)
judge_experiment.py / judge_sets.py the judge sets and their identities
judge_run.py / regrade.py           judges one run + summary.json; re-runs only a changed judge
promote_baseline.py                 promotes a judged run to baselines/<target>.json
calibrate_noise.py / stability.py   noise bands from A/A runs; why a question is unstable
compare.py                          paired comparison vs the baseline (McNemar + Wilcoxon)
diagnose.py                         likely cause per regression, fine-tune signal, drafts
suggest_fixes.py / suggest/         suggested fixes per problem: read-only agent, claim checks, sandbox trials
experiment_pipeline.py              run -> judge -> compare -> diagnose in one command
label_traces.py / judge_agreement.py   blind human labels; judge-human agreement (TPR, TNR, kappa)
labels/                             the human labels and the agreement report
idempotent.py / approval.py         at-most-once actions; human approval (safe_action)
check_actions.py / fuzz_tools.py / validated_tool.py   action-safety checks; bad-input fuzzing; argument validation
app.py / templates/                 dashboards
overview.py / story.py / tour.py / ask_context.py   the pages' data (no LLM imports)
make_demo_data.py / publish.py / demo_data/   the read-only snapshot for the live site
evidence/                           write-ups of every truth test
check_target.py                     conformance checks for a plugged-in system, before any API call
test_agent.py / agent_configurable.py / store.py / retrieval.py   the demo support bot
pipeline.py / run_suite.py / run_judges.py / detect_regressions.py   Track 1 (history)
tests/                              offline tests (python tests/test_<name>.py; all: python tests/run_all.py)
.github/workflows/                  CI
```
