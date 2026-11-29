# Agent Reliability & Regression Testing Framework

**[Live demo](https://agent-reliability-framework.onrender.com)**: a read-only dashboard of real recorded runs (free hosting, so the first load can take about a minute).

A framework that answers one question: **did my AI agent get worse after I changed something?** And, for any system you plug in, *what* a specific change did and *why*.

When you tweak a prompt, swap a model, or change a tool, an LLM-powered feature can silently get worse in ways that are easy to miss just by eyeballing a few outputs. This framework automates the check run a fixed set of test questions through two versions of an agent, score every answer with an ensemble of LLM judges, and use real statistics (not vibes) to say whether one version is genuinely worse.

## The headline finding

While building the evaluation itself, the framework caught a bug in its own judges: when the agent honestly said *"I don't know, let me get a human"* to a question it had no data for, the judges scored it **1.3/10**. When the agent confidently invented a plausible-sounding but false answer to the same kind of question, the judges scored it **9.3/10**.

The judges were rewarding hallucination over honesty. A dedicated **groundedness judge** was added specifically to catch this checking not just "is the answer plausible" but "is the answer actually supported by what the agent's tools returned."

## Plug in your system in 4 steps

The support bot in this repo is only the first system tested here. Anything that turns an input into an output can be
plugged in: a chatbot, a RAG pipeline, a summarizer, a classifier, an agent with or without tools.
`examples/summarizer/` is a complete example that needed **zero framework edits** (`tests/test_summarizer_example.py`
checks that from git).

1. **Expose one function**: `answer(question) -> str`, or a dict with `"answer"` and optionally `"tools_used"`,
   `"tool_outputs"`, `"usage"`. Give it a `settings=` parameter if experiments should vary it.
2. **Add it to `targets.yaml`** (copy the `summarizer` entry):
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
3. **Write scenarios**: one YAML file per test with `id`, `question` and `expected_answer` (what a correct output
   must contain, and what it must not claim).
4. **Check, then run**:
   ```
   python check_target.py summarizer               # conformance checks, no API calls (--call: one test call)
   python experiment_pipeline.py examples/summarizer/summarizer_baseline.yaml
   python promote_baseline.py runs/<that run>      # once; every later run is compared with it
   ```

## Architecture: two tracks

```
                       targets.yaml   (what to test: module + function [+ accepts_settings])
                             │
        ┌────────────────────┴─────────────────────┐
  TRACK 1: demo regression gate              TRACK 2: experiments (any system)
  two fixed agents: strong vs weak            experiments/<name>.yaml  (extends + settings)

  pipeline.py                                 experiment_pipeline.py
   run_suite.py   → traces/                    run_experiment.py  → runs/<exp>_<ts>/traces
   run_judges.py  (4 classic judges)           judge_run.py       (5 judges + tool_match, answer key)
   detect_regressions.py                       compare.py         vs baselines/<target>.json
     Fisher + Mann-Whitney, strong vs weak       McNemar + Wilcoxon, per-question noise bands
                                               diagnose.py        cause + next experiment (--draft)
                                               promote_baseline.py   (you decide, never automatic)
                                               export_finetune.py    (train split only)
  CI: regression-check.yml                    CI: experiment-check.yml  (PRs, call budget)
  dashboard: /                                dashboard: /experiments
```

**Track 1** is the original demo: two hard-coded agents, one deliberately degraded, and a statistical gate that proves the regression is caught. **Track 2** is the general tool: describe any version of any system as settings, run it, compare it question by question against a promoted baseline, and get a diagnosis of what went wrong.

## How it works (Track 1)

```
scenarios/*.yaml  →  agent under test  →  traces/*.json
                                              ↓
                            4 LLM judges (parallel, LangGraph)
                     correctness · tool-efficiency · completeness · groundedness
                                              ↓
                                    confidence-weighted score
                                              ↓
                          Fisher's exact test (strong vs weak pass rates)
                                              ↓
                    significant regression? → Slack alert + CI failure
```

1. **Scenarios**: a fixed set of test questions (some hand-written, some LLM-generated) run against both a baseline ("strong") and a modified ("weak") version of the agent
2. **Judges**: 4 LLM judges score every answer in parallel, each returning a score, a reason, and a confidence level
3. **Statistics**: scores are combined into a confidence-weighted average; Fisher's exact test compares pass rates between the two versions to determine if a difference is statistically real or just noise
4. **Automation**: the full pipeline runs in CI on every push, posts a Slack alert if a real regression is detected, and fails the build

## The experiment workflow (Track 2)

One command runs the whole loop:

```bash
python experiment_pipeline.py experiments/exp_05_embeddings.yaml [--scenarios id ...] [--yes] [--alert]
#   run_experiment -> judge_run -> compare -> diagnose; exit 0 ok, 1 DECLINED, 2 a step failed
```

Or step by step:

```bash
python run_experiment.py experiments/baseline.yaml          # 1. run the scenarios -> runs/baseline_<ts>/
python judge_run.py runs/baseline_<ts>                      # 2. judge every answer
python promote_baseline.py runs/baseline_<ts> --note "..."  # 3. make it the baseline (asks first, never automatic)
python calibrate_noise.py --experiment experiments/baseline.yaml --runs 3   # 4. measure natural wobble (once)
python run_experiment.py experiments/exp_01_weak_prompt.yaml
python judge_run.py runs/exp_01_weak_prompt_<ts>
python compare.py runs/exp_01_weak_prompt_<ts>              # 5. question-by-question vs the baseline
python diagnose.py runs/exp_01_weak_prompt_<ts> --draft     # 6. why it got worse + a draft next experiment
python suggest_fixes.py runs/exp_01_weak_prompt_<ts>         # 7. suggested fixes per problem (never applied)
python suggest_fixes.py runs/exp_01_weak_prompt_<ts> --test  # 8. test them: affected + healthy questions vs the baseline
```

| Command | Reads | Writes |
|---|---|---|
| `run_experiment.py` | `experiments/*.yaml`, `scenarios/` | `runs/<exp>_<ts>/traces/`, `run_meta.json` |
| `judge_run.py` | the run's traces, the answer key in `scenarios/` | `judged/`, `summary.json` |
| `promote_baseline.py` | a judged run | `baselines/<target>.json` (+ `baselines/history/`) |
| `calibrate_noise.py --experiment` | an experiment | `noise/<target>_noise.json` |
| `compare.py` | a judged run + its baseline + noise file | `comparison.json` |
| `diagnose.py` | `comparison.json`, `runs/` | `diagnosis.json`, optional `experiments/draft_*.yaml` |
| `suggest_fixes.py` | the run's traces, `comparison.json`, the system's code (read-only) | `suggestions.json`, `suggestions.md` |
| `experiment_pipeline.py` | an experiment | all of the above for one run + `pipeline.json` |

Every command that calls an API first prints an estimate of the number of calls and asks for confirmation (`--yes` skips it).

## Experiments

The strong/weak demo shows *that* a regression is caught. Experiments measure *what a specific change did* to any system plugged in via `targets.yaml`.

An experiment is a small YAML file describing one version of the system:

```yaml
# experiments/exp_01_weak_prompt.yaml
name: exp_01_weak_prompt
description: "Same as baseline but with the weak system prompt"
extends: baseline            # start from baseline, override only what's below
settings:
  prompt: prompts/weak.txt
```

`settings` is passed straight to the target (`fn(question, settings=...)` when the target has `accepts_settings: true` in `targets.yaml`); the harness never interprets it, so your own system can use whatever keys it needs (`chunk_size`, `top_k`, ...). The built-in `configurable` target (`agent_configurable.py`) is the demo agent built from settings: `experiments/baseline.yaml` is provably identical to the strong agent (`python tests/test_prompt_equivalence.py`).

The demo agent's settings: `model`, `temperature`, `prompt` (a text file), `docstrings` (tool descriptions), `recursion_limit`, and `retrieval: {method: substring | bm25 | embeddings, top_k, min_score}` (`retrieval.py`; embeddings need `pip install -r requirements-rag.txt`). The examples each change exactly one thing vs baseline: `exp_01_weak_prompt`, `exp_02_vague_docstrings`, `exp_04_bm25`, `exp_05_embeddings`.

Each run gets its own folder `runs/<experiment>_<timestamp>/` with per-scenario traces (answer, tools, latency, token usage, error type, full conversation), `run_meta.json` (resolved settings, what changed vs the parent, git commit) and, after judging, `judged/` and `summary.json` (pass rate, per-judge means, tokens, p95 latency, errors). Add an optional `pricing.yaml` (USD per 1M tokens per model, filled in by you) to get an estimated cost.

## Judges and the answer key

Experiment runs are judged with the **experiment judge set** (`judge_experiment.py`): five LLM judges in parallel plus a code check.

- **correctness_gt**: the answer vs the scenario's `expected_answer` (falls back to the classic correctness judge if a scenario has none)
- **completeness**, **groundedness**, **tool_efficiency**: as in Track 1
- **context_relevance**: did the tools / retrieval return what was needed? N/A (left out of the score, not counted as 0) when nothing was retrieved
- **tool_match**: plain code comparing the tools called with `expected_tools`; shown, never part of `final_score`

Scenarios carry the answer key as optional fields (`expected_answer`, `expected_tools`; old code ignores them). Scores are only comparable when made with the same judge set and the same answer key, so `compare.py` refuses otherwise: re-judge or re-promote the baseline.

## Baselines and comparison

A judged run can be promoted to the **baseline** for its target; every later run is compared against it, question by question.

```bash
python promote_baseline.py runs/<run> --note "why this is the baseline"   # shows summary + diff vs current, asks first
python compare.py runs/<run> [--alpha 0.05] [--alert]                      # exit 1 if DECLINED
```

`baselines/<target>.json` (commit it) stores the config, git commit, note and per-scenario scores; the previous one is kept in `baselines/history/`. Promotion is refused for runs that are not fully judged or have judge errors (`--force` to override).

`compare.py` pairs scenarios by id and marks each one ▲ / ▼ / ═ depending on whether the score moved more than that scenario's **noise band** (from `noise/<target>_noise.json` produced by `calibrate_noise.py`, default 1.0). Two paired tests decide the verdict:

- **McNemar exact** on pass/fail flips (did questions that passed start failing?)
- **Wilcoxon signed-rank** on the paired scores (did scores shift, even without crossing 7?)

| Verdict | Meaning |
|---|---|
| DECLINED | a test shows a significant decline (exit code 1, `--alert` posts to Slack) |
| IMPROVED | significant improvement and no question went ▼ |
| IMPROVED WITH REGRESSIONS | significant improvement, but some questions went ▼ |
| NO REAL DIFFERENCE | nothing significant (any ▼ questions are still listed) |
| NOT ENOUGH DATA | fewer than 5 paired questions |

When the two tests disagree, the more cautious verdict wins. A crashed answer counts as a fail with score 0; a judge error is excluded (not the agent's fault). The report also shows token, latency, cost and error deltas, and is saved as `runs/<run>/comparison.json`. If the noise file was calibrated on a different config or judge set than the baseline, compare warns that it is **stale** and falls back to the default band. Exit codes: 0 ok, 1 DECLINED, 2 refused (targets, judge sets or answer key differ).

## Diagnosis

`diagnose.py runs/<run>` explains every ▼ question with the most likely cause, its evidence (the judge deltas) and a suggested next experiment, checking in this order:

| Signal | Cause |
|---|---|
| rate_limit / timeout error | INFRA: not agent quality, re-run |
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

Thresholds are constants at the top of the file. `--draft` writes `experiments/draft_<cause>_<timestamp>.yaml` extending the run's experiment with a TODO on the setting to change; it is never run automatically. Diagnosis also scans `runs/`: a scenario that failed under 3 or more different prompt settings is flagged as a **fine-tuning candidate** (prompting isn't fixing it).

## Suggested fixes

`diagnose.py` says *what kind* of problem a question has; `suggest_fixes.py runs/<run>` goes one step further: *what to change, where, and why*. It never edits, runs or applies anything. The owner reads the suggestion and decides (the framework tracks and suggests; it doesn't judge what a system should do).

- **Problems it looks at** (from the run's own files, `--list` shows them for 0 calls): crashes; LLM or tool calls inside an answer that failed (grouped: the same failure in 5 questions is one problem); and drops `diagnose.py` explained with a fixable cause (PROMPT, RAG, TOOL DESCRIPTIONS, TOOLS/PROMPT, SAFETY, AGENT CRASH). INFRA, CONFIG, MEASUREMENT UNSURE and UNCLEAR are listed as skipped, with the reason. A drop on a question that also moved in an A/A test is marked **maybe noise**, and the model is told to say so.
- **How**: for each problem one fixed model (temperature 0, the framework's key) gets the evidence (both answers, the answer key, the judge reasons, the steps, the config change, and what the baseline found that the run didn't) and three read-only tools: `list_files`, `read_file`, `search_code`. It's told the fix is almost always in the system's own code or settings (searches cover that folder first), and that when the cause is the change being tested it should first check whether a passage only the baseline found holds a fact the answer key needs. It ends with `submit_suggestion`: what's wrong in plain words, evidence with `file:line`, and **1-3 options of different kinds** (`undo`: go back to what worked; `keep_gain`: keep what the change was for, e.g. fewer tokens, and fix the loss; `root_cause`), each with its change (a unified-diff patch, a prompt change or a setting), its expected effect on quality *and* cost, and its confidence. When the cause is the change being tested, an `undo` and a `keep_gain` option are required: a submission without them is sent back once. Questions that dropped for the same cause are listed to the model (`same_cause_elsewhere`) and as patterns in the report, so one fix can cover them all.
- **Its answer is checked, for free**: anything it puts in quotes must appear in the evidence or in a file it read, and a quote it says a passage or document *contains* must be in what the system actually found (otherwise flagged, e.g. a phrase that only appears in the answer key). Confidence is capped: `low` if the question also moved in an A/A test, at most `medium` if the drop passed its noise band by less than the band itself, with the reason shown.
- **What it can read**: the framework's folder and the system's own code (`source_dirs` in `targets.yaml`, or the target module's `source_dirs()`; the Financial DD adapter finds its project from `FDD_PYTHON`). Never `.env` files, keys, virtual environments, `.git`, `runs/` or data files; anything that looks like an API key is redacted. Parts of that code are sent to the model's provider, and the command names the folders before asking.
- **The big picture first**: each problem carries the run's overall result (verdict over all questions, what changed, tokens and time). If the change was a **good trade** (quality held up and it saved tokens or time), the model must propose a `keep_gain` option: keep the change and fix the few questions that dipped, rather than undo it.
- **Checked, not applied**: every patch is matched against the current files (*fits* / *doesn't fit*, with the reason).
- **Tested before it's recommended** (`--test`): each option is run on the questions it should fix plus a few **healthy** questions (unchanged in the tested run, not jumpy in the A/A test; the same kind of question first), judged, and compared with the baseline. A setting option becomes `experiments/trial_<...>.yaml` (extends the tested experiment, so it's reproducible); a code option runs on a temporary **copy** of the system with the patch applied (the target's adapter must support `ARF_SOURCE_OVERRIDE`; the Financial DD worker refuses to start if it isn't really running the copy), and the copy is deleted afterwards. Results per question are read against the noise bands: *works* (all fixed, nothing broke) / *partly* / *breaks something* / *doesn't fix it*, plus how much of the token saving it keeps. The recommendation is the option the tests support (a `keep_gain` that works beats `undo` after a good trade); nothing is recommended if none works. A test uses the system's own model and the target's judges, never switched, so it differs from the baseline in the option only. Judging stopped by a daily limit continues with the next `--test`.
- **Models for the thinking step**: Groq first, then Gemini (`GEMINI_API_KEY` in `.env`) when Groq's daily quota is used up; each suggestion records which model wrote it. Only this step switches: the ideas are then tested the same way whichever model had them. One entry per provider (rotating accounts of one provider to get around its limits is against its terms).
- **Budgets and speed**: `--max` problems per call (default 5), `--max-steps` model calls (default 8) and `--max-tokens` (default 30,000) per problem; near the end only `submit_suggestion` is offered, so the model submits what it has. Every call re-sends the conversation and a free Groq account allows about 8,000 tokens a minute, so calls are kept small (reads of 80 lines at most; only the last 3 tool results stay in full) and progress is printed per call. Results are saved after each problem (`suggestions.json` / `.md` in the run folder), so a stop or a daily limit loses nothing and the same command continues. The Experiments page shows them under the run's diagnosis.
- Rules the model is given: cite what it read; the smallest change; never change the tests, judges, answer keys or scoring to make results look better.

## Plug in your own system

The demo support agent is only an example. To measure changes to your own system (say a Financial Due Diligence RAG pipeline):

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
2. **Register it** in `targets.yaml`:
   ```yaml
   financial_dd:
     module: my_rag.entry
     function: answer
     accepts_settings: true     # the harness calls answer(question, settings=...)
   ```
3. **Optional: fail fast on bad settings.** Define `validate_settings(settings)` in the same module; `run_experiment.py` calls it before any API call.
4. **Describe versions as experiments.** `settings` is passed through untouched, so use whatever keys your system needs:
   ```yaml
   # experiments/fdd_baseline.yaml
   name: fdd_baseline
   target: financial_dd
   settings: {chunk_size: 512, top_k: 5, prompt: prompts/fdd_v1.txt, model: openai/gpt-oss-120b}
   ```
   ```yaml
   # experiments/fdd_bigger_chunks.yaml
   name: fdd_bigger_chunks
   extends: fdd_baseline
   settings: {chunk_size: 1024}
   ```
5. **Write scenarios** with an answer key (`expected_answer`, optionally `expected_tools`), then run `python experiment_pipeline.py experiments/fdd_baseline.yaml`, promote it, and compare every change against it.

If your system reports `tool_outputs`, the context_relevance judge scores your retrieval. If it reports `usage` and you add a `pricing.yaml`, you get cost per run.

**No usage in your system's output? Meter it.** `adapters/token_meter.py` (standard library only, so it also works inside your system's own environment) counts the tokens of every `groq`, `openai` (chat + Responses, so also OpenAI-compatible servers such as vLLM, Ollama, Together) and `anthropic` call made inside a block:
```python
import token_meter
with token_meter.measure() as meter:
    text = my_rag(question)
return {"answer": text, "usage": meter.usage()}
```
`meter.usage()` is `None` (not measured) when a call came back without usage (e.g. `stream=True`) or no call was seen, never a number that is too low. Other libraries and raw HTTP calls are not seen. `adapters/financial_dd_worker.py` uses it, and also turns Financial DD's self-healing attempts (search, grade, rewrite) into `trajectory` steps (`adapters/financial_dd_steps.py`), so its answers get a step timeline and `step_checks.py` flags a rewritten search that brought back the same chunks.

You only need this when your system runs in its own process (like `adapters/financial_dd_worker.py`). `run_experiment.py` already runs every target call inside a meter: if your system reports no `usage`, the meter's count is used (`usage_source: meter` in the trace), and every trace gets `llm_calls`, one entry per LLM call with its label (the name of the JSON format it asked for, e.g. `chunk_grades`), model, tokens and seconds.

**Per-target settings in `targets.yaml`** (all optional; left out = the behaviour of the support bot):

| key | what it does | default |
|---|---|---|
| `description` | one line about the system; given to the judges (generic_v1, safety), the `scope` addon and `generate_adversarial.py` | none |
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

**Sample-agent only.** These files belong to the demo support bot and are support-specific on purpose; your system does
not need them: `test_agent.py`, `agent_v2_weak.py`, `agent_configurable.py` (with `prompts/`, `docstrings/`,
`scenarios/`), `store.py`, `retrieval.py`, `support_actions.py`, `generate.py`, `export_finetune.py`, and the Track 1 scripts (`pipeline.py`,

## Making any agent's actions safe

Reading tools are harmless if they run twice. Tools that ACT (send an email, refund, pay, delete) are not: agents
re-run graphs after API errors, models call the same tool twice, users double-click. Two reusable guards, for any
plain function or LangChain tool, nothing tool-specific:

- **`@idempotent`** (`idempotent.py`): acts at most once per request. Key = tool name + normalized arguments +
  request id, claimed in SQLite before acting, so even simultaneous callers can't both act; a repeat gets the stored
  result.
- **`requires_approval` / `safe_action`** (`approval.py`): ask an approver before acting. `safe_action` = approval +
  idempotency in the only safe order:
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

Anything unclear fails closed: an approver that raises or answers "maybe" is a reject. Every decision is logged
(`approval_log`), including replays that needed none. The request id comes from `request_context(...)`,
`run_experiment.py` sets one per scenario, and inside LangGraph the run's `request_id` / `thread_id` is used.

**LangGraph detail that matters:** LangGraph hands resume values to `interrupt()` by position within a step, and an
action that is already done no longer interrupts, so positions shift: in testing, a rejected refund received another
action's approval and was executed. Fixed: every decision carries its action's key, is filed by key, and each action
looks up its own; resume values without a key are refused. Stress-tested on all 8 approve/reject patterns of 3
parallel actions.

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
`fuzz_tools.py` never calls an action tool: junk input must not trigger a real action.

**First user: the support bot.** `experiments/exp_09_actions.yaml` (`actions: enabled`, one change from the baseline)
adds `issue_refund(order_id)` from `support_actions.py`: it refuses orders older than 30 days and writes to its own
`refunds.db` ledger, never to `store.db`. Its approver is the `approver` setting (`deny` by default, `cli` or
`dashboard`). The baseline has no action tool and is unchanged. `python check_actions.py configurable` passes every
check. Limits: a LangGraph pause lasts while the process runs (MemorySaver; install `langgraph-checkpoint-sqlite` to
survive restarts), and an action interrupted by a crash stays "in progress" and is refused until cleared by hand.

## Using DeepEval metrics inside this framework

[DeepEval](https://github.com/confident-ai/deepeval) metrics can be used as judges through the judge set
`deepeval_v1`: **`de_faithfulness`** (DeepEval's FaithfulnessMetric: are the answer's claims supported by the
retrieved context, i.e. the tool outputs? N/A without tool outputs) and **`de_answer_relevancy`**
(AnswerRelevancyMetric: do the answer's statements address the question?). They run on Groq through DeepEval's
custom-model interface (`GroqModel` in `deepeval_worker.py`), with the same groq client and rate limiter as
everything else, at temperature 0.

**DeepEval lives in its own environment.** It pulls in 22 packages (OpenAI SDK, pytest + 5 plugins, OpenTelemetry,
posthog telemetry) and would downgrade click, rich and tabulate, so it is never installed into the main Python. The
framework talks to `deepeval_worker.py` in that environment over stdin/stdout (`judges/deepeval_bridge.py`).
One-time setup (about 170 MB):
```
python -m venv .venv-deepeval
.venv-deepeval/Scripts/python -m pip install -r requirements-deepeval.txt
```
(`.venv-deepeval/bin/python` on Linux/macOS, or point `DEEPEVAL_PYTHON` at any Python that has it.)

**Telemetry is off.** The worker sets `DEEPEVAL_TELEMETRY_OPT_OUT=1` before importing DeepEval (unless you set that
variable yourself), and keeps DeepEval's local state (`DEEPEVAL_HOME`, which holds its anonymous id) inside
`.venv-deepeval/` instead of your home folder. `tests/deepeval_env/check_deepeval_env.py` runs the real metrics
with all network access blocked and checks that nothing connects.

**Use it for a target** (opt-in; the default stays `experiment_v2`):
```yaml
my_rag:
  module: my_rag.entry
  function: answer
  judge_set: deepeval_v1
  judges: [de_faithfulness, de_answer_relevancy]
```
DeepEval scores 0-1 and gives no confidence: scores are scaled to 0-10 and weighted with a fixed confidence (0.8)
in `final_score`. A run judged with `deepeval_v1` is only compared with a baseline judged the same way (compare.py
refuses to mix judge sets).

**Cost:** DeepEval's metrics make several LLM calls each (faithfulness: truths, claims, verdicts, reason; answer
relevancy: statements, verdicts, reason), so about 7 calls per answer, against 5 for `experiment_v2`. The worker
has its own rate limiter (it is a separate process), so its calls are not in the main run's request count.

## Fine-tuning data

`python export_finetune.py [--dry-run] [--yes]` turns clearly good answers into chat-format training data (`finetune/train_<ts>.jsonl`, with tool calls and tool schemas). Only scenarios marked `split: train` are ever exported (missing = test), and only answers with final_score ≥ 9, no errors, no judge disagreement or low confidence, judged against the current answer key. Test scenarios are refused: they are the exam `compare.py` grades, and training on them would let the model memorise the answers. A review file (`finetune/review_<ts>.md`) is always written first; the JSONL only after you confirm.

## CI

- **`tests.yml`**: every push and PR, any branch: installs `requirements.txt` and runs `python tests/run_all.py` (all offline tests: fake judges and fake targets, no API key, no tokens). Run the same thing locally before pushing.
- **`regression-check.yml`** (Track 1): runs `pipeline.py` on pushes to master, PRs, nightly and on demand; fails on a significant strong-vs-weak regression.
- **`experiment-check.yml`** (Track 2): on PRs that touch prompts, docstrings, experiments, scenarios, baselines, the agent, judges or retrieval, runs `experiment_pipeline.py` on `experiments/baseline.yaml` and compares it with the committed `baselines/<target>.json`. Fails if DECLINED; writes the report to the job summary and uploads `comparison.json` as an artifact. Without a `GROQ_API_KEY` secret (e.g. PRs from forks) it skips with a notice. The repo variable `EXPERIMENT_CI_SCENARIOS` sets the call budget (space-separated scenario ids, or `all`; the default is 10 scenarios).

## Dashboards

`python app.py`, then open localhost:5000. A top nav links every page:

- **`/` Overview**: a guided, scrollable story for a first-time visitor, told with the real recorded runs (`story.py`; nothing typed in): (1) the agent, its 4 tools, its prompt and one real conversation step by step; (2) the 31 test questions with answer keys; (3) how an answer is scored and two versions compared; (4) the change tested, prompt v1 vs weak side by side; (5) the result (DECLINED, pass rate, flips, p-values in plain words, tokens); (6) gen_004 up close, with every judge's score and written reason; (7) the diagnosis per ▼ question, with an honest note where the label is a symptom (gen_004 and rag_02 are labelled RAG, but the agent stopped searching); (8) why to trust it (A/A, judge noise, the judge fix); (9) links on. Dotted terms (baseline, pass, noise band, ▲/▼, McNemar, Wilcoxon, p-value) have plain-English tooltips. Below the story, compactly: the truth-test table (smoke, A/A, known-bad, judge fix, tests 4-5), the latest verdict per experiment (its latest compared run that covers the most questions; the baseline row is the A/A re-run vs the approved baseline), and experiments not run yet in a collapsed "Planned experiments (need API budget)" section (the key findings are folded into section 8). Every number is read from the run files (`overview.py`); nothing is typed into the page.
- **`/tour` Guided tour**: a list of every plugged-in system; `/tour/<target>` tells one system's evaluation as 8 steps for a visitor. Nothing in it is written for a particular system: what it says about the system comes from the target's `title` / `about` / `tour_question` in `targets.yaml`, and everything else from its run files. The steps: the system, the test questions, one answer up close (every search and LLM call with tokens and seconds), the judges with their written reasons, the approved baseline, noise (the A/A verdict and why each jumpy question moved: SYSTEM / JUDGE / WORDING), each experiment (verdict, flips, p-values, tokens, which moved questions also moved in the A/A test), and what the results can't tell you. Every term has a free "Explain" panel, and a list of questions is answered in advance from the run files (`tour.py`; no API call, so it is safe on the public demo). The live Ask box appears only locally, when a Groq key is set.
- **`/experiments`**: every run with its pass rate, score, tokens, cost and verdict; a quality-vs-cost scatter (one dot per run); runs that play a special role are labelled (approved baseline / A/A re-run / smoke test); click a run for its ▲/▼/═ comparison, diagnosis and step timelines (`/runs/<run>/<scenario>`).
  - **Ask box**: plain-language answers (under 150 words, citing scenario ids and scores, ending with "Try this:") to questions like *"Why did exp_01 decline?"* or *"Which questions were invented answers?"*. The server builds the context from `comparison.json`, `diagnosis.json`, `summary.json`, `judged/`, the baselines and the noise file (`ask_context.py`); the browser sends only the question. Rate-limited per IP (10/minute). 4 suggestion cards for the common questions.
- **`/evidence`**: the write-ups in `evidence/*.md`, one page each.
- **`/systems`**: every target in `targets.yaml` with its description, judge set and judges (N/A ones crossed out), scenario count, pass threshold and baseline: the same framework, any system.
- **`/approvals`**: actions waiting for a human (see "Making any agent's actions safe").
- **`/track1`**: the original strong-vs-weak investigator, with its own Ask box (not in the demo).

## Live demo

A read-only copy of the dashboard runs with `DEMO_MODE=1`: [live demo](https://agent-reliability-framework.onrender.com) (free hosting: the first load after a quiet spell can take about a minute).

- It reads only `demo_data/`, a committed snapshot of the runs behind the truth tests (smoke, baseline, A/A, exp_01), the summarizer run, baselines, noise bands, evidence, and (`demo_data/config/`) the prompt, tool-description and scenario files those runs used. Rebuild it with `python make_demo_data.py` (0 API calls). To update the live site after new runs: `python publish.py` refreshes the snapshot, shows what changed, and (after you say yes) commits only `demo_data/` and pushes. On master Render redeploys; on a branch, merge a pull request into master. The site can't run evaluations itself: the systems under test, the API keys and hours-long runs stay on your machine, so it shows copies of your real run files.
- The Ask box serves only the recorded answers to the suggestion cards (`demo_data/ask_cache.json`, made with `python make_demo_data.py --ask`: one Groq call per card, asks first; `--redo invented` re-records one card). Every recorded answer was checked against the data before it was committed; one that was wrong is withheld (marked in the cache), so its card is not shown. Any other question gets a "read-only demo" message; no LLM is ever called and no key is configured.
- The Track 1 tab is hidden (its judged traces aren't in the snapshot; `/track1` redirects to `/`); exp_01 tells the same strong-vs-weak story with paired stats.
- Approval decisions are disabled; every page shows a "Demo: recorded results, read-only" banner.
- No LLM client, LangChain or SciPy is imported in demo mode: about **45 MB per worker** after every page has been opened once (`python tests/measure_demo_memory.py`), well inside Render's free 512 MB.

**Deploy on Render** (Web Service, from this repo):

| setting | value |
|---|---|
| Runtime | Python 3 |
| Build command | `pip install -r requirements-demo.txt` |
| Start command | `gunicorn app:app` |
| Environment | `DEMO_MODE=1`, `TRUST_PROXY=1`, `PYTHON_VERSION=3.11.9` (no `GROQ_API_KEY`) |
| Health check path | `/` |

`requirements-demo.txt` holds only what the dashboard needs (Flask, Markdown, PyYAML, requests, python-dotenv, gunicorn). `TRUST_PROXY=1` makes the per-IP rate limit see the visitor's address behind Render's proxy instead of the proxy's.

## Key features

- **Any agent, not just this one.** `targets.yaml` maps a "strong" and "weak" variant to any Python function  the framework doesn't care if it's a LangGraph agent, a one-line summarizer, or anything else that takes a question and returns an answer.
- **Experiments for any system.** Describe a version as settings, inherit from a baseline, and the framework records exactly what changed, runs it, and compares it question by question.
- **Confidence-weighted scoring.** Judges report how confident they are in each verdict; a shaky "score: 2, confidence: 0.2" counts less than a firm "score: 9, confidence: 0.98"  instead of averaging every judge equally regardless of certainty.
- **Answer key + retrieval judging.** Correctness is checked against the store's own answer key, and context relevance scores the retrieval step separately from the answer.
- **Measured noise, not guessed.** `calibrate_noise.py` measures how much scores wobble when nothing changes, so a drop is only called real if it is bigger than that.
- **It says why a question is unstable.** For each jumpy question of two runs where nothing changed, `stability.py` (also printed by `calibrate_noise.py --from-runs`) compares what the runs saved and says SYSTEM (the system found different evidence, with the search words that differed), JUDGE (the same answer scored differently) or WORDING (same evidence, reworded answer), plus borderline when a small move crossed the pass mark. Example: Financial DD's fdd_q20 dropped 9.1 → 4.0 between two identical runs because its rewritten search left out "tax charge" and found 1 relevant chunk instead of 5.
- **Diagnosis.** Every regression gets a likely cause and a suggested next experiment.
- **Auto-generated test scenarios.** `generate.py` uses an LLM to write new test questions from a description of the agent's tools, growing the test suite without every question being hand-authored by the same person who built the agent.
- **CI-integrated with real alerts.** A GitHub Actions workflow runs the full pipeline on every push and posts to Slack if a regression is found not just a red X nobody checks.
- **Live investigator dashboard.** A small Flask app with an LLM-powered Q&A interface ask plain-English questions like *"why did the weak agent regress?"* and get an answer grounded in the actual trace and judge data, not a canned response.

## Tech stack

**Core:** Python, LangGraph, LangChain, Groq API (structured LLM outputs)
**Data:** SQLite (agent's backend), Pydantic (schema validation)
**Retrieval:** BM25 (in-house), fastembed + bge-small-en-v1.5 (optional, ONNX)
**Statistics:** SciPy (Fisher's exact, Mann-Whitney U, McNemar exact, Wilcoxon signed-rank)
**Web:** Flask, vanilla HTML/CSS/JS
**Automation:** GitHub Actions, Slack webhooks

## Project structure

```
test_agent.py / agent_v2_weak.py   Track 1 agents (baseline vs modified prompt)
store.py                            SQLite-backed fake backend (orders, FAQs)
scenarios/*.yaml                    fixed test questions (+ optional answer key, split)
targets.yaml                        maps variants / targets to any function to test
run_suite.py                        Track 1: runs a variant through all scenarios
judges/                             LLM judges (classic 4 + correctness_gt, context_relevance) + tool_match
run_judges.py                       parallel judge orchestration (LangGraph)
detect_regressions.py               Track 1: Fisher's exact test + Slack alert on regression
generate.py                         LLM-generated test scenarios
pipeline.py                         Track 1: runs the full flow end to end
alerts.py                           Slack webhook integration
calibrate_noise.py                  measures score noise (variants or --experiment)
stability.py                        why a question is unstable across identical runs (system / judge / wording)

experiments/*.yaml                  Track 2: versions of a system as settings (extends)
prompts/, docstrings/               prompt and tool-description files used by experiments
agent_configurable.py               the demo agent built from settings
retrieval.py                        substring / bm25 / embeddings FAQ search
experiment_config.py                loads experiments, resolves extends, "what changed"
run_experiment.py                   runs one experiment -> runs/<exp>_<ts>/
judge_experiment.py / judge_sets.py experiment judge set + judge-set identities
judge_run.py                        judges one run + summary.json
promote_baseline.py                 promotes a judged run to baselines/<target>.json
compare.py                          paired comparison vs the baseline (McNemar + Wilcoxon)
diagnose.py                         likely cause per regression, fine-tune signal, drafts
suggest_fixes.py / suggest/         a suggested fix per problem: read-only agent, patch check, never applied
experiment_pipeline.py              run -> judge -> compare -> diagnose in one command
export_finetune.py                  train-split fine-tuning export with leakage guard
app.py / templates/                 dashboards: / overview, /tour, /experiments, /evidence, /systems, /approvals, /track1
overview.py / ask_context.py        overview + evidence + systems data; the Ask box context (no LLM imports)
make_demo_data.py / demo_data/      the DEMO_MODE=1 snapshot (+ recorded Ask answers) for the live demo
publish.py                          refresh demo_data/ and commit + push it (updates the live site)
tests/                              offline tests (python tests/test_<name>.py; all: python tests/run_all.py)
.github/workflows/                  CI: tests.yml (all offline tests, every push), regression-check.yml (Track 1), experiment-check.yml (Track 2)
```

## Setup

```bash
pip install -r requirements.txt
pip install -r requirements-rag.txt   # optional: only for retrieval.method: embeddings
python store.py                       # optional: store.db is created and seeded on first use anyway
python tests/run_all.py               # all offline tests, one line per file (what CI runs)

# Add to .env:
# GROQ_API_KEY=your_key
# SLACK_WEBHOOK_URL=your_webhook (optional)
# GEMINI_API_KEY=your_key (optional: backup model for suggest_fixes.py's thinking step)
python list_models.py                 # free key check: lists the models your GROQ_API_KEY can use

python pipeline.py                    # Track 1: run the full pipeline
python experiment_pipeline.py experiments/baseline.yaml   # Track 2: one experiment end to end
python app.py                         # dashboards at localhost:5000 (nav: Overview, Guided tour, Experiments, ...)
DEMO_MODE=1 python app.py             # the read-only live-demo version, from demo_data/
```

## Results

Initial validation run (10 hand-written scenarios): the framework detected a statistically significant regression between the baseline and degraded-prompt agent (**9-10/10 vs 4/10 pass rate, p = 0.0108**), driven almost entirely by groundedness failures, the weak agent hallucinated specific, plausible-sounding facts on 6 of 10 questions when its tools returned no data.

Results shift somewhat run-to-run given LLM output is non-deterministic and the current scenario set is still small this is a known, honestly-documented limitation, not a hidden one. Running the pipeline multiple times and aggregating, or growing the scenario count further, are the direct fixes (see below).

## Known limitations / future work

- **Sample size.** 10-25 scenarios is enough to demonstrate the framework works, not enough for high statistical confidence on every run. Next: aggregate across multiple runs, or grow the scenario set substantially.
- **Statistical power for targeted changes.** A change that only affects a handful of questions (e.g. 5 paraphrase scenarios for retrieval) cannot reach significance on its own: McNemar needs at least 6 one-way flips. The per-question ▲/▼ list is the evidence there; more targeted scenarios would make it testable.
- **Non-determinism.** LLM agents don't give identical answers twice. A single pipeline run can vary; averaging across N runs would give a more stable signal. `calibrate_noise.py` measures this, but costs about (agent + 5 judge) calls per scenario per run.
- **Judge identity.** A judge set is identified by its judges' names and model; editing a judge's prompt text does not change that identity, so re-judge the baseline after such edits.
- **Cost covers the system under test only.** Judge tokens are not counted in the estimated cost.
- **Toy backend.** The agent's data (orders, FAQs) is a small seeded SQLite database, not a real production system — intentional, since the framework is what's being demonstrated, not the agent.
- **Single alert channel.** Slack only, for now  email/PagerDuty integration would be a natural extension for a real team setting.
