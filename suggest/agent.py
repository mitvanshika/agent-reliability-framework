"""
The fix suggester's agent: for ONE problem, a model investigates with read-only tools
(list_files, read_file, search_code) and ends by calling submit_suggestion. It never edits,
runs or applies anything; the suggestion is checked against the current code (fits / doesn't
fit) and shown to a human, who decides.

    suggest_one(problem, sandbox, client, model, system_info, max_steps=8, max_tokens=30_000, on_step=None)
        -> {"status": "suggested" | "no_fix" | "stopped", "suggestion": {...} | None,
            "reason", "steps", "tokens", "files_read", "patch_check"}

Budgets per problem (the owner's limits, like max_seconds for a target): at most max_steps
model calls and about max_tokens tokens. From the last step, or 80% of the tokens, the model is
made to submit what it has, so a budget never ends with nothing to show (one large call can
take it a little past max_tokens). To keep calls small (the provider's tokens-per-minute limit
makes big calls slow), reads are 80 lines at most and only the last 3 tool results stay in full.
One fixed model and temperature 0, so a re-run gives comparable suggestions.
"""

import json
import os
import re

from suggest.tools import Refused, check_patch

DEFAULT_MODEL = "openai/gpt-oss-120b"
TOOL_OUTPUT_CHARS = 3000
KEEP_RESULTS = 3          # tool results kept in full; older ones shrink to their first line

SYSTEM = """You help the owner of an AI system fix ONE problem that an evaluation framework found.
You can only READ code (tools: list_files, read_file, search_code). You never edit or run anything:
a human reads your suggestion and decides.

Where to look: the fix is almost always in THE SYSTEM'S OWN CODE or its SETTINGS. The framework's
folder is measurement code (how the system is run and scored): search it only when the problem is
in how the system is connected (e.g. its adapter crashed), never to fix a quality drop.

How to work:
1. Read the problem and its evidence (the framework's own measurements, below).
{step2}
3. Otherwise find the code involved in the system's folder: search_code for names from the evidence
   (call labels, tool names, error names, prompt text), then read_file around the matches. Read
   before you claim anything.
4. Call submit_suggestion once, with your options (see below); keep each change as small as it can be.

Options (give 1-3, of DIFFERENT kinds; the owner chooses):
- "undo": go back to what worked (e.g. undo the change being tested). Safe, but it gives up whatever the
  change was for.
- "keep_gain": keep what the change was for (fewer tokens, faster, ...) AND fix the loss, e.g. a smarter
  setting for only the questions that need it, better ranking, a prompt or code change.
- "root_cause": fix why this went wrong at all, even without the change being tested.
Start from evidence.overall (the whole run, not just this question). If overall.good_trade is true,
the change being tested is WORTH KEEPING (quality held up and it saves tokens or time): your main
options must keep that gain ("keep_gain"); "undo" may be listed only as a last resort that gives the
gain up. If the overall verdict is DECLINED, undoing is a fair main option.
When the cause says "the change being tested", give at least one "keep_gain" option (and an "undo"
option too when the change was not a good trade). If same_cause_elsewhere lists other questions,
prefer options that fix all of them and list them in the option's `questions`. For each option say
its expected effect on quality AND on cost (tokens, time).

Your options WILL BE TESTED on the affected questions plus a few healthy ones, then compared with the
baseline: a setting option by running with your `settings` on top of the experiment being tested; a
code or prompt option by applying your `patch` to a temporary copy of the system. So `settings` must
be the exact overrides in the experiment's settings format, e.g. {settings_example},
using keys that exist in the system's config, and a patch must fit the current files exactly.

Rules:
- Every claim must come from the evidence or from code you read; cite file:line or the evidence field.
  Put text in double quotes ONLY if you saw exactly that text, and only say a passage or file
  "contains" a quote if you saw it there. The answer key and judge reasons are NOT the source document.
- A code or prompt change goes in the option's `patch` as a unified diff against the CURRENT file (exact
  context lines copied from read_file, `--- a/path` / `+++ b/path` / `@@` hunks). Paths as read_file shows them.
- A setting change goes in the option's setting_change (change_type "setting"); no patch.
- Confidence: if maybe_noise is true (the question also moved when nothing changed) use "low" and say
  so; if score.borderline is true (the drop only just passed the noise band) use at most "medium".
- Never suggest changing the tests, the judges, the answer keys or the scoring to make results look
  better. Fix the system, not the measurement.
- If you can't find any fix you can support with evidence, give no options and say why.
- Write what_is_wrong in plain, simple words for someone who didn't write this code."""

TOOLS = [
    {"type": "function", "function": {
        "name": "list_files", "description": "List a folder (relative to an allowed folder).",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "read_file", "description": "Read lines of a text file, numbered (max 80 lines per call: ask for the lines you need).",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "start": {"type": "integer"}, "end": {"type": "integer"}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "search_code", "description": "Find lines containing some text (case-insensitive) in code and config files.",
        "parameters": {"type": "object", "properties": {
            "text": {"type": "string"}, "path": {"type": "string", "description": "folder or file to search, default all"}},
            "required": ["text"]}}},
    {"type": "function", "function": {
        "name": "submit_suggestion", "description": "Your final answer. Call exactly once.",
        "parameters": {"type": "object", "properties": {
            "title": {"type": "string", "description": "one line: what's wrong"},
            "what_is_wrong": {"type": "string", "description": "plain words: what goes wrong and why"},
            "evidence": {"type": "array", "items": {"type": "string"}, "description": "facts, each with its source (file:line or the evidence field)"},
            "options": {"type": "array", "description": "1-3 options of different kinds; empty if no fix is supported",
                        "items": {"type": "object", "properties": {
                            "kind": {"type": "string", "enum": ["undo", "keep_gain", "root_cause", "other"]},
                            "title": {"type": "string"},
                            "change_type": {"type": "string", "enum": ["code", "prompt", "setting"]},
                            "setting_change": {"type": "string", "description": "the setting change in words"},
                            "settings": {"type": "object", "description": "for change_type setting: the exact overrides to test, "
                                         "in the experiment's settings format: {\"<section>\": {\"<key>\": <value>}}"},
                            "questions": {"type": "array", "items": {"type": "string"},
                                          "description": "the question ids this option should fix"},
                            "file": {"type": "string"},
                            "patch": {"type": "string", "description": "unified diff, for code/prompt changes"},
                            "expected_quality": {"type": "string", "description": "effect on the answers"},
                            "expected_cost": {"type": "string", "description": "effect on tokens and time"},
                            "evidence": {"type": "array", "items": {"type": "string"}},
                            "confidence": {"type": "string", "enum": ["low", "medium", "high"]}},
                            "required": ["kind", "title", "change_type", "expected_quality", "expected_cost", "confidence"]}},
            "confidence": {"type": "string", "enum": ["low", "medium", "high"], "description": "how sure you are of what_is_wrong"},
            "how_to_check": {"type": "string", "description": "how the owner can check an option worked (e.g. which questions to re-run)"},
            "risks": {"type": "string"}},
            "required": ["title", "what_is_wrong", "evidence", "options", "confidence", "how_to_check"]}}},
]


# Step 2 of SYSTEM, chosen per problem. The change being tested TRIGGERED the drop; that is where to start,
# not a verdict. How to look depends on the evidence: passages (a RAG system) or not (anything else).
STEP2_CHANGE = """2. If the cause says "the change being tested", that change (evidence.what_changed) TRIGGERED the drop.
   It is not automatically wrong: when overall.good_trade is true your job is to keep its gain and fix this
   loss. Start there, often without reading code."""
STEP2_PASSAGES = """   FIRST read used_in_both (passages both runs used): if the fact the answer_key needs is in one of them,
   the change did NOT lose it; the answer just didn't use it, so the cause is how the answer was written
   (a prompt) or chance, NOT the setting: say so, and don't propose a retrieval setting. Otherwise compare
   found_only_in_baseline with the question and the answer_key. If a passage the baseline found holds a
   fact the answer key needs, the change cut it: suggest softening that setting or another way to bring
   the fact back (change_type "setting" or code), quoting the passage id and the fact as evidence."""
STEP2_NO_PASSAGES = """   This question has no passages to compare, so compare baseline_steps with run_steps and find the FIRST
   step where they differ (a step skipped, repeated or added, a different call or tool, a different output);
   if there are no steps, compare baseline_answer with run_answer and the judge reasons. Then search_code
   for the changed setting's name (its last part) to see what it controls, and fix the loss at that point:
   e.g. use the new value only where it is safe, add a fallback for the case that went wrong, or adjust a
   related setting. Quote the step lines or answer parts you compared as evidence."""


def has_passages(problem):
    """Did the system report passages for this question (a RAG-style system)?"""
    ev = (problem or {}).get("evidence") or {}
    return bool(ev.get("used_in_both") or (ev.get("found_only_in_baseline") or {}).get("passages")
                or (ev.get("found_only_in_run") or {}).get("passages"))


def settings_example(problem):
    """The settings format, shown with the setting this experiment actually changed
    ("settings.self_healing.max_attempts: (unset) -> 1" -> {"self_healing": {"max_attempts": 1}})."""
    for line in ((problem or {}).get("evidence") or {}).get("what_changed") or []:
        path, _, change = str(line).partition(":")
        keys = path.strip().split(".")
        if keys[0] != "settings" or len(keys) < 2 or "->" not in change:
            continue
        raw = change.split("->", 1)[1].strip()
        try:
            value = json.loads(raw)
        except ValueError:
            value = raw
        example = value
        for k in reversed(keys[1:]):
            example = {k: example}
        return json.dumps(example)
    return '{"<section>": {"<key>": <value>}}'


def system_prompt(problem):
    step2 = STEP2_CHANGE + "\n" + (STEP2_PASSAGES if has_passages(problem) else STEP2_NO_PASSAGES)
    return SYSTEM.replace("{step2}", step2).replace("{settings_example}", settings_example(problem))


def _usage(resp):
    u = getattr(resp, "usage", None)
    return int(getattr(u, "total_tokens", 0) or 0) if u else 0


SUBMIT_TOOL = next(t for t in TOOLS if t["function"]["name"] == "submit_suggestion")
FINAL_NOTE = ("Your budget for this problem is almost used. Call submit_suggestion NOW with what you found so far "
              "(change_type \"none\" and low confidence are fine if you aren't sure). No other tool is available.")


def _call(client, model, messages, final):
    """One model call. On the final call only submit_suggestion is offered: some models ignore a forced
    tool_choice while other tools are listed, and the provider then rejects the call (400 tool_use_failed)."""
    return client.chat.completions.create(model=model, messages=messages, tools=[SUBMIT_TOOL] if final else TOOLS,
                                          tool_choice="required" if final else "auto", temperature=0, max_tokens=4000)


def _rejected_tool_call(e):
    """The provider refused the model's tool call (Groq: 400 tool_use_failed). Worth one retry with a note."""
    text = str(e)
    return "tool_use_failed" in text or "Tool call validation failed" in text


def _run_tool(box, name, args):
    try:
        if name == "list_files":
            out = box.list_files(args.get("path") or ".")
        elif name == "read_file":
            out = box.read_file(args.get("path"), args.get("start") or 1, args.get("end"))
        elif name == "search_code":
            out = box.search_code(args.get("text"), args.get("path") or ".")
        else:
            out = f"unknown tool {name}"
    except Refused as e:
        out = f"refused: {e}"
    except (TypeError, ValueError) as e:
        out = f"bad arguments: {e}"
    return out if len(out) <= TOOL_OUTPUT_CHARS else out[:TOOL_OUTPUT_CHARS] + "\n... (cut: read a smaller range)"


def problem_message(problem, box, system_info):
    own = [d for d in box.describe() if d["name"] != "framework"]
    fw = [d for d in box.describe() if d["name"] == "framework"]
    folders = "\n".join([f"- {d['path']} (THE SYSTEM'S OWN CODE: look here first; paths start with "
                          f"{os.path.basename(d['path'])}/)" for d in own]
                         + [f"- {d['path']} (the evaluation framework: measurement code, rarely where a fix goes)" for d in fw])
    return (f"SYSTEM UNDER TEST: {json.dumps(system_info, ensure_ascii=False)}\n"
            f"FOLDERS YOU CAN READ:\n{folders}\n"
            "Paths are relative to these folders.\n\n"
            f"PROBLEM:\n{json.dumps(public(problem), ensure_ascii=False, indent=1)}")


def public(problem):
    """The problem without its private keys ("_passages" etc.): what the model and the report get."""
    return {k: v for k, v in problem.items() if not str(k).startswith("_")}


def _compact(messages):
    """Every call re-sends the whole conversation, and the provider's tokens-per-minute limit makes long
    conversations slow. So only the last KEEP_RESULTS tool results stay in full; older ones keep their
    first line (which file and lines it was), and the model can read again if it needs to."""
    tool_msgs = [m for m in messages if m["role"] == "tool"]
    for m in tool_msgs[:-KEEP_RESULTS]:
        if not m.get("_short"):
            first = m["content"].splitlines()[0] if m["content"] else ""
            m["content"] = f"[earlier result shortened to save tokens: {first[:200]}]"
            m["_short"] = True


def _wire(messages):
    return [{k: v for k, v in m.items() if not k.startswith("_")} for m in messages]


def suggest_one(problem, box, client, model=DEFAULT_MODEL, system_info=None, max_steps=8, max_tokens=30_000,
                on_step=None):
    messages = [{"role": "system", "content": system_prompt(problem)},
                {"role": "user", "content": problem_message(problem, box, system_info or {})
                 + f"\n\nBUDGET: at most {max_steps} calls and about {max_tokens:,} tokens (every call re-sends this "
                   "conversation, so read only the lines you need)."}]
    tokens, steps, nudged, retries, warned, rejected, seen = 0, 0, False, 0, False, 0, []
    while True:
        final = steps >= max_steps - 1 or tokens >= max_tokens * 0.8
        if final and not warned:
            messages.append({"role": "user", "content": FINAL_NOTE})
            warned = True
        _compact(messages)
        if on_step:
            on_step(steps + 1, "final call: submit" if final else "thinking", tokens)
        try:
            resp = _call(client, model, _wire(messages), final)
        except Exception as e:  # noqa: BLE001
            import rate_limit

            from suggest.models import QuotaUsedUp
            if isinstance(e, QuotaUsedUp) or rate_limit.is_daily_limit_error(e):
                raise
            steps += 1
            if _rejected_tool_call(e) and retries < 2 and steps < max_steps + 2:
                retries += 1
                messages.append({"role": "user", "content": "Your last tool call was rejected by the API: "
                                 + str(e)[:300] + ("\n" + FINAL_NOTE if final else "\nUse only the tools listed.")})
                continue
            return _done("stopped", None, f"{type(e).__name__}: {str(e)[:300]}", steps, tokens, box)
        steps += 1
        tokens += _usage(resp)
        msg = resp.choices[0].message
        calls = list(getattr(msg, "tool_calls", None) or [])
        if not calls:
            if final or nudged:
                return _done("stopped", None, "the model didn't submit a suggestion", steps, tokens, box)
            nudged = True
            messages.append({"role": "assistant", "content": getattr(msg, "content", "") or ""})
            messages.append({"role": "user", "content": "Use the tools, then call submit_suggestion."})
            continue
        messages.append({"role": "assistant", "content": getattr(msg, "content", None) or "",
                         "tool_calls": [{"id": c.id, "type": "function",
                                         "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                        for c in calls]})
        for c in calls:
            try:
                args = json.loads(c.function.arguments or "{}")
            except ValueError:
                args = {}
            if c.function.name == "submit_suggestion":
                missing = _missing(args, problem)
                if missing and not final and rejected < 1:
                    rejected += 1      # one chance to fix it; on the final call it's accepted and flagged
                    messages.append({"role": "tool", "tool_call_id": c.id,
                                     "content": "Not accepted yet: " + missing + " Call submit_suggestion again."})
                    continue
                return _finish(args, steps, tokens, box, problem, seen)
            out = _run_tool(box, c.function.name, args)
            seen.append(out)
            messages.append({"role": "tool", "tool_call_id": c.id, "content": out})
            if on_step:
                what = args.get("path") or args.get("text") or ""
                if c.function.name == "read_file":
                    what = f"{what}:{args.get('start') or 1}-{args.get('end') or ''}"
                on_step(steps, f"  {c.function.name} {what}"[:120], tokens)
        if final:   # only submit_suggestion was offered; anything else is a safety net
            return _done("stopped", None, f"budget used up ({steps} steps, {tokens:,} tokens) before a suggestion",
                         steps, tokens, box)


LEVEL = {"low": 0, "medium": 1, "high": 2}


def _options(s):
    """The submitted options, also accepting the older single-change shape."""
    opts = [dict(o) for o in s.get("options") or [] if isinstance(o, dict)]
    if not opts and s.get("change_type") not in (None, "none") and (s.get("patch") or s.get("setting_change")):
        opts = [{"kind": "other", "title": s.get("title"), "change_type": s["change_type"], "patch": s.get("patch"),
                 "setting_change": s.get("setting_change"), "settings": s.get("settings"), "file": s.get("file"),
                 "confidence": s.get("confidence")}]
        opts = [{k: v for k, v in o.items() if v is not None} for o in opts]
    for o in opts:
        if isinstance(o.get("evidence"), str):
            o["evidence"] = [o["evidence"]]
    return opts


def _missing(s, problem):
    """What a submission lacks that the rules require (None if fine): asked once to fix it."""
    opts = _options(s)
    kinds = {o.get("kind") for o in opts}
    overall = ((problem or {}).get("evidence") or {}).get("overall") or {}
    if opts and "the change being tested" in str((problem or {}).get("cause")):
        need = ["keep_gain"] + ([] if overall.get("good_trade") else ["undo"])
        missing = [k for k in need if k not in kinds]
        if missing:
            why = ("the change is a good trade overall (" + str(overall.get("gain")) + "), so give at least one "
                   "'keep_gain' option that keeps it and fixes this question" if overall.get("good_trade") else
                   "the cause is the change being tested, so give an 'undo' option AND at least one 'keep_gain' option")
            return f"{why} (missing: {', '.join(missing)})."
    for o in opts:
        if o.get("change_type") == "setting" and not isinstance(o.get("settings"), dict):
            return (f"option '{o.get('title')}' is a setting change without `settings` (the exact overrides to "
                    f"test, e.g. {settings_example(problem)}).")
    return None


def _norm(text):
    return " ".join(re.sub(r"[^a-z0-9$%.]+", " ", str(text).lower()).split())


def _strings(x):
    if isinstance(x, dict):
        return [t for k, v in x.items() if not str(k).startswith("_") for t in _strings(v)]
    if isinstance(x, list):
        return [t for v in x for t in _strings(v)]
    return [str(x)] if x is not None else []


QUOTE = re.compile(r'["\u201c\u201d]([^"\u201c\u201d]{3,160})["\u201c\u201d]')
SOURCE_WORDS = ("passage", "chunk", "document", "contain", "section", "report says", "retrieved", "source")


def check_claims(texts, problem, seen):
    """Free check of what the model put in quotes: each quote must appear in the evidence or in what the
    model read, and a quote said to be IN a passage/document must appear in what was actually found
    (problem["_passages"]) or in a file it read. Returns a list of {quote, why} for the ones that don't."""
    evidence = _norm(" ".join(_strings(problem) + list(problem.get("_passages") or []) + list(seen)))
    sources = _norm(" ".join(list(problem.get("_passages") or []) + list(seen)))
    flags = []
    for text in texts:
        for sentence in re.split(r"(?<=[.;!?])\s+|\n", str(text or "")):
            about_source = any(w in sentence.lower() for w in SOURCE_WORDS)
            for q in QUOTE.findall(sentence):
                nq = _norm(q)
                if len(nq) < 3:
                    continue
                if nq not in evidence:
                    flags.append({"quote": q, "why": "not in the evidence or in any file it read"})
                elif about_source and nq not in sources:
                    flags.append({"quote": q, "why": "said to be in a passage/document, but it isn't in anything "
                                                    "the system found or the model read (it may come from the "
                                                    "answer key or a judge's reason)"})
    unique = {}
    for f in flags:
        unique.setdefault(f["quote"], f)
    return list(unique.values())


def cap_confidence(level, problem):
    """(level, note): borderline drops and maybe-noise questions can't get a high-confidence suggestion."""
    ev = (problem or {}).get("evidence") or {}
    cap, why = "high", None
    if problem and problem.get("maybe_noise"):
        cap, why = "low", "this question also moved in an A/A test (nothing changed), so the drop may be chance"
    elif (ev.get("score") or {}).get("borderline"):
        cap, why = "medium", (f"the drop only just passed the noise band (by {ev['score'].get('past_band_by')} "
                              f"of a band of {ev['score'].get('band')})")
    if level in LEVEL and LEVEL[level] > LEVEL[cap]:
        return cap, f"lowered from {level}: {why}"
    return level, None


def _finish(s, steps, tokens, box, problem=None, seen=()):
    problem = problem or {}
    s = {k: v for k, v in s.items() if v not in (None, "", [])}
    if isinstance(s.get("evidence"), str):
        s["evidence"] = [s["evidence"]]
    opts = _options(s)
    for k in ("change_type", "patch", "setting_change", "file"):
        s.pop(k, None)
    s["options"] = opts
    s["confidence"], s["confidence_note"] = cap_confidence(s.get("confidence"), problem)
    for o in opts:
        o["confidence"], o["confidence_note"] = cap_confidence(o.get("confidence"), problem)
        if o.get("patch"):
            fits, why = check_patch(box, o["patch"])
            o["patch_check"] = {"fits": fits, "why": why}
        elif o.get("change_type") in ("code", "prompt"):
            o["patch_check"] = {"fits": False, "why": "no patch given"}
    texts = [s.get("title"), s.get("what_is_wrong")] + list(s.get("evidence") or []) + [
        t for o in opts for t in [o.get("title"), o.get("expected_quality")] + list(o.get("evidence") or [])]
    s["claim_check"] = check_claims(texts, problem, seen)
    missing = _missing(s, problem)
    if missing:
        s["missing"] = missing
    if not opts:
        return _done("no_fix", s, s.get("what_is_wrong") or "no fix the evidence supports", steps, tokens, box)
    return _done("suggested", s, None, steps, tokens, box)


def _done(status, suggestion, reason, steps, tokens, box):
    return {"status": status, "suggestion": suggestion, "reason": reason, "steps": steps, "tokens": tokens,
            "files_read": list(dict.fromkeys(box.reads)), "patch_check": None}


# ---------------------------------------------------------------- a fake model, for tests and dry runs (0 tokens)

class FakeClient:
    """Plays back scripted turns. Each turn: ("tool", name, args) calls a tool, ("submit", {...}) submits,
    ("text", "...") answers without a tool call, ("raise", exc) fails the call. On a final call (only
    submit_suggestion offered) any non-submit turn becomes a forced 'none' submit. Records every request."""

    def __init__(self, turns, tokens_per_call=1000):
        self.turns, self.requests, self.tokens = list(turns), [], tokens_per_call
        self.chat = type("C", (), {"completions": self})()

    def create(self, **kw):
        self.requests.append(kw)
        turn = self.turns.pop(0) if self.turns else ("text", "I'm done.")
        if turn[0] == "raise":
            raise turn[1]
        if len(kw.get("tools") or []) == 1 and turn[0] != "submit":
            turn = ("submit", {"title": "forced", "what_is_wrong": "ran out of budget", "evidence": [],
                               "change_type": "none", "confidence": "low", "how_to_check": "-"})
        calls = []
        if turn[0] in ("tool", "submit"):
            name, args = ("submit_suggestion", turn[1]) if turn[0] == "submit" else (turn[1], turn[2])
            fn = type("F", (), {"name": name, "arguments": json.dumps(args)})()
            calls = [type("T", (), {"id": f"call_{len(self.requests)}", "function": fn})()]
        msg = type("M", (), {"content": turn[1] if turn[0] == "text" else None, "tool_calls": calls})()
        usage = type("U", (), {"total_tokens": self.tokens})()
        return type("R", (), {"choices": [type("Ch", (), {"message": msg})()], "usage": usage})()
