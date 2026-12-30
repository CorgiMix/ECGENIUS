"""Run the Hermes ECG doctor: one new session per ECG and finding -> one line per answer in a JSONL file.

Runs in the Hermes Python environment. Start it with the launcher:
  ./scripts/run_in_hermes.ps1 scripts/run_hermes.py --cache results/dry_run/cache_fold8.json --run test1 --limit 5 --dry-run

Hermes sees: the finding's SKILL.md, the measurements, and its two tools. It never sees a label, and this
script never reads one: scoring happens later, in the project .venv.
Stopped runs can be started again with the same command: answers already in the file are kept.
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
TOOLS = {"ecgfounder", "decide"}
NOT_MEASUREMENTS = {"ecg_id", "finding", "ecgfounder_prob", "ecgfounder_is_placeholder", "decide_prob", "decision_model"}

SYSTEM = """You are a careful ECG doctor. You evaluate ONE ECG for ONE finding: {finding}.

Your instructions for this finding:
{skill}

Measurements of ECG {ecg_id}:
{measurements}
"not measurable" means the value could not be computed. It is not evidence for or against the finding.

Steps:
1. Call ecgfounder with ecg_id {ecg_id}. It returns a neural network's probability for each finding.
2. Call decide with ecg_id {ecg_id} and finding "{finding}". It returns a second model's probability.
3. Weigh the measurements and both probabilities, following your instructions.
4. If the evidence conflicts or is borderline, answer not_sure: a cardiologist will then read this ECG.

First give your reason in one or two sentences. Then end with exactly these two lines:
verdict: <yes|no|not_sure>
probability: <your probability from 0 to 1 that the finding is present>
"""
# US dollars per million tokens: input, cached input, output (aistudio.google.com/docs/pricing, 28 December 2026).
# Counted here because Hermes 1.0.4 has no price for Helium: it could report $0 and never reach the cost limit.
PRICES = {"gemini-helium": (1.50, 0.075, 7.50), "gemini-4-hydrogen": (1.50, 0.075, 7.50), "gemini-4-neon": (3.00, 0.15, 15.00),
          "gpt-6.2-sol": (2.00, 0.10, 10.00)}
RETRY = "I could not read your answer. End with exactly two lines:\nverdict: <yes|no|not_sure>\nprobability: <number from 0 to 1>"


def parse_answer(text: str):
    """(verdict, probability); None for a part that is missing or not valid."""
    text = text.replace("*", "").replace("`", "")
    v = re.findall(r"^\s*verdict\s*[:=]\s*(yes|not[_ ]sure|no)\s*\.?\s*$", text, re.I | re.M)
    p = re.findall(r"^\s*probability\s*[:=]\s*(\d*\.?\d+)\s*\.?\s*$", text, re.I | re.M)
    prob = float(p[-1]) if p else None
    if prob is not None and not 0 <= prob <= 1:
        prob = None
    return (v[-1].lower().replace(" ", "_") if v else None), prob


def text_of(content) -> str:
    if isinstance(content, list):
        return " ".join(c.get("text", "") if isinstance(c, dict) else str(c) for c in content)
    return str(content or "")


def last_answer(messages) -> str:
    return next((text_of(m.get("content")) for m in reversed(messages)
                 if m.get("role") == "assistant" and m.get("content")), "")


def tools_that_answered(messages) -> set:
    """Names of the tools that were called and returned a value (an error does not count)."""
    names, ok = {}, set()
    for m in messages:
        for call in m.get("tool_calls") or []:
            names[call.get("id")] = call.get("function", {}).get("name")
        if m.get("role") == "tool" and '"error"' not in text_of(m.get("content")) \
                and "is not the active session ECG" not in text_of(m.get("content")):
            ok.add(names.get(m.get("tool_call_id")))
    return ok


def usage(agent, model: str) -> dict:
    """Tokens used by this session and their cost. Cache writes are charged as normal input."""
    n = {k: int(getattr(agent, f"session_{k}_tokens", 0) or 0) for k in ("input", "cache_read", "cache_write", "output", "reasoning")}
    price_in, price_cached, price_out = PRICES[model]
    cost = ((n["input"] + n["cache_write"]) * price_in + n["cache_read"] * price_cached + n["output"] * price_out) / 1e6
    return {"tokens": n, "cost_usd": round(max(cost, float(getattr(agent, "session_estimated_cost_usd", 0) or 0)), 6)}


def build_prompt(entry: dict, skill: str) -> str:
    measurements = {k: v for k, v in entry.items() if k not in NOT_MEASUREMENTS}
    return SYSTEM.format(finding=entry["finding"], ecg_id=entry["ecg_id"], skill=skill.strip(),
                         measurements=json.dumps(measurements, indent=1))


def evaluate(entry: dict, skill: str, make_agent, model: str) -> dict:
    """One ECG, one finding, one new session. A second try is made in the same session if needed."""
    os.environ["ECG_SESSION_ID"] = str(entry["ecg_id"])          # the tools refuse any other ECG
    agent, start = make_agent(build_prompt(entry, skill)), time.time()
    task = f"ecg_{entry['ecg_id']}_{entry['finding']}"
    messages = agent.run_conversation(f"Evaluate ECG {entry['ecg_id']} for {entry['finding']}.", task_id=task).get("messages", [])
    verdict, prob = parse_answer(last_answer(messages))
    if verdict is None or prob is None:
        messages = agent.run_conversation(RETRY, conversation_history=messages, task_id=task).get("messages", [])
        verdict, prob = parse_answer(last_answer(messages))
    failed = verdict is None or prob is None
    return {"ecg_id": entry["ecg_id"], "finding": entry["finding"],
            "verdict": "failed" if failed else verdict, "hermes_prob": None if failed else prob,
            "ecgfounder_prob": entry["ecgfounder_prob"], "decide_prob": entry["decide_prob"], "model": model,
            "both_tools_called": TOOLS <= tools_that_answered(messages), "answer": last_answer(messages),
            "seconds": round(time.time() - start, 1), **usage(agent, model)}


def run(entries: list, skills: dict, out: Path, make_agent, model: str, max_cost: float) -> dict:
    done = set()
    if out.exists():
        done = {(r["ecg_id"], r["finding"]) for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())}
    todo = [e for e in entries if (e["ecg_id"], e["finding"]) not in done]
    print(f"{len(todo)} to do, {len(entries) - len(todo)} already done")
    count = {"answered": 0, "failed": 0, "cost_usd": 0.0}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        for n, e in enumerate(todo, 1):
            if count["cost_usd"] >= max_cost:
                print(f"STOPPED: the run reached its cost limit of ${max_cost:.2f} (--max-cost)")
                break
            r = evaluate(e, skills[e["finding"]], make_agent, model)
            f.write(json.dumps(r) + "\n"); f.flush()
            count["failed" if r["verdict"] == "failed" else "answered"] += 1
            count["cost_usd"] += r["cost_usd"]
            print(f"{n}/{len(todo)} ECG {r['ecg_id']} {r['finding']}: {r['verdict']} {r['hermes_prob']}  "
                  f"{r['seconds']:.0f} s  ${count['cost_usd']:.3f} so far", flush=True)
    print(f"Failed answers: {count['failed']}\nSaved: {out}")
    return count


def hermes_agent_factory():
    """(function that makes a new agent for one system prompt, model name), from the saved Hermes config."""
    sys.path.insert(0, os.environ["HERMES_REPO"])
    import hermes_bootstrap  # noqa: F401  (UTF-8 output on Windows)
    from hermes_cli.config import load_config
    from hermes_cli.runtime_provider import resolve_runtime_provider
    from run_agent import AIAgent

    model = load_config()["model"]["default"]
    if model not in PRICES:
        sys.exit(f"No price for {model!r} in PRICES, so the cost limit could not work. Add it first.")
    rt = resolve_runtime_provider(target_model=model)

    def make(system_prompt: str):
        agent = AIAgent(model=model, provider=rt.get("provider"), base_url=rt.get("base_url"), api_key=rt.get("api_key"),
                        api_mode=rt.get("api_mode"), requested_provider=rt.get("requested_provider"),
                        request_overrides=rt.get("request_overrides"), enabled_toolsets=["ecg_tools"],
                        ephemeral_system_prompt=system_prompt, skip_memory=True, skip_context_files=True,
                        skip_background_review=True, max_iterations=8, quiet_mode=True)
        if set(agent.valid_tool_names) != TOOLS:
            sys.exit(f"Hermes must have exactly the tools {sorted(TOOLS)}, but it has {sorted(agent.valid_tool_names)}")
        return agent
    return make, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True, help="JSON file made by scripts/precompute.py")
    ap.add_argument("--run", required=True, help="name of this run; answers go to results/hermes/<run>.jsonl")
    ap.add_argument("--findings", help="comma-separated; default: all findings in the cache")
    ap.add_argument("--limit", type=int, help="only the first N ECG/finding pairs")
    ap.add_argument("--skills-dir", type=Path, default=PROJECT / "skills")
    ap.add_argument("--max-cost", type=float, default=1.0, help="stop when the estimated cost reaches this many US dollars")
    ap.add_argument("--dry-run", action="store_true", help="allow placeholder ECGFounder values; output goes to results/dry_run")
    a = ap.parse_args()

    entries = json.loads(a.cache.read_text(encoding="utf-8"))
    if a.findings:
        wanted = a.findings.split(",")
        if unknown := set(wanted) - {e["finding"] for e in entries}:
            sys.exit(f"Not in the cache: {sorted(unknown)}")
        entries = [e for e in entries if e["finding"] in wanted]
    entries = entries[:a.limit]
    if any(e.get("ecgfounder_is_placeholder") for e in entries) and not a.dry_run:
        sys.exit("The ECGFounder values in this cache are placeholders (0.5). Add --dry-run to test with them.")
    skills = {f: (a.skills_dir / f / "SKILL.md").read_text(encoding="utf-8") for f in {e["finding"] for e in entries}}

    os.environ["ECG_CACHE_PATH"] = str(a.cache.resolve())         # read by the plugin when Hermes loads it
    make_agent, model = hermes_agent_factory()
    run(entries, skills, PROJECT / "results" / ("dry_run" if a.dry_run else "hermes") / f"{a.run}.jsonl",
        make_agent, model, a.max_cost)


if __name__ == "__main__":
    main()
