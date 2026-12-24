"""Smoke test: does Hermes call both ECG tools and give a readable answer?

Start it with scripts/run_smoke.ps1. It runs in the Hermes Python environment
and uses the provider and model saved by `hermes model`. The ECG is made up.
"""
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

HERMES_REPO = Path(os.environ.get("HERMES_REPO", r"C:\KIRO-project\hermes-agent"))
sys.path.insert(0, str(HERMES_REPO))
try:
    import hermes_bootstrap  # noqa: F401  (UTF-8 output on Windows)
except ModuleNotFoundError:
    pass

NAMES = ("qrs_ms", "pr_ms", "axis_deg", "v1_late_r", "st_mv", "rr_cv")
VALUES = dict(zip(NAMES, (90.0, 230.0, 30.0, 0.05, -0.02, 0.04)))
PROBS = {f: (0.13, 0.19) for f in (
    "af", "pvc", "pac", "brady", "tachy", "sinus_arrhythmia", "clbbb", "crbbb", "irbbb", "avb1", "lafb",
    "imi", "asmi", "ami", "lvh", "isch", "std")}
PROBS["avb1"], PROBS["std"] = (0.81, 0.77), (0.24, 0.28)
CACHE = [{"ecg_id": 1, "finding": f, "ecgfounder_prob": e, "decide_prob": d, **VALUES}
         for f, (e, d) in PROBS.items()]

SYSTEM_PROMPT = """You evaluate one ECG for one finding: 1st-degree AV block (avb1).
Definition: the PR interval is longer than 200 ms.
Measurements of ECG 1: {measurements}

1. Call ecgfounder with ecg_id 1.
2. Call decide with ecg_id 1 and finding "avb1".
3. Weigh the measurements and both probabilities. If they disagree, answer not_sure.

End with exactly these two lines:
verdict: <yes|no|not_sure>
probability: <number from 0 to 1>
"""


def parse_answer(text):
    text = text.replace("*", "").replace("`", "")
    v = re.findall(r"verdict\s*[:=]\s*(yes|not[_ ]sure|no)\b", text, re.I)
    p = re.findall(r"probability\s*[:=]\s*([01](?:\.\d+)?|\.\d+)", text, re.I)
    prob = float(p[-1]) if p else None
    if prob is not None and not 0 <= prob <= 1:
        prob = None
    return (v[-1].lower().replace(" ", "_") if v else None), prob


def text_of(content):
    if isinstance(content, list):
        return " ".join(c.get("text", "") if isinstance(c, dict) else str(c) for c in content)
    return str(content or "")


def main():
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(CACHE, f)
    os.environ["ECG_CACHE_PATH"] = f.name
    os.environ["ECG_SESSION_ID"] = "1"
    try:
        return run()
    finally:
        os.unlink(f.name)


def run():
    from hermes_cli.config import load_config
    from hermes_cli.runtime_provider import resolve_runtime_provider
    from run_agent import AIAgent

    saved = load_config().get("model") or {}
    model = saved.get("default", "") if isinstance(saved, dict) else str(saved)
    if not model:
        print("FAIL: no model is saved. Run `hermes model` first.")
        return 1
    rt = resolve_runtime_provider(target_model=model)
    print(f"Provider: {rt.get('provider')}   Model: {model}")

    agent = AIAgent(
        model=model, provider=rt.get("provider"), base_url=rt.get("base_url"),
        api_key=rt.get("api_key"), api_mode=rt.get("api_mode"),
        requested_provider=rt.get("requested_provider"),
        request_overrides=rt.get("request_overrides"),
        enabled_toolsets=["ecg_tools"], ephemeral_system_prompt=SYSTEM_PROMPT.format(
            measurements=json.dumps(VALUES)),
        skip_memory=True, skip_context_files=True, skip_background_review=True,
        max_iterations=8, quiet_mode=True,
    )
    available = sorted(agent.valid_tool_names)
    print(f"Tools Hermes can use: {available}")
    if not {"ecgfounder", "decide"} <= set(available):
        print("FAIL: Hermes did not load the ECG plugin.")
        return 1

    start = time.time()
    result = agent.run_conversation("Evaluate ECG 1 for avb1.", task_id="smoke_1")
    messages = result.get("messages", [])

    names, returned = {}, {}
    for m in messages:
        for tc in m.get("tool_calls") or []:
            names[tc.get("id")] = tc.get("function", {}).get("name")
        if m.get("role") == "tool":
            returned[names.get(m.get("tool_call_id"), "?")] = text_of(m.get("content"))
    final = next((text_of(m.get("content")) for m in reversed(messages)
                  if m.get("role") == "assistant" and m.get("content")), "")
    verdict, prob = parse_answer(final)

    checks = {
        "only the two ECG tools are available": available == ["decide", "ecgfounder"],
        "ecgfounder returned 0.81": "0.81" in returned.get("ecgfounder", ""),
        "decide returned 0.77": "0.77" in returned.get("decide", ""),
        "the verdict is readable": verdict is not None,
        "the probability is readable": prob is not None,
    }
    print(f"\nTools called: {sorted(set(names.values()))}")
    for name, value in returned.items():
        print(f"  {name} -> {value[:200]}")
    print(f"Verdict: {verdict}   Probability: {prob}   Time: {time.time() - start:.0f} s\n")
    for name, ok in checks.items():
        print(f"  [{'ok' if ok else 'NO'}] {name}")
    if all(checks.values()):
        print("\nPASS")
        return 0
    print("\nFAIL")
    print("Error:", result.get("error"))
    print("Last answer from Hermes:\n", final[:800])
    return 1


if __name__ == "__main__":
    sys.exit(main())
