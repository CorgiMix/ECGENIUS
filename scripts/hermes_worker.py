"""Runs inside the Hermes environment and talks to ecg_guardian/hermes.py over stdin/stdout, one JSON per line.

in   {"id", "system", "message", "tool": true|false}   a new id starts a new session, a known id continues it
out  {"id", "text", "cost_usd", "tokens"} or {"id", "error"}; a tool call goes out as {"call": args} and waits for {"result": ...}
"""
import json
import os
import sys
import threading

pipe = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
os.dup2(2, 1); sys.stdout = sys.stderr                                # anything Hermes prints must not enter the pipe
sys.path.insert(0, os.environ["HERMES_REPO"]); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hermes_bootstrap  # noqa: E402,F401
from hermes_cli.config import load_config  # noqa: E402
from hermes_cli.runtime_provider import resolve_runtime_provider  # noqa: E402
from run_agent import AIAgent  # noqa: E402
from run_hermes import PRICES, last_answer, usage  # noqa: E402
from tools.registry import registry  # noqa: E402

SCHEMA = {"name": "test_rule", "description": "Score one formula on the shown patients: does it improve the current probability?",
          "parameters": {"type": "object", "properties": {"formula": {"type": "string", "description": "for example: max(R_aVL + S_V3 - 2.0, 0)"}}, "required": ["formula"]}}


def send(x):
    pipe.write(json.dumps(x) + "\n"); pipe.flush()


one_at_a_time = threading.Lock()


def call(args, **_):
    with one_at_a_time:
        send({"call": args}); return json.dumps(json.loads(sys.stdin.readline())["result"])


def stream(kind):
    return lambda text=None, *_, **__: send({kind: text}) if isinstance(text, str) and text else None


registry.register(name="test_rule", toolset="ecg_rules", schema=SCHEMA, handler=call, description=SCHEMA["description"])
model = os.environ.get("ECG_MODEL") or load_config()["model"]["default"]         # ECG_MODEL + ECG_PROVIDER: another model for one run
if model not in PRICES:
    sys.exit(f"no price for {model}")
rt = resolve_runtime_provider(target_model=model, **({"requested": os.environ["ECG_PROVIDER"]} if os.environ.get("ECG_PROVIDER") else {}))
sessions = {}
send({"ready": model})
for line in sys.stdin:
    job = json.loads(line)
    try:
        if job["id"] not in sessions:
            own = job["tool"] if isinstance(job.get("tool"), dict) else None                 # a tool described by the project
            if own:
                registry.register(name=own["name"], toolset="ecg_own", schema=own, handler=call, description=own["description"])
            agent = AIAgent(model=model, provider=rt.get("provider"), base_url=rt.get("base_url"), api_key=rt.get("api_key"), api_mode=rt.get("api_mode"),
                            requested_provider=rt.get("requested_provider"), request_overrides=rt.get("request_overrides"),
                            enabled_toolsets=["ecg_own"] if own else ["ecg_rules"] if job.get("tool") else [], ephemeral_system_prompt=job["system"], skip_memory=True,
                            skip_context_files=True, skip_background_review=True, max_iterations=14, quiet_mode=True,
                            **({"reasoning_config": {"enabled": True, "effort": job["effort"]}} if job.get("effort") else {}),
                            **({"stream_delta_callback": stream("delta"), "reasoning_callback": stream("thinking")} if job.get("stream") else {}))
            want = {own["name"]} if own else {"test_rule"} if job.get("tool") else set()
            if set(agent.valid_tool_names) != want:
                raise RuntimeError(f"expected the tools {want}, Hermes has {sorted(agent.valid_tool_names)}")
            sessions[job["id"]] = [agent, []]
        agent, history = sessions[job["id"]]
        messages = agent.run_conversation(job["message"], conversation_history=history or None, task_id=f"ecg_{job['id']}").get("messages", [])
        sessions[job["id"]][1] = messages
        send({"id": job["id"], "text": last_answer(messages), **usage(agent, model)})
    except Exception as e:  # noqa: BLE001
        send({"id": job["id"], "error": f"{type(e).__name__}: {e}"})
