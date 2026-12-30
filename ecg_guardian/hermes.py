"""Talk to Hermes from the project: starts scripts/hermes_worker.py in the Hermes environment."""
import json
import os
import subprocess
from pathlib import Path

from .config import PROJECT_DIR

REPO = Path(os.environ.get("HERMES_AGENT_DIR", Path.home() / "dev" / "hermes-agent"))


class Hermes:
    def __init__(self, log: Path, model: str = ""):
        log.parent.mkdir(parents=True, exist_ok=True); self.log = log.open("w", encoding="utf-8"); self.cost = {}
        env = {**os.environ, "HERMES_HOME": str(PROJECT_DIR / ".hermes"), "HERMES_REPO": str(REPO), "PYTHONUTF8": "1"}
        env |= {"ECG_MODEL": model, "ECG_PROVIDER": "openai-api"} if model.startswith("gpt-") else {}
        env.pop("VIRTUAL_ENV", None); env.pop("PYTHONPATH", None)
        self.p = subprocess.Popen([str(REPO / ".venv/Scripts/python.exe"), str(PROJECT_DIR / "scripts/hermes_worker.py")], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=self.log, text=True, encoding="utf-8", env=env, cwd=PROJECT_DIR)
        self.model = self._read()["ready"]

    def _read(self) -> dict:
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError(f"Hermes stopped. See {self.log.name}")
        return json.loads(line)

    def _write(self, x):
        self.p.stdin.write(json.dumps(x) + "\n"); self.p.stdin.flush()

    def ask(self, session: str, message: str, system: str = "", tool=None, live=None, schema: dict | None = None, effort: str = "") -> str:
        """tool: a function that receives the tool call's arguments and returns the result; schema describes it (without schema it is test_rule).
        live: a function (kind, text) that receives the answer ("delta") and thinking summary ("thinking") while they are written."""
        self._write({"id": session, "system": system, "message": message, "tool": (schema or True) if tool else False, "effort": effort, "stream": live is not None})
        while not {"id"} & set(r := self._read()):
            if "call" in r:
                self._write({"result": tool(r["call"])})
            else:
                live(*next(iter(r.items())))
        if "error" in r:
            raise RuntimeError(r["error"])
        self.cost[session] = r["cost_usd"]; self.tokens = r["tokens"]                 # a session's cost is cumulative
        return r["text"]

    @property
    def total(self) -> float:
        return sum(self.cost.values())

    def close(self):
        self.p.stdin.close(); self.p.wait(timeout=30); self.log.close()
