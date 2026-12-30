"""What the agent remembers: every answer of the cardiologist, one JSON line each. Also its training material."""

import json
from pathlib import Path


class Memory:
    def __init__(self, path: Path, read_only: bool = False):
        self.path, self.read_only = path, read_only
        self.rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []

    def add(self, ecg_id: int, finding: str, p: float, second: float | None, answer: str):
        if self.read_only:
            return
        row = {"ecg_id": int(ecg_id), "finding": finding, "p": round(p, 3),
               "second": None if second is None else round(second, 3), "answer": answer}
        # one row per ECG and finding: asking again replaces the old answer
        same = [r for r in self.rows if (r["ecg_id"], r["finding"]) == (row["ecg_id"], finding)]
        if same:
            self.rows = [r for r in self.rows if r not in same] + [row]
            self.path.write_text("".join(json.dumps(r) + "\n" for r in self.rows))
        else:
            self.rows.append(row)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                f.write(json.dumps(row) + "\n")

    def recall(self, finding: str, p: float, second: float | None = None, width: float = 0.15) -> dict:
        """How the cardiologist answered on similar past doubts about this finding."""
        near = [r for r in self.rows if r["finding"] == finding and r["answer"] in ("yes", "no") and abs(r["p"] - p) <= width]
        if second is not None:
            near = [r for r in near if r["second"] is not None and (r["second"] > 0.5) == (second > 0.5)]
        yes = sum(r["answer"] == "yes" for r in near)
        return {"similar_past_cases": len(near), "cardiologist_said_yes": yes, "cardiologist_said_no": len(near) - yes}
