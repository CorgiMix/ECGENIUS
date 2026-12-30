"""Draw the example pictures of every finding. Free. Output: results/examples/<finding>/, and one overview per finding"""
import io
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecg_guardian import examples as ex  # noqa: E402
from ecg_guardian.config import RESULTS_DIR  # noqa: E402

c = ex.choose()
for f in c:
    pics = [Image.open(io.BytesIO(b)).convert("RGB") for _, b in ex.example_pictures(f)]; print(f, [p.size for p in pics][:2], [(r["ecg_id"], r["text"]) for r in c[f]], flush=True)
    cols = [pics[:4], pics[4:]]; w = max(p.width for p in pics) + 20; sheet = Image.new("RGB", (2 * w, max(sum(p.height for p in q) for q in cols)), "white")
    for k, q in enumerate(cols):
        y = 0
        for p in q:
            sheet.paste(p, (k * w, y)); y += p.height
    sheet.save(RESULTS_DIR / "examples" / f"{f}.png")
