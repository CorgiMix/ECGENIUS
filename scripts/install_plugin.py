"""Copy the ECG tools plugin to %HERMES_HOME%/plugins/ecg_tools.

Run this script from the workspace root whenever the plugin files change:
    python scripts/install_plugin.py
"""
import os
import shutil
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent
SRC = WORKSPACE / "scripts" / "ecg_tools_plugin"
HERMES_HOME = Path(os.environ.get("HERMES_HOME", r"C:\KIRO-project\hermes-home"))
DST = HERMES_HOME / "plugins" / "ecg_tools"


def install() -> None:
    if not SRC.is_dir():
        print(f"ERROR: source directory not found: {SRC}", file=sys.stderr)
        sys.exit(1)

    HERMES_HOME.mkdir(parents=True, exist_ok=True)
    (HERMES_HOME / "plugins").mkdir(exist_ok=True)

    if DST.exists():
        shutil.rmtree(DST)

    shutil.copytree(SRC, DST)
    print(f"Installed: {SRC}  ->  {DST}")


if __name__ == "__main__":
    install()
