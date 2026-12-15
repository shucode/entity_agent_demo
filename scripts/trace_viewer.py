"""Start the local trace viewer (Phoenix) for `entity-agent run ... --trace`.

Local only: no usage telemetry, no fetching from the internet; traces are stored in work/phoenix (git-ignored).
Open http://localhost:6006 after it starts; stop it with Ctrl+C.

  .venv/Scripts/python scripts/trace_viewer.py
"""
import os
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
env = {
    **os.environ,
    "PHOENIX_TELEMETRY_ENABLED": "false",  # no usage analytics sent to the vendor
    "PHOENIX_ALLOW_EXTERNAL_RESOURCES": "false",  # no fonts / price lists / anything fetched from the internet
    "PHOENIX_HOST": "127.0.0.1",  # only this machine can open it
    "PHOENIX_WORKING_DIR": str(root / "work" / "phoenix"),
}
phoenix = Path(sys.executable).with_name("phoenix.exe" if os.name == "nt" else "phoenix")
raise SystemExit(subprocess.call([str(phoenix), "serve"], env=env))
