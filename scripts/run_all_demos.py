"""Run every project demo offline and report pass/fail.

    python scripts/run_all_demos.py            # all demos
    python scripts/run_all_demos.py 05 10      # only projects whose folder starts with 05 or 10

Each demo runs in its own process with GENAI_PROVIDER=mock, so no network or keys are needed.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str]) -> int:
    demos = sorted((ROOT / "projects").glob("*/demo.py"))
    if argv:
        demos = [d for d in demos if d.parent.name.startswith(tuple(argv))]
    env = {**os.environ, "GENAI_PROVIDER": "mock", "PYTHONIOENCODING": "utf-8"}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), env.get("PYTHONPATH")]))
    failed = []
    for demo in demos:
        start = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, str(demo)],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=300,
        )
        took = time.perf_counter() - start
        ok = proc.returncode == 0
        print(f"{'PASS' if ok else 'FAIL'}  {demo.parent.name:<24} {took:5.1f}s")
        if not ok:
            failed.append(demo.parent.name)
            print("      " + (proc.stderr or proc.stdout).strip()[-1500:].replace("\n", "\n      "))
    print(f"\n{len(demos) - len(failed)}/{len(demos)} demos passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
