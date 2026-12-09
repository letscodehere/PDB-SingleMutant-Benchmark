"""
Supervisor for resumable stages on a memory-constrained host.

Stages 5, 8 and 9 are resumable: each records completed work and skips it on a
re-run.  On a machine where free RAM is small and fluctuating (other
applications competing), a worker can be hard-killed by the OS with no Python
traceback.  Rather than lowering parallelism until the slowest configuration is
guaranteed to survive, this supervisor simply restarts the stage until it
reports success, and gives up only if an attempt makes no progress at all.

Usage
-----
  python src/util_supervise.py --progress-file data/interim/pairs_annotated.jsonl \
      -- python -I -u src/s05_annotate_pairs.py --workers 2
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import time


def count_lines(path: pathlib.Path) -> int:
    if not path.exists():
        return 0
    with path.open("rb") as fh:
        return sum(1 for _ in fh)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--progress-file", required=True,
                    help="file whose line count measures progress")
    ap.add_argument("--max-attempts", type=int, default=40)
    ap.add_argument("--sleep", type=float, default=5.0)
    ap.add_argument("command", nargs=argparse.REMAINDER)
    args = ap.parse_args()

    cmd = args.command
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("[supervise] no command given")
        return 2

    progress = pathlib.Path(args.progress_file)
    stalled = 0
    for attempt in range(1, args.max_attempts + 1):
        before = count_lines(progress)
        print(f"[supervise] attempt {attempt}: {before} records done", flush=True)
        proc = subprocess.run(cmd)
        after = count_lines(progress)
        gained = after - before
        print(f"[supervise] attempt {attempt} exited {proc.returncode}, "
              f"+{gained} records (total {after})", flush=True)

        if proc.returncode == 0:
            print("[supervise] stage completed successfully")
            return 0
        if gained <= 0:
            stalled += 1
            if stalled >= 3:
                print("[supervise] three consecutive attempts made no "
                      "progress; stopping so the real error is visible")
                return 1
        else:
            stalled = 0
        time.sleep(args.sleep)

    print(f"[supervise] gave up after {args.max_attempts} attempts")
    return 1


if __name__ == "__main__":
    sys.exit(main())
