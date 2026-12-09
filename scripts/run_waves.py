"""Work through several Phase 4 waves in order on one GPU, each at its own code version (DECISIONS I39, I40).

  python scripts/run_waves.py --wave /kaggle/working/w/phase4-wave1 configs/experiment/queue_p4_wave1.yaml \
      --wave /kaggle/working/w/phase4-wave2 configs/experiment/queue_p4_wave2.yaml \
      --hf-repo tasbid66/clinguard-runs --work-dir /kaggle/working/runs --hours 11

A run refuses to resume at another code commit (run_job), so a run started under the wave-1 tag (the cross-account
hand-over run) must be finished from a wave-1 checkout. Each --wave names a checkout (e.g. a git worktree at that
wave's tag) and the queue file inside it; this script runs that checkout's own scripts/run_queue.py from inside it,
one wave after the other, with whatever is left of the time budget. A wave with nothing free for this account ends
at once, so finished waves cost a few seconds.
"""
import argparse
import os
import subprocess
import sys
import time


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--wave", nargs=2, action="append", required=True, metavar=("CHECKOUT", "QUEUE"))
    p.add_argument("--hours", type=float, default=11.0)
    p.add_argument("--min-hours", type=float, default=0.5, help="start no further wave with less time left")
    a, rest = p.parse_known_args(argv)               # the rest (--hf-repo, --work-dir, ...) goes to run_queue.py
    start, codes = time.monotonic(), []
    for checkout, queue in a.wave:
        left = a.hours - (time.monotonic() - start) / 3600
        if left < a.min_hours:
            print(f"### {queue}: not started, {left:.1f} h left", flush=True)
            break
        print(f"### {queue} at {checkout}, {left:.1f} h left", flush=True)
        rc = subprocess.call([sys.executable, os.path.join(checkout, "scripts", "run_queue.py"), "--queue", queue,
                              "--hours", f"{left:.3f}", *rest], cwd=checkout)
        codes.append(rc)
        print(f"### {queue}: exit {rc}", flush=True)
    return codes


if __name__ == "__main__":
    sys.exit(max(main(), default=0))
