"""Work through a queue of runs on one GPU (plan section 4.1; DECISIONS I39, I40).

  python scripts/run_queue.py --queue configs/experiment/queue_p4_wave1.yaml --hf-repo tasbid66/clinguard-runs \
      --work-dir /kaggle/working/runs --hours 11

All three Kaggle accounts run the same notebook, and each GPU runs one copy of this script. It takes the first job
in the queue that is free for this account, runs scripts/run_job.py on it in a fresh process, and repeats until no
job is left that fits in the time budget (--hours, counted from the start of this script). A job is free when its
run is not finished, no live session holds its lease, and it was not started at another code commit (run_job
refuses to resume on another one). The lease makes this safe when several sessions pick from one queue at once: a
session that grabs a run another one has just taken is refused and moves on. A job that fails is not retried in
the same session; a run whose session died stays leased until its lease expires (13 hours after the last upload;
run_job --takeover ends that early, by hand).

handover: {first: <HF user>, stop_after_round: k} (decision I40): rounds 0..k run only on account `first`, which
then stops (lease paused); the remaining rounds and the reports run only on the teammate who passed the access
check first (notebooks/access_check.ipynb: the earliest access/<user>.json in the store other than `first`).
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import run_job as rj  # noqa: E402
from clinguard.utils import hf_sync  # noqa: E402


def first_teammate(store, exclude):
    """The account whose access check is the earliest in the store, other than `exclude`; None if there is none."""
    checks = []
    for path in store.list("access/"):
        if path.endswith(".json"):
            rec = json.loads(store.read_bytes(path))
            if rec.get("hf_user") and rec["hf_user"] != exclude:
                checks.append((rec["checked_utc"], rec["hf_user"]))
    return min(checks)[1] if checks else None


def decide(job, lease, rounds_done, run_commit, account, commit, handover_account=None, now=None):
    """(True, extra run_job arguments) if `account` may take the job now, else (False, reason)."""
    now = now or datetime.now(timezone.utc)
    if lease and lease["status"] == "finished":
        return False, "finished"
    if lease and lease["status"] == "running" and datetime.fromisoformat(lease["expires"]) > now:
        return False, f"running on {lease['holder']['account']}"
    if run_commit and commit and run_commit != commit:
        return False, f"started at commit {run_commit[:7]}, this checkout is {commit[:7]}"
    ho = job.get("handover")
    if ho:
        k = ho["stop_after_round"]
        if rounds_done <= k:
            if account != ho["first"]:
                return False, f"handover: rounds 0-{k} run on {ho['first']}"
            return True, ["--stop-after-round", str(k)]
        if handover_account is None:
            return False, "handover: no teammate has passed the access check yet"
        if account != handover_account:
            return False, f"handover: the rest runs on {handover_account}"
    return True, []


def job_state(store, run_id):
    """(LEASE.json record or None, rounds completed in the store, code commit of run.json or None)."""
    remote = f"runs/{run_id}"
    lease = hf_sync.read_json(store, f"{remote}/LEASE.json")
    meta = hf_sync.read_json(store, f"{remote}/run.json")
    rounds = 0
    if store.exists(f"{remote}/rounds.jsonl"):
        rounds = sum(1 for line in store.read_bytes(f"{remote}/rounds.jsonl").decode().splitlines() if line.strip())
    return lease, rounds, (meta or {}).get("code_commit")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--queue", required=True, help="YAML: jobs: [{config, hours, handover (optional)}]")
    p.add_argument("--hf-repo")
    p.add_argument("--store-dir", help="local folder standing in for the HF repo (tests)")
    p.add_argument("--account", default=None, help="who is running (default: the HF user name)")
    p.add_argument("--work-dir", default="runs_work")
    p.add_argument("--hours", type=float, default=11.0, help="start no job expected to end after this many hours")
    p.add_argument("--dry-run", action="store_true", help="print what would run, run nothing")
    p.add_argument("run_job_args", nargs="*", help="passed on to run_job.py after '--'")
    a = p.parse_args(argv)
    if bool(a.hf_repo) == bool(a.store_dir):
        p.error("give exactly one of --hf-repo and --store-dir")
    store = hf_sync.HFStore(a.hf_repo) if a.hf_repo else hf_sync.LocalStore(a.store_dir)
    account = a.account or (store.api.whoami()["name"] if a.hf_repo else "local")
    commit = rj.git_commit()
    with open(a.queue, encoding="utf-8") as f:
        jobs = yaml.safe_load(f)["jobs"]
    store_args = ["--hf-repo", a.hf_repo] if a.hf_repo else ["--store-dir", a.store_dir]
    start, tried, ran = time.monotonic(), set(), []
    print(f"queue {a.queue}: {len(jobs)} jobs | account {account} | commit {commit} | budget {a.hours} h", flush=True)
    while True:
        left = a.hours - (time.monotonic() - start) / 3600
        picked = None
        for job in jobs:
            if job["config"] in tried:
                continue
            run_id = rj.run_id_for(rj.load_config(job["config"]))
            lease, rounds, run_commit = job_state(store, run_id)
            mate = first_teammate(store, job["handover"]["first"]) if job.get("handover") else None
            ok, info = decide(job, lease, rounds, run_commit, account, commit, mate)
            if ok and job.get("hours", 0) > left:
                ok, info = False, f"needs ~{job['hours']} h, {left:.1f} h left"
            print(f"  {run_id}: {'TAKE ' + (' '.join(info) or 'full run') if ok else info}", flush=True)
            if ok:
                picked = (job, run_id, info)
                break
        if picked is None or a.dry_run:
            break
        job, run_id, extra = picked
        tried.add(job["config"])
        cmd = [sys.executable, os.path.join(HERE, "run_job.py"), "--config", job["config"], *store_args,
               "--work-dir", a.work_dir, *(["--account", a.account] if a.account else []), *extra, *a.run_job_args]
        print(f"=== {run_id}: start ({' '.join(extra) or 'full run'}), {left:.1f} h left", flush=True)
        t0 = time.monotonic()
        rc = subprocess.call(cmd)
        ran.append((run_id, rc))
        print(f"=== {run_id}: exit {rc} after {(time.monotonic() - t0) / 60:.0f} min", flush=True)
    print(f"queue done for this session: {ran or 'nothing to run'}", flush=True)
    return ran


if __name__ == "__main__":
    main()
