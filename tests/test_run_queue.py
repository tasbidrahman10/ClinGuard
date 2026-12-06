"""scripts/run_queue.py (DECISIONS I39, I40): which job a session may take, and a cross-account handover of a
3-hospital FedAvg run with the diagnosis prompt and pinned spotter files, end to end on the tiny model."""
import hashlib
import importlib.util
import json
import os
from datetime import datetime, timedelta, timezone

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOW = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)


def _queue_module():
    spec = importlib.util.spec_from_file_location("run_queue", os.path.join(ROOT, "scripts", "run_queue.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _lease(status, account, minutes):
    return dict(status=status, holder=dict(account=account, session="x"),
                expires=(NOW + timedelta(minutes=minutes)).isoformat())


def test_decide_rules():
    q = _queue_module()
    plain, ho = {"config": "c"}, {"config": "h", "handover": {"first": "tas", "stop_after_round": 4}}
    d = lambda job, lease=None, rounds=0, rc=None, acct="tas", mate=None: q.decide(job, lease, rounds, rc, acct, "abc", mate, NOW)
    assert d(plain) == (True, [])
    assert d(plain, _lease("finished", "x", -60))[0] is False
    assert d(plain, _lease("running", "x", 30)) == (False, "running on x")          # a live session holds it
    assert d(plain, _lease("running", "x", -1)) == (True, [])                         # its session died long ago
    assert d(plain, _lease("paused", "x", 0), rounds=3) == (True, [])
    assert d(plain, rc="def")[0] is False                                             # started at another commit
    assert d(ho) == (True, ["--stop-after-round", "4"])                               # first part: only `first`
    assert d(ho, acct="mate")[0] is False
    assert d(ho, _lease("paused", "tas", 0), rounds=3) == (True, ["--stop-after-round", "4"])   # first part crashed
    paused = _lease("paused", "tas", 0)
    assert d(ho, paused, rounds=5, acct="mate") == (False, "handover: no teammate has passed the access check yet")
    assert d(ho, paused, rounds=5, acct="tas", mate="mate")[0] is False             # never the same account
    assert d(ho, paused, rounds=5, acct="late", mate="mate")[0] is False            # only the first to pass
    assert d(ho, paused, rounds=5, acct="mate", mate="mate") == (True, [])


def test_first_teammate_is_the_earliest_access_check(tmp_path):
    from clinguard.utils.hf_sync import LocalStore
    q = _queue_module()
    store = LocalStore(str(tmp_path))
    assert q.first_teammate(store, "tas") is None
    for user, t in (("late", "2026-12-08T10:05:00+00:00"), ("tas", "2026-12-08T09:00:00+00:00"),
                    ("mate", "2026-12-08T10:01:00+00:00")):
        store.write_bytes(f"access/{user}.json", json.dumps(dict(hf_user=user, checked_utc=t)).encode(), user)
    assert q.first_teammate(store, "tas") == "mate"


def test_handover_of_a_federated_run_through_the_queue(tiny, iu_data, tmp_path, monkeypatch):
    from clinguard.data import dataset
    from clinguard.eval.metrics import CHEXBERT_CLASSES, NEG, POS
    from clinguard.model import load, lora
    from clinguard.utils.hf_sync import LocalStore
    monkeypatch.chdir(ROOT)
    fresh, _ = tiny
    raw, images = iu_data
    q = _queue_module()
    store_dir = str(tmp_path / "store")
    store = LocalStore(store_dir)
    a_path = str(tmp_path / "a.safetensors")
    a_sha = lora.save_lora_a(lora.apply_fixed_basis_lora(fresh()), a_path)
    store.upload_files({"shared/a.safetensors": a_path}, "A file")
    findings = list(dataset.HINT_WORDS)
    paths = {"train": "labels/chexbert_train.json", "calibration": "labels/chexbert_calibration.json",
             "development": "diagnostics/dev_ref_labels_chexbert.json"}
    for role, path in paths.items():
        uids = [e.uid for s in "ABC" for e in dataset.load_examples(raw, images, "manifests", "skew_v1", s, role)]
        lab = {}
        for k, u in enumerate(uids):
            row = [""] * len(CHEXBERT_CLASSES)
            for j, f in enumerate(findings):
                row[CHEXBERT_CLASSES.index(f)] = POS if (k + j) % 4 == 0 else NEG
            lab[u] = row
        store.write_bytes(path, json.dumps(lab).encode(), role)
        if role == "development":
            preds = json.dumps(dict(findings=findings, development={u: (["Cardiomegaly"] if k % 2 else [])
                                                                    for k, u in enumerate(uids)})).encode()
            store.write_bytes("classifier/f/predictions.json", preds, "spotter")
    sha = lambda p: hashlib.sha256(store.read_bytes(p)).hexdigest()
    cfg = dict(method="q_fedavg", partition="skew_v1", sites=["A", "B", "C"], seed=11,
               model=dict(name=load.TINY_MODEL_ID, revision=load.TINY_MODEL_REVISION, pixels=112 * 112,
                          micro_batch=2, grad_accum=1, lr=1e-2, warmup_steps=1, quant="none"),
               engine=dict(H=1, total_steps_per_site=2, eta_out=1.0, mu=0.0, weighting="fixed_q",
                           reset_inner_state=True),
               lora=dict(a_file="shared/a.safetensors", a_sha256=a_sha),
               diagnosis_prompt=dict(findings=findings, train_labels=paths["train"], calib_labels=paths["calibration"],
                                     predictions="classifier/f/predictions.json",
                                     predictions_sha256=sha("classifier/f/predictions.json"),
                                     oracle_labels=paths["development"], oracle_sha256=sha(paths["development"])),
               eval=dict(dev_sites=["A"], gen_batch=2, max_new_tokens=4), limits=dict(train=4, calib=2, dev=2))
    cfg_path = tmp_path / "fedavg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    queue = tmp_path / "queue.yaml"
    queue.write_text(yaml.safe_dump(dict(jobs=[dict(config=str(cfg_path), hours=0.1,
                                                    handover=dict(first="tas", stop_after_round=0))])))
    rid = q.rj.run_id_for(cfg)
    lease = lambda: json.loads(store.read_bytes(f"runs/{rid}/LEASE.json"))
    rounds = lambda: store.read_bytes(f"runs/{rid}/rounds.jsonl").decode().splitlines()
    go = lambda acct: q.main(["--queue", str(queue), "--store-dir", store_dir, "--account", acct,
                              "--work-dir", str(tmp_path / f"w_{acct}"), "--hours", "1"])

    assert go("mate") == []                                        # the first part belongs to `tas`
    assert go("tas") == [(rid, 0)]
    assert lease()["status"] == "paused" and lease()["holder"]["account"] == "tas" and len(rounds()) == 1
    assert go("tas") == [] and go("mate") == []                    # tas may not continue; mate has no access check
    for user, t in (("mate", "2026-12-08T10:01:00+00:00"), ("late", "2026-12-08T10:05:00+00:00")):
        store.write_bytes(f"access/{user}.json", json.dumps(dict(hf_user=user, checked_utc=t)).encode(), user)
    assert go("late") == []                                        # only the first teammate to pass
    assert go("mate") == [(rid, 0)]
    assert lease()["status"] == "finished" and lease()["holder"]["account"] == "mate" and len(rounds()) == 2
    w = json.loads(rounds()[-1])["weights"]
    assert set(w) == {"A", "B", "C"} and abs(sum(w.values()) - 1) < 1e-9
    for folder, pin in (("generations", "predictions_sha256"), ("generations_oracle", "oracle_sha256")):
        rows = [json.loads(x) for x in store.read_bytes(f"runs/{rid}/{folder}/dev_A.jsonl").decode().splitlines()]
        assert len(rows) == 2 and all(r["hint_source"]["sha256"] == cfg["diagnosis_prompt"][pin] for r in rows)
    assert go("mate") == []                                        # finished: nothing left
