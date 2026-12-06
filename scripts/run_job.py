"""Run (or resume) one experiment from a YAML config, with the shared HF repo as the source of truth
(plan section 4.1).

  python scripts/run_job.py --config configs/experiment/s1_single_site_A.yaml --hf-repo tasbid66/clinguard-runs

Steps: compute the run id from the config -> take the lease (refuse if another live session holds it or the
run is finished) -> download the run folder if it exists and refuse a different code commit -> load data,
model, LoRA (shared A verified by checksum) and sites -> run the DiLoCo engine, uploading the run folder and
renewing the lease after every round -> save phi_final -> generate on the development split -> finish.
Rerunning the same command after a crash continues where the store left off.

Diagnosis prompt (decision I32), config key `diagnosis_prompt`:
  {findings, train_labels, calib_labels, predictions, oracle_labels (optional), shuffled (optional),
   extra_predictions (optional), wait_minutes (optional)}
The training and calibration prompts name each study's TRUE findings (CheXbert labels of its own report);
the development reports are written with the classifier's predictions (scripts/classify.py; waited for if
another job is still making them) into generations/, and, with oracle_labels, once more with the true
findings into generations_oracle/ (a diagnostic of whether the writer follows its prompt), and, with
shuffled: true, with each study given the predictions of another study of the same site (the list rotated by
half its length) into generations_shuffled/ (the sanity check of decision I35: the gain must come from the
study's own X-ray). `extra_predictions: {name: path}` writes one more set of development reports per entry,
into generations_<name>/, with another classifier's predictions in the same format (decision I36: each
hospital's own spotter heads). Optional `predictions_sha256` / `oracle_sha256` pin those files: a run refuses
to write reports from any other version (decision I38: one frozen spotter checkpoint for all of Phase 4).

`init_phi: {run_id, phi_sha256}` starts from a finished run's phi_final instead of zero (checked against its
SHA-256); with total_steps_per_site: 0 the run only writes reports with that model (decision I35: the session-7
writers with another classifier's predictions, no retraining).

Zero-shot is a config with total_steps_per_site: 0. Local-only training is a run with one site, eta_out 1
and mu 0 (the outer step then returns the site's own parameters).
"""
import argparse
import json
import os
import subprocess
import sys
import time

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from clinguard.utils import hf_sync  # noqa: E402
from clinguard.utils.hashing import hash_config  # noqa: E402

RUN_FILES = ("checkpoint.pt", "run.json", "rounds.jsonl")


def load_config(path):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key in ("method", "partition", "sites", "seed", "model", "engine", "lora", "eval"):
        if key not in cfg:
            raise ValueError(f"{path}: missing '{key}'")
    return cfg


def run_id_for(cfg):
    e = cfg["engine"]
    return f"{cfg['method']}_{cfg['partition']}_H{e['H']}_s{cfg['seed']}_{hash_config(cfg)[:8]}"


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       cwd=os.path.dirname(os.path.abspath(__file__))).strip()
    except Exception:                                                   # noqa: BLE001
        return None


def fetch(store, remote, work_dir, sub, sha256=None):
    """Local copy of a store file under work_dir/sub (downloaded once); checked against sha256 if given."""
    from clinguard.utils.hashing import sha256_file
    local = os.path.join(work_dir, sub, os.path.basename(remote))
    if not os.path.exists(local):
        store.download(remote, local)
    if sha256 is not None and sha256_file(local) != sha256:
        raise ValueError(f"{remote}: checksum does not match the recorded {sha256[:12]}...")
    return local


def build_model(cfg, store, work_dir):
    """(processor, model, amp_dtype) for a run config: base model, LoRA on cfg["lora"]["targets"] (default
    q/k/v/o), and the shared A matrices downloaded from the store and checked against their SHA-256.

    cfg["vision_stage"] (decision I31): a finished run whose LoRA is merged into the base weights first and
    stays frozen, e.g. the vision side taught in session 5:
      {run_id, phi_sha256, targets, a_file, a_sha256}"""
    import torch
    from clinguard.model import load, lora
    mc, vs = cfg["model"], cfg.get("vision_stage")
    quant = mc.get("quant", "nf4")
    if vs and quant == "nf4" and not mc.get("vision_fp16", False):
        raise ValueError("vision_stage needs model.vision_fp16: true (a 4-bit vision tower cannot take the merge)")
    dtype = torch.float16 if quant == "nf4" else torch.float32
    processor = load.load_processor(mc.get("name", load.MODEL_ID), mc.get("revision", load.MODEL_REVISION),
                                    image_pixels=mc["pixels"])
    model = load.load_model(mc.get("name", load.MODEL_ID), mc.get("revision", load.MODEL_REVISION), quant=quant,
                            compute_dtype=dtype, kbit_prepare=mc.get("kbit_prepare", False),
                            vision_fp16=mc.get("vision_fp16", False))
    if vs:
        from safetensors.torch import load_file
        phi_local = fetch(store, f"runs/{vs['run_id']}/phi_final.safetensors", work_dir,
                          os.path.join("stages", vs["run_id"]), vs["phi_sha256"])
        model = lora.merge_frozen_lora(model, load_file(phi_local)["phi"], fetch(store, vs["a_file"], work_dir, "shared"),
                                       vs["a_sha256"], targets=tuple(vs["targets"]))
        print(f"merged the frozen stage {vs['run_id']} ({', '.join(vs['targets'])})", flush=True)
    model = lora.apply_fixed_basis_lora(model, targets=tuple(cfg["lora"].get("targets", lora.TARGETS)))
    lora.load_lora_a(model, fetch(store, cfg["lora"]["a_file"], work_dir, "shared"), cfg["lora"]["a_sha256"])
    return processor, model, (torch.float16 if quant == "nf4" else None)


def wait_for(store, path, minutes):
    """Returns once `path` is in the store; SystemExit after `minutes`."""
    deadline = time.monotonic() + 60 * minutes
    while not store.exists(path):
        if time.monotonic() > deadline:
            raise SystemExit(f"{path} is still not in the store after {minutes} min; rerun this job once it is")
        print(f"waiting for {path}", flush=True)
        time.sleep(60)


def dev_hints(dp, store, kind):
    """({uid: hint tuple}, source record) for the development reports: kind "predictions" (the classifier),
    "oracle" (the true findings) or "extra:<name>" (dp["extra_predictions"][name], another classifier)."""
    import hashlib
    from clinguard.model.classifier import true_hint
    if kind.startswith("extra:"):
        path = dp["extra_predictions"][kind[len("extra:"):]]
    else:
        path = dp["predictions"] if kind == "predictions" else dp["oracle_labels"]
    raw = store.read_bytes(path)
    pinned = dp.get("predictions_sha256" if kind == "predictions" else "oracle_sha256" if kind == "oracle" else None)
    if pinned and hashlib.sha256(raw).hexdigest() != pinned:     # frozen spotter / labels (decision I38)
        raise SystemExit(f"{path}: SHA-256 {hashlib.sha256(raw).hexdigest()[:12]}... is not the pinned {pinned[:12]}...")
    data = json.loads(raw)
    if kind != "oracle":
        if data["findings"] != list(dp["findings"]):
            raise SystemExit(f"{path} names {data['findings']}, the config {dp['findings']}")
        hints = {u: tuple(f) for u, f in data["development"].items()}
    else:
        hints = {u: true_hint(v, dp["findings"]) for u, v in data.items()}
    return hints, dict(path=path, sha256=hashlib.sha256(raw).hexdigest())


def with_hints(examples, hints, what):
    from dataclasses import replace
    missing = [e.uid for e in examples if e.uid not in hints]
    if missing:
        raise SystemExit(f"{what}: no findings for {len(missing)} studies, e.g. {missing[0]}")
    return [replace(e, hint=tuple(hints[e.uid])) for e in examples]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--hf-repo", help="private HF model repo (token from HF_TOKEN)")
    p.add_argument("--store-dir", help="local folder standing in for the HF repo (tests)")
    p.add_argument("--account", default=None, help="who is running (default: the HF user name)")
    p.add_argument("--takeover", action="store_true", help="take an unexpired lease from a session known to be dead")
    p.add_argument("--work-dir", default="runs_work")
    p.add_argument("--raw-dir", default="data/raw/iu_xray")
    p.add_argument("--images-dir", default="data/raw/iu_xray/images/images_normalized")
    p.add_argument("--manifest-dir", default="manifests")
    p.add_argument("--stop-after-round", type=int, default=None, help="stop early (resume tests)")
    p.add_argument("--upload-every-min", type=float, default=15.0,
                   help="upload the run folder at most this often (plus the final round and a deliberate stop)")
    a = p.parse_args(argv)
    if bool(a.hf_repo) == bool(a.store_dir):
        p.error("give exactly one of --hf-repo and --store-dir")

    cfg = load_config(a.config)
    run_id = run_id_for(cfg)
    store = hf_sync.HFStore(a.hf_repo) if a.hf_repo else hf_sync.LocalStore(a.store_dir)
    account = a.account or (store.api.whoami()["name"] if a.hf_repo else "local")
    commit = git_commit()
    remote = f"runs/{run_id}"
    print(f"run {run_id} | account {account} | commit {commit}", flush=True)

    lease = hf_sync.Lease(store, run_id, hf_sync.holder_identity(account), commit)
    try:
        lease.acquire(takeover=a.takeover)
    except hf_sync.RunFinished:
        print(f"{run_id} is already finished; nothing to do")
        return run_id

    out_dir = os.path.join(a.work_dir, run_id)
    os.makedirs(out_dir, exist_ok=True)
    remote_meta = hf_sync.read_json(store, f"{remote}/run.json")
    if remote_meta is not None:
        if remote_meta.get("code_commit") != commit:
            raise SystemExit(f"refusing to resume {run_id}: it was started at commit {remote_meta.get('code_commit')}, "
                             f"this checkout is {commit}")
        for name in RUN_FILES:
            if store.exists(f"{remote}/{name}"):
                store.download(f"{remote}/{name}", os.path.join(out_dir, name))
        print("resuming from the store", flush=True)

    # Heavy imports only after the cheap checks above.
    from clinguard.data import dataset
    from clinguard.engine.runner import RunConfig, run
    from clinguard.model import params
    from clinguard.model.generate import generate_findings
    from clinguard.model.site import VLMSite
    from safetensors.torch import save_file

    m = dataset.verify_source(a.raw_dir, a.manifest_dir, cfg["partition"])
    mc, lim = cfg["model"], cfg.get("limits", {})
    processor, model, amp = build_model(cfg, store, a.work_dir)

    def examples(site, role, key):
        """A site name like "A+B+C" pools those sites' studies (a centralised diagnostic, not a federated site)."""
        ex = [e for s in site.split("+")
              for e in dataset.load_examples(a.raw_dir, a.images_dir, a.manifest_dir, cfg["partition"], s, role)]
        return ex[:lim[key]] if key in lim else ex

    objective = cfg.get("objective", "report")
    if objective not in ("report", "findings"):
        raise SystemExit(f"unknown objective '{objective}'")
    dp = cfg.get("diagnosis_prompt")
    if dp:                                                  # true findings in the training prompts (I32)
        from clinguard.data.dataset import HINT_WORDS
        from clinguard.model.classifier import true_hint
        if objective != "report" or set(dp["findings"]) - set(HINT_WORDS):
            raise SystemExit("diagnosis_prompt needs the report objective and findings from dataset.HINT_WORDS")
        true_hints = {}
        for key in ("train_labels", "calib_labels"):
            true_hints.update({u: true_hint(v, dp["findings"]) for u, v in json.loads(store.read_bytes(dp[key])).items()})
        plain_examples = examples

        def examples(site, role, key):                       # noqa: F811
            ex = plain_examples(site, role, key)
            return with_hints(ex, true_hints, f"{site} {role}") if role in ("train", "calibration") else ex
    site_kw = dict(micro_batch=mc["micro_batch"], grad_accum=mc["grad_accum"], lr=mc["lr"],
                   warmup_steps=mc["warmup_steps"], amp_dtype=amp)
    if objective == "report":
        sites = [VLMSite(s, model, processor, examples(s, "train", "train"), examples(s, "calibration", "calib"),
                         seed=cfg["seed"] * 1000 + i, **site_kw)
                 for i, s in enumerate(cfg["sites"])]
    else:                                                   # finding-sentence pairs (I30)
        from clinguard.model.finding_site import FindingSite, finding_pairs
        labels = json.loads(store.read_bytes(cfg["finding_labels"]))
        sites = []
        for i, s in enumerate(cfg["sites"]):
            pairs, table = finding_pairs(examples(s, "train", "train"), labels, seed=cfg["seed"] * 1000 + i,
                                         **cfg.get("finding_pairs", {}))
            print(f"site {s}: {len(pairs)} training pairs; " + "; ".join(
                f"{f} {t['present']}/{t['absent']}" + ("" if t["used"] else " (skipped)") for f, t in table.items()),
                flush=True)
            sites.append(FindingSite(s, model, processor, pairs, examples(s, "calibration", "calib"),
                                     seed=cfg["seed"] * 1000 + i, **site_kw))
    engine = RunConfig(**{**cfg["engine"], "seed": cfg["seed"], "method": cfg["method"]})
    extra = {k: v for k, v in cfg.items() if k not in ("engine", "seed", "method")}

    last_upload = [time.monotonic()]

    def upload(t, folder):
        """After round t: upload the run folder (one commit, together with the lease renewal) when the last
        upload is at least --upload-every-min old, at the final round, or at a deliberate stop. A crash
        therefore loses at most that much compute, while short rounds do not flood the repo with commits."""
        due = (time.monotonic() - last_upload[0] >= 60 * a.upload_every_min or t + 1 == engine.rounds
               or t == a.stop_after_round)
        if not due:
            return
        files = {f"{remote}/{n}": os.path.join(folder, n) for n in RUN_FILES if os.path.exists(os.path.join(folder, n))}
        lease.renew(files, f"{run_id}: round {t} complete")
        last_upload[0] = time.monotonic()
        print(f"round {t} uploaded", flush=True)

    phi0 = params.get_phi(params.phi_params(model))
    if cfg.get("init_phi"):                                  # a finished run's phi as the starting point (I35)
        from safetensors.torch import load_file
        ip = cfg["init_phi"]
        start = load_file(fetch(store, f"runs/{ip['run_id']}/phi_final.safetensors", a.work_dir,
                                os.path.join("init", ip["run_id"]), ip["phi_sha256"]))["phi"]
        if start.shape != phi0.shape:
            raise SystemExit(f"init_phi {ip['run_id']} has {start.numel()} entries, this model's phi {phi0.numel()}")
        phi0 = start.to(phi0.dtype)
        print(f"starting from the phi of {ip['run_id']}", flush=True)
    phi, _ = run(engine, sites, phi0, out_dir, manifest_hash=m["manifest_hash"], extra_config=extra,
                 stop_after_round=a.stop_after_round, on_round_end=upload)
    if engine.rounds == 0:                                   # zero-shot: record run.json once
        lease.renew({f"{remote}/run.json": os.path.join(out_dir, "run.json")}, f"{run_id}: run.json")
    if a.stop_after_round is not None and a.stop_after_round + 1 < engine.rounds:
        lease.pause()
        print(f"stopped after round {a.stop_after_round} as asked; lease handed back (status paused)")
        return run_id

    if not store.exists(f"{remote}/phi_final.safetensors"):
        save_file({"phi": phi.contiguous()}, os.path.join(out_dir, "phi_final.safetensors"))
        lease.renew({f"{remote}/phi_final.safetensors": os.path.join(out_dir, "phi_final.safetensors")},
                    f"{run_id}: final phi")
    params.set_phi(params.phi_params(model), phi)
    ev = cfg["eval"]
    passes = [("generations", None)]
    if dp:
        try:                                    # the classifier may still be running on the other GPU
            wait_for(store, dp["predictions"], dp.get("wait_minutes", 60))
        except SystemExit:
            lease.pause()                       # hand the lease back: a rerun continues at once
            raise
        passes = ([("generations", "predictions")] + ([("generations_oracle", "oracle")] if dp.get("oracle_labels") else [])
                  + ([("generations_shuffled", "shuffled")] if dp.get("shuffled") else [])
                  + [(f"generations_{n}", f"extra:{n}") for n in (dp.get("extra_predictions") or {})])
    for folder, kind in passes:
        hints = source = None
        for site in ev.get("dev_sites", []):
            path = f"{remote}/{folder}/dev_{site}.jsonl"
            if store.exists(path):
                continue
            dev = examples(site, "development", "dev")
            if kind:
                if hints is None:
                    hints, source = dev_hints(dp, store, "predictions" if kind == "shuffled" else kind)
                dev = with_hints(dev, hints, f"{site} development ({kind})")
                if kind == "shuffled":                       # another study's predictions, same site
                    from dataclasses import replace
                    k = len(dev) // 2
                    dev = [replace(e, hint=dev[(i + k) % len(dev)].hint) for i, e in enumerate(dev)]
            texts = generate_findings(model, processor, dev, batch_size=ev.get("gen_batch", 8),
                                      max_new_tokens=ev.get("max_new_tokens", 160))
            local = os.path.join(out_dir, folder, f"dev_{site}.jsonl")
            os.makedirs(os.path.dirname(local), exist_ok=True)
            extra_cols = (lambda e: dict(hint=list(e.hint), hint_source=source)) if kind else (lambda e: {})
            write_jsonl(local, [dict(run_id=run_id, partition=cfg["partition"], site=site, uid=e.uid, group=e.group,
                                     needs_prior=e.needs_prior, generated=t, reference=e.findings, **extra_cols(e))
                                for e, t in zip(dev, texts)])
            lease.renew({path: local}, f"{run_id}: development generations ({folder}), site {site}")
            print(f"generated {len(dev)} development reports for site {site} ({folder})", flush=True)
    lease.finish()
    print(f"{run_id} finished", flush=True)
    return run_id


if __name__ == "__main__":
    main()
