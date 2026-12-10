# ClinGuard-DiLoCo

Clinically constrained, low-communication training for multi-site chest X-ray report generation.
CSE499A/B Senior Capstone Design, North South University.
Team: Tasbid Al Rahman, Tazvir Rahat, Puja Ghosh. Supervisor: Dr. Sumaiya Tabassum Nimi.

This is research code for a study protocol, not a clinical tool. Nothing here establishes clinical
safety, diagnostic validity or privacy guarantees. "ClinGuard" is a working label.

## Where things are

| Path | What it is |
|---|---|
| `docs/IMPLEMENTATION_PLAN.md` | The plan: decisions, phases, gates, stop rules. Read section 0 first. |
| `docs/ClinGuard_DiLoCo_Research_Manual.pdf` | The study protocol the plan implements |
| `docs/DECISIONS.md` | Fixed decisions, verified assumptions, implementation choices |
| `docs/DEVIATIONS.md` | Every departure from the manual or the plan, dated |
| `docs/DATA_CARD.md` | Dataset counts, exclusions, partitions, limitations (generated) |
| `docs/RUNLOG.md` | One dated line per run or build |
| `docs/progress/` | Progress updates for the supervisor |
| `configs/data/` | Group lists and site-partition tables |
| `manifests/` | Split manifests: which study is in which site and data role |
| `src/clinguard/data/` | Ingest, cleaning, group labels, partitions, manifests, sampler |
| `src/clinguard/engine/` | DiLoCo round loop, outer step, weighting, checkpoints, cost accounting |
| `tests/` | Unit tests, including the manual's Appendix A tests |

## Status (2026-12-11)

| Phase | State |
|---|---|
| 0 Setup | Repository, tests and decision log in place. Open: private Hugging Face repo shared by the three Kaggle accounts, metric packages checked on Kaggle (G0). |
| 1 Data | **G1 passed (2026-11-20).** Manifests frozen: `skew_v1` `fba077ca06499e73`, `iid_v1` `77e5cd83bdf165f8`; all 3,199 chosen images open. |
| 2 Engine | **G2 met.** Round loop, Nesterov outer step, uniform / fixed-q / external / loss / random weighting, checkpoint and resume, byte accounting. Tests A.1, A.2, A.3, A.7 pass on toy problems. |
| 3 Model | **G3 passed (2026-11-29, session 8).** Local half done: fixed-basis LoRA, examples and batches, the model-backed site, generation, test A.4; the full pipeline runs and resumes bit for bit on a tiny Qwen2.5-VL with real images. Kaggle sessions 1–5 done: 4-bit fp16 training is stable, 4.3 s per step, resume works. **G3 not yet passed:** no setting beats a model that always writes "normal" (I27), and the base model cannot tell an enlarged heart from a normal one (quantization is not the cause). Session 5 (I30): trained with a balanced finding-sentence objective, the vision side learns it (AUROC 0.42 → 0.82); trained with the report loss, it does not. Session 6 (I31): with those eyes frozen and the language side trained on reports, the writer ignores them (site A: worse than always-normal, p = 0.97; site B: identical to it). Session 7 (I32): with the true findings in its prompt the writer beats always-normal by far (62 studies fixed, 0 broken), but a classifier on Qwen's image features names too few findings correctly (3 fixed, 1 broken). The bottleneck is seeing (DECISIONS Q9). G3 rule since 2026-11-29 (I35, symmetric scoring): fewer errors than always-normal, one-sided exact McNemar p < 0.05, scored only over findings the reports do rule out, so that naming never-ruled-out findings for every patient earns nothing. On the laptop (I34), a chest X-ray DenseNet trained on PadChest (never on IU X-ray) passes this on paper (6 fixed, 0 broken, p = 0.016). **Session 8:** the session-7 writers with its findings, no retraining, fix 5 development studies and break none (p = 0.031); with another study's findings they do not pass (3 fixed, 4 broken). Caution: the two writers' proxy errors agree on 318 of 320 studies, so the proxy error is set mostly by the shared spotter. **Session 9 (I36):** the federated-clean model (writers without the pooled vision stage, the spotter's heads as a federated fit) passes too: 6 fixed, 0 broken, p = 0.016. Its two writers agree on every study end to end, but given the true findings each is best at its own hospital. Compute table updated from measured times (plan section 11). Open on the G3 checklist: the cross-account handover (I40; waits for a teammate's access check). |
| 4 | **All runs finished and scored (2026-12-11); G4 failed on seeds 22 and 33, decision open (Q10).** Primary measure: worst-site error of the writer given reference-derived findings (I37); one frozen, federatedly fitted spotter for all runs (I38, `classifier/xrv-pc_fed/`). Chosen by the fixed rule (I41, I42; `scripts/phase4_select.py`): FedAvg lr 5e-4, fixed-q DiLoCo η_out 0.7, local-only lr 5e-4. Three seeds (I43; `scripts/phase4_analysis.py`): mean worst-site error FedAvg 0.124, DiLoCo 0.165, local-only 0.188; FedAvg better than DiLoCo (significant on seeds 22 and 33); debugging found no defect. RQ1: no site-specific trade-off vs local-only at H 25, 100 or 250 (seed 11) or on any seed at H 100; where a site differs, the merged writer is better. Cross-account hand-over passed (I40; A9, A10). Every account runs `notebooks/kaggle_phase4.ipynb`; teammates first run `notebooks/access_check.ipynb`. All Phase 4 results are preliminary (development data, automatic proxy). Next: Q10 and the RQ1 write-up. |
| 5 to 8 | Not started. ClinGuard itself (Phase 6) moves to CSE499B. |

Plan v1.1 (2026-11-20): no radiologist in CSE499A, so probes are automatically derived ("silver") and the
CSE499A endpoint is an automatic proxy; see `docs/IMPLEMENTATION_PLAN.md`.

## Setup and tests

Python 3.11 (matches CI). With [uv](https://docs.astral.sh/uv/):

```
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements-dev.lock     # .venv/bin/python on Linux/macOS
uv pip install --python .venv/Scripts/python.exe --no-deps -e .
.venv/Scripts/python.exe -m pytest -q
```

Or with conda: `conda create -p .venv python=3.11 pip`, then `pip install -r requirements-dev.lock`.

The model tests (tiny Qwen2.5-VL on CPU, real images) also need `requirements-model.lock`; without it,
or without the IU X-ray files in `data/raw/iu_xray/`, those tests skip.

Scoring generated reports (CheXbert, RadGraph, the worst-site proxy) runs in a separate CPU environment,
because the metric packages need transformers 4.x: see `requirements-eval.lock` and `scripts/evaluate.py`.

The tests need no data and no GPU. They run from the repository root.

### Moving to another machine

The project lives in three places, and only the first two travel by themselves:

- **This repository**: code, configs, notebooks, the decision log and the run log (`git clone`, then `git pull`).
- **The private Hugging Face store** `tasbid66/clinguard-runs`: labels, checkpoints, generated reports, classifier
  predictions. Run `hf auth login` once per machine (paste the token at the prompt; never write it into a file).
- **The machine itself**: the IU X-ray download (`data/`), the environments and the caches (`runs_work/`,
  `runs_eval/`). Environments are rebuilt from the lock files, never copied (they hold absolute paths and compiled
  binaries). The data is downloaded again from Kaggle `raddar/chest-xrays-indiana-university` into
  `data/raw/iu_xray/` and checked with `prepare_data.py --check`:
  `uvx --with six --python 3.11 kaggle datasets download raddar/chest-xrays-indiana-university -p data/raw/iu_xray --unzip`
  (Kaggle CLI 2.2.5 does not declare its dependency `six`). Do not extract the archive by dragging files out of
  WinRAR: it stages the whole archive in `%TEMP%` on C: first. The caches can be rebuilt by the scripts that
  made them; copying them privately saves CPU hours (the spotter features in `runs_work/spotter/`).

Three environments, each built as in its lock file's header (Python 3.11, uv):

| Environment | Lock files | Used for |
|---|---|---|
| `.venv` | `requirements-dev.lock` + `requirements-model.lock` | tests, `run_job.py`, `classify.py` |
| `.venv-eval` | `requirements-eval.lock` | `evaluate.py`, `label_reports.py` (CheXbert, RadGraph) |
| `.venv-spot` | `requirements-spot.lock` | `spotter_check.py` (torchxrayvision) |

## Rebuilding the data manifests

The IU X-ray files are not in this repository (licence CC BY-NC-ND 4.0). Download
`indiana_reports.csv` and `indiana_projections.csv` from the Kaggle dataset
`raddar/chest-xrays-indiana-university` into `data/raw/iu_xray/`, then:

```
python scripts/prepare_data.py --raw-dir data/raw/iu_xray           # rebuild manifests and data card
python scripts/prepare_data.py --raw-dir data/raw/iu_xray --check   # confirm committed manifests are reproduced
```

## Rules that are easy to break

- The internal test split stays locked until the freeze. `load_split` refuses it without a freeze tag.
- Tune only on development data. Never pick a seed or checkpoint after seeing results.
- A fixed decision changes only through a dated entry in `docs/DEVIATIONS.md`.
- Results made with silver probes are always labelled "automatically derived probes, not expert-verified".
- The repository is public: never commit checkpoints, generated reports, cleaned text or probe sentences.
