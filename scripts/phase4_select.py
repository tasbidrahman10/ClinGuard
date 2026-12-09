"""Phase 4 wave 1: choose each method's setting by the rule fixed in advance, and check gate G4 (DECISIONS I37, I39).

  .venv/Scripts/python.exe scripts/phase4_select.py [--eval-dir runs_eval] [--out runs_eval/phase4_wave1_selection.json]

Reads the per-report scores that scripts/evaluate.py wrote for the oracle report sets
(runs_eval/<run_id>/dev_per_report_generations_oracle.jsonl) and recomputes each report's proxy_v2 error from its
CheXbert labels, so files scored before proxy_error_v2 was stored are read the same way.

Primary measure (I37): the worst-site proxy_v2 error of the reports written with the oracle findings.
Selection (I39), per method: lowest primary measure; ties: lower pooled oracle proxy_v2 error, then higher pooled
RadGraph F1 (partial reward, oracle set), then the middle value of the grid.
Local-only: one learning rate for all three sites, judged by the worst site when each site is served by its own
writer on its own studies (lr 2e-4: sites A and B are session 9's g3_A_clean and g3_B_clean, I39 (a); site C is
the hand-over run of I40, not its twin).
G4 (I39 (b)): fails if the chosen fixed-q DiLoCo makes more primary-measure errors than the chosen FedAvg, paired
one-sided exact McNemar p < 0.05, pooled or at DiLoCo's worst site.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from clinguard.eval.metrics import PROXY_V2_FINDINGS, mcnemar_one_sided, proxy_errors  # noqa: E402

SITES = ("A", "B", "C")
GRIDS = {   # method -> [(setting, {site or "all": run_id})], grid in increasing order (the middle value breaks ties)
    "fedavg": [(lr, {"all": rid}) for lr, rid in (
        ("lr 1e-4", "p4_fedavg_lr1e4_skew_v1_H100_s11_7a402753"),
        ("lr 2e-4", "p4_fedavg_lr2e4_skew_v1_H100_s11_abe8db09"),
        ("lr 5e-4", "p4_fedavg_lr5e4_skew_v1_H100_s11_5e9bc656"))],
    "diloco_q": [(eta, {"all": rid}) for eta, rid in (
        ("eta_out 0.5", "p4_diloco_q_eta05_skew_v1_H100_s11_f5c611af"),
        ("eta_out 0.7", "p4_diloco_q_eta07_skew_v1_H100_s11_19517f6b"),
        ("eta_out 1.0", "p4_diloco_q_eta10_skew_v1_H100_s11_169d1aa7"))],
    "local": [
        ("lr 1e-4", {"A": "p4_local_A_lr1e4_skew_v1_H100_s11_0a23ec9a", "B": "p4_local_B_lr1e4_skew_v1_H100_s11_fdada2a1",
                     "C": "p4_local_C_lr1e4_skew_v1_H100_s11_15620b67"}),
        ("lr 2e-4", {"A": "g3_A_clean_skew_v1_H100_s11_7141f683", "B": "g3_B_clean_skew_v1_H100_s11_be822c9e",
                     "C": "p4_local_C_lr2e4_skew_v1_H100_s11_d852fd1b"}),
        ("lr 5e-4", {"A": "p4_local_A_lr5e4_skew_v1_H100_s11_bf5a1d3e", "B": "p4_local_B_lr5e4_skew_v1_H100_s11_effe25c9",
                     "C": "p4_local_C_lr5e4_skew_v1_H100_s11_e96097d9"}),
    ],
}


def load_reports(eval_dir, run_id):
    """{uid: (site, proxy_v2 error, RadGraph partial)} of a run's oracle reports, or None if not scored yet."""
    path = os.path.join(eval_dir, run_id, "dev_per_report_generations_oracle.jsonl")
    if not os.path.exists(path):
        return None
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["uid"]] = (r["site"], bool(proxy_errors(r["ref_labels"], r["hyp_labels"], PROXY_V2_FINDINGS)),
                                 r["radgraph"][1])
    return out


def setting_reports(eval_dir, runs):
    """The reports a setting is judged on: a federated run's own reports, or for local-only each site's writer on
    its own site's studies. None if a run is not scored yet."""
    if "all" in runs:
        return load_reports(eval_dir, runs["all"])
    out = {}
    for site in SITES:
        rep = load_reports(eval_dir, runs[site])
        if rep is None:
            return None
        out.update({u: v for u, v in rep.items() if v[0] == site})
    return out


def measures(reports):
    per_site = {}
    for site in SITES:
        errs = [e for s, e, _ in reports.values() if s == site]
        per_site[site] = dict(n=len(errs), errors=sum(errs), rate=sum(errs) / len(errs))
    worst = max(SITES, key=lambda s: per_site[s]["rate"])
    n = len(reports)
    return dict(per_site=per_site, worst_site=worst, worst_rate=per_site[worst]["rate"],
                pooled_rate=sum(e for _, e, _ in reports.values()) / n,
                radgraph_partial=sum(g for _, _, g in reports.values()) / n, n=n)


def choose(rows):
    """rows: [(index in grid, setting, measures)]; the I39 rule."""
    mid = 1
    return min(rows, key=lambda r: (round(r[2]["worst_rate"], 12), round(r[2]["pooled_rate"], 12),
                                    -round(r[2]["radgraph_partial"], 12), abs(r[0] - mid)))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--eval-dir", default="runs_eval")
    p.add_argument("--out", default="runs_eval/phase4_wave1_selection.json")
    a = p.parse_args(argv)

    result, reports_of = {}, {}
    for method, grid in GRIDS.items():
        rows, missing = [], []
        print(f"\n{method}: worst-site proxy_v2 error given the oracle findings (I37 primary)")
        for i, (setting, runs) in enumerate(grid):
            rep = setting_reports(a.eval_dir, runs)
            if rep is None:
                missing.append(setting)
                print(f"  {setting:12s} not scored yet")
                continue
            m = measures(rep)
            reports_of[(method, setting)] = rep
            rows.append((i, setting, m))
            sites = "  ".join(f"{s} {m['per_site'][s]['rate']:.3f}" for s in SITES)
            print(f"  {setting:12s} worst {m['worst_site']} {m['worst_rate']:.3f} | {sites} | pooled {m['pooled_rate']:.3f}"
                  f" | RadGraph {m['radgraph_partial']:.3f}")
        chosen = choose(rows)[1] if rows and not missing else None
        print(f"  chosen: {chosen or 'waiting for ' + ', '.join(missing)}")
        result[method] = dict(chosen=chosen, missing=missing,
                              settings={s: m for _, s, m in rows})

    if result["fedavg"]["chosen"] and result["diloco_q"]["chosen"]:
        fed = reports_of[("fedavg", result["fedavg"]["chosen"])]
        dil = reports_of[("diloco_q", result["diloco_q"]["chosen"])]
        uids = sorted(set(fed) & set(dil))
        worst = result["diloco_q"]["settings"][result["diloco_q"]["chosen"]]["worst_site"]
        tests = {}
        for name, keep in (("pooled", uids), (f"site {worst} (DiLoCo's worst)", [u for u in uids if dil[u][0] == worst])):
            # H1: FedAvg makes fewer errors than DiLoCo, i.e. DiLoCo makes more errors than FedAvg
            tests[name] = mcnemar_one_sided([fed[u][1] for u in keep], [dil[u][1] for u in keep])
        failed = any(t["p_one_sided"] < 0.05 for t in tests.values())
        print(f"\nG4 (chosen DiLoCo {result['diloco_q']['chosen']} vs chosen FedAvg {result['fedavg']['chosen']}):")
        for name, t in tests.items():
            print(f"  {name}: only DiLoCo wrong {t['baseline_only_errors']}, only FedAvg wrong {t['model_only_errors']}, "
                  f"one-sided exact McNemar p = {t['p_one_sided']:.3g}")
        print(f"  -> {'FAILED (stop and debug)' if failed else 'passed: DiLoCo matches or beats FedAvg'}")
        result["g4"] = dict(tests=tests, failed=failed)
    with open(a.out, "w") as f:
        json.dump(result, f, indent=1)
    print(f"\nwritten to {a.out} (preliminary: seed 11 only; automatic proxy, not reader-assessed)")
    return result


if __name__ == "__main__":
    main()
