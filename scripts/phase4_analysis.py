"""Phase 4 read-outs fixed in advance (DECISIONS I39 (b), I42): RQ1 on seed 11 and the three-seed core comparison.

  .venv/Scripts/python.exe scripts/phase4_analysis.py [--eval-dir runs_eval] [--out runs_eval/phase4_analysis.json]

All on the primary measure of I37 (proxy_v2 error of the reports written with the oracle findings, development
studies). Runs not scored yet are reported as missing; nothing is filled in.

RQ1 (I39 (b)), seed 11, fixed-q DiLoCo eta_out 0.7 at H 25 / 100 / 250:
  skew_v1: for each site and H, the merged writer's errors on that site's studies against the site's own local-only
  writer (lr 5e-4, chosen in I42), paired exact McNemar in both directions. "A site-specific trade-off appears" at
  an H when the merged writer is significantly worse (p < 0.05) than local-only at one site.
  iid_v1 (control): each site's error rate per H and the spread (largest minus smallest site).
  Uniform DiLoCo (H 100, skew_v1) is listed next to fixed-q; the paired tests between them are descriptive.

Three seeds (I42, approved 2026-12-10), the chosen settings on seeds 11, 22, 33:
  per method, the primary measure and per-site rates on each seed, with mean and range over seeds;
  FedAvg vs DiLoCo: I39's paired one-sided exact McNemar (pooled) on each seed in both directions. A method is
  called better only if it is significantly better (p < 0.05) on at least 2 of the 3 seeds and not worse on the
  third, where "not worse" means the opposite one-sided test is not significant (the same sense of "worse" as G4);
  otherwise "no difference detected". G4 (pooled or at DiLoCo's worst site) counts as passed on all seeds only if
  no seed fails it.
  Federated vs local-only (H 100): the RQ1 per-site test on each seed for FedAvg and for DiLoCo; a trade-off at a
  site is "consistent" if it appears on at least 2 of the 3 seeds.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from phase4_select import SITES, load_reports, setting_reports  # noqa: E402
from clinguard.eval.metrics import mcnemar_one_sided  # noqa: E402

ALPHA = 0.05
LOCAL = {   # chosen local-only lr 5e-4 (I42), per seed
    11: {"A": "p4_local_A_lr5e4_skew_v1_H100_s11_bf5a1d3e", "B": "p4_local_B_lr5e4_skew_v1_H100_s11_effe25c9",
         "C": "p4_local_C_lr5e4_skew_v1_H100_s11_e96097d9"},
    22: {"A": "p4_local_A_lr5e4_skew_v1_H100_s22_c074e651", "B": "p4_local_B_lr5e4_skew_v1_H100_s22_b001996b",
         "C": "p4_local_C_lr5e4_skew_v1_H100_s22_8160e98d"},
    33: {"A": "p4_local_A_lr5e4_skew_v1_H100_s33_721d0a4d", "B": "p4_local_B_lr5e4_skew_v1_H100_s33_e9700c73",
         "C": "p4_local_C_lr5e4_skew_v1_H100_s33_f673f3f8"},
}
FEDAVG = {11: "p4_fedavg_lr5e4_skew_v1_H100_s11_5e9bc656", 22: "p4_fedavg_lr5e4_skew_v1_H100_s22_d6cc6519",
          33: "p4_fedavg_lr5e4_skew_v1_H100_s33_75167839"}
DILOCO = {11: "p4_diloco_q_eta07_skew_v1_H100_s11_19517f6b", 22: "p4_diloco_q_eta07_skew_v1_H100_s22_d7435cc2",
          33: "p4_diloco_q_eta07_skew_v1_H100_s33_7fc3e6fd"}
RQ1 = {     # partition -> H -> run (seed 11, fixed-q DiLoCo eta_out 0.7)
    "skew_v1": {25: "p4_diloco_q_eta07_skew_v1_H25_s11_70ea49c7", 100: DILOCO[11],
                250: "p4_diloco_q_eta07_skew_v1_H250_s11_5f34301f"},
    "iid_v1": {25: "p4_diloco_q_eta07_iid_v1_H25_s11_79410c25", 100: "p4_diloco_q_eta07_iid_v1_H100_s11_234a875e",
               250: "p4_diloco_q_eta07_iid_v1_H250_s11_3e2efcee"},
}
UNIFORM = "p4_diloco_u_eta07_skew_v1_H100_s11_fb0740cf"


def rates(rep):
    per = {}
    for s in SITES:
        e = [err for site, err, _ in rep.values() if site == s]
        per[s] = dict(errors=sum(e), n=len(e), rate=sum(e) / len(e))
    worst = max(SITES, key=lambda s: per[s]["rate"])
    return dict(per_site=per, worst_site=worst, worst_rate=per[worst]["rate"],
                pooled_rate=sum(err for _, err, _ in rep.values()) / len(rep))


def paired(a, b, uids):
    """Both one-sided tests on the same reports: a fewer errors than b, and b fewer than a."""
    ea, eb = [a[u][1] for u in uids], [b[u][1] for u in uids]
    t = mcnemar_one_sided(ea, eb)
    return dict(only_a_wrong=t["model_only_errors"], only_b_wrong=t["baseline_only_errors"],
                p_a_better=t["p_one_sided"], p_b_better=mcnemar_one_sided(eb, ea)["p_one_sided"])


def vs_local(merged, local):
    """Per site: the merged writer against the site's own local-only writer on that site's studies."""
    out = {}
    for s in SITES:
        uids = sorted(u for u, v in local.items() if v[0] == s)
        t = paired(merged, local, uids)
        out[s] = dict(t, merged_errors=sum(merged[u][1] for u in uids), local_errors=sum(local[u][1] for u in uids),
                      n=len(uids), tradeoff=t["p_b_better"] < ALPHA)
    return out


def better_rule(per_seed):
    """per_seed: [(p_a_better, p_b_better)] over the seeds. I42: 'a better' if p_a_better < alpha on >= 2 seeds and
    p_b_better >= alpha on every seed; symmetric for b; otherwise no difference detected."""
    def wins(i):
        return sum(p[i] < ALPHA for p in per_seed) >= 2 and all(p[1 - i] >= ALPHA for p in per_seed)
    return "a" if wins(0) else "b" if wins(1) else "none"


def summarize_seeds(values):
    return dict(mean=sum(values) / len(values), min=min(values), max=max(values)) if values else None


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--eval-dir", default="runs_eval")
    p.add_argument("--out", default="runs_eval/phase4_analysis.json")
    a = p.parse_args(argv)
    load = lambda rid: load_reports(a.eval_dir, rid)  # noqa: E731
    out = dict(rq1={}, seeds={}, missing=[])

    def need(rid, rep):
        if rep is None:
            out["missing"].append(rid)
        return rep

    # ---- RQ1, seed 11
    local11 = need("local-only s11", setting_reports(a.eval_dir, LOCAL[11]))
    print("RQ1 (seed 11, fixed-q DiLoCo eta_out 0.7; primary measure, oracle findings)")
    for part, by_h in RQ1.items():
        out["rq1"][part] = {}
        print(f" {part}")
        for h, rid in by_h.items():
            rep = need(rid, load(rid))
            if rep is None:
                print(f"  H {h:3d}  not scored yet")
                continue
            r = rates(rep)
            row = dict(run=rid, **r)
            sites = "  ".join(f"{s} {r['per_site'][s]['rate']:.3f}" for s in SITES)
            line = f"  H {h:3d}  {sites} | worst {r['worst_site']} {r['worst_rate']:.3f} | pooled {r['pooled_rate']:.3f}"
            if part == "skew_v1" and local11:
                row["vs_local"] = vl = vs_local(rep, local11)
                line += " | vs local-only: " + "  ".join(
                    f"{s} {vl[s]['merged_errors']}/{vl[s]['local_errors']}"
                    f" (p_fed {vl[s]['p_a_better']:.2g}, p_loc {vl[s]['p_b_better']:.2g}){' TRADE-OFF' if vl[s]['tradeoff'] else ''}"
                    for s in SITES)
            else:
                row["spread"] = max(r["per_site"][s]["rate"] for s in SITES) - min(r["per_site"][s]["rate"] for s in SITES)
                line += f" | spread {row['spread']:.3f}"
            out["rq1"][part][h] = row
            print(line)
    if local11:
        r = rates(local11)
        print("  local-only lr 5e-4 (each site's own writer): " + "  ".join(
            f"{s} {r['per_site'][s]['rate']:.3f}" for s in SITES) + f" | worst {r['worst_site']} {r['worst_rate']:.3f}")
        out["rq1"]["local_only_s11"] = r
    uni, fq = need(UNIFORM, load(UNIFORM)), load(DILOCO[11])
    if uni and fq:
        r = rates(uni)
        t = paired(uni, fq, sorted(uni))
        out["rq1"]["uniform_H100"] = dict(run=UNIFORM, **r, vs_fixed_q=t)
        print(f" uniform DiLoCo H 100 (skew_v1): " + "  ".join(f"{s} {r['per_site'][s]['rate']:.3f}" for s in SITES)
              + f" | worst {r['worst_site']} {r['worst_rate']:.3f} | vs fixed-q: only uniform wrong {t['only_a_wrong']},"
              f" only fixed-q wrong {t['only_b_wrong']} (descriptive)")

    # ---- three seeds
    print("\nThree seeds (chosen settings; primary measure)")
    seeds_ok, cmp, g4, trade = [], [], [], {m: {s: [] for s in SITES} for m in ("fedavg", "diloco")}
    for seed in (11, 22, 33):
        fed, dil = need(FEDAVG[seed], load(FEDAVG[seed])), need(DILOCO[seed], load(DILOCO[seed]))
        loc = setting_reports(a.eval_dir, LOCAL[seed])
        if loc is None:
            out["missing"].append(f"local-only s{seed}")
        if not (fed and dil and loc):
            print(f"  seed {seed}: not all runs scored yet")
            continue
        seeds_ok.append(seed)
        row = dict(fedavg=rates(fed), diloco=rates(dil), local=rates(loc))
        uids = sorted(set(fed) & set(dil))
        row["fed_vs_dil"] = t = paired(fed, dil, uids)
        cmp.append((t["p_a_better"], t["p_b_better"]))
        w = row["diloco"]["worst_site"]
        tw = paired(fed, dil, [u for u in uids if dil[u][0] == w])
        row["g4"] = dict(pooled_p=t["p_a_better"], worst_site=w, worst_site_p=tw["p_a_better"],
                         failed=t["p_a_better"] < ALPHA or tw["p_a_better"] < ALPHA)
        g4.append(row["g4"]["failed"])
        row["fedavg_vs_local"], row["diloco_vs_local"] = vs_local(fed, loc), vs_local(dil, loc)
        for m in ("fedavg", "diloco"):
            for s in SITES:
                trade[m][s].append(row[f"{m}_vs_local"][s]["tradeoff"])
        out["seeds"][seed] = row
        print(f"  seed {seed}: worst-site error FedAvg {row['fedavg']['worst_site']} {row['fedavg']['worst_rate']:.3f}, "
              f"DiLoCo {w} {row['diloco']['worst_rate']:.3f}, local-only {row['local']['worst_site']} "
              f"{row['local']['worst_rate']:.3f} | FedAvg vs DiLoCo: only FedAvg wrong {t['only_a_wrong']}, only DiLoCo "
              f"wrong {t['only_b_wrong']} (p FedAvg better {t['p_a_better']:.2g}, p DiLoCo better {t['p_b_better']:.2g})"
              f" | G4 {'FAILED' if row['g4']['failed'] else 'passed'}")
    if seeds_ok:
        agg = {}
        for m in ("fedavg", "diloco", "local"):
            agg[m] = dict(worst_rate=summarize_seeds([out["seeds"][s][m]["worst_rate"] for s in seeds_ok]),
                          per_site={x: summarize_seeds([out["seeds"][s][m]["per_site"][x]["rate"] for s in seeds_ok])
                                    for x in SITES})
            ws = agg[m]["worst_rate"]
            print(f"  {m:7s} worst-site error over seeds {seeds_ok}: mean {ws['mean']:.3f}, range {ws['min']:.3f}-{ws['max']:.3f}")
        out["seeds_summary"] = agg
    if len(seeds_ok) == 3:
        verdict = {"a": "FedAvg better", "b": "DiLoCo better", "none": "no difference detected"}[better_rule(cmp)]
        consistent = {m: [s for s in SITES if sum(trade[m][s]) >= 2] for m in trade}
        out["verdict"] = dict(fedavg_vs_diloco=verdict, g4_all_seeds="passed" if not any(g4) else "failed",
                              consistent_tradeoffs=consistent)
        print(f"  -> FedAvg vs DiLoCo: {verdict}; G4 on all seeds: {out['verdict']['g4_all_seeds']}; consistent "
              f"site-specific trade-offs vs local-only: FedAvg {consistent['fedavg'] or 'none'}, DiLoCo "
              f"{consistent['diloco'] or 'none'}")
    else:
        print(f"  verdict waits for all three seeds (scored: {seeds_ok})")
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwritten to {a.out} (preliminary: development data; automatic proxy, not reader-assessed)"
          + (f"; missing: {', '.join(out['missing'])}" if out["missing"] else ""))


if __name__ == "__main__":
    main()
