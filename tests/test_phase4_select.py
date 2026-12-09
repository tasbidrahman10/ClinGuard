import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import phase4_select as ps  # noqa: E402
from clinguard.eval.metrics import CHEXBERT_CLASSES, POS  # noqa: E402

CARDIO = CHEXBERT_CLASSES.index("Cardiomegaly")


def _labels(pos):
    out = [""] * len(CHEXBERT_CLASSES)
    if pos:
        out[CARDIO] = POS
    return out


def _write(eval_dir, run_id, wrong_uids, n_per_site=10, rg=0.3):
    """A run whose oracle reports are wrong (cardiomegaly omitted) exactly on wrong_uids."""
    os.makedirs(os.path.join(eval_dir, run_id), exist_ok=True)
    with open(os.path.join(eval_dir, run_id, "dev_per_report_generations_oracle.jsonl"), "w") as f:
        for site in ps.SITES:
            for k in range(n_per_site):
                uid = f"{site}{k}"
                f.write(json.dumps(dict(site=site, uid=uid, ref_labels=_labels(True),
                                        hyp_labels=_labels(uid not in wrong_uids), radgraph=[0, rg, 0])) + "\n")


def test_choose_uses_worst_site_then_pooled_then_radgraph_then_middle():
    m = lambda w, p, g: dict(worst_rate=w, pooled_rate=p, radgraph_partial=g)   # noqa: E731
    assert ps.choose([(0, "a", m(0.2, 0.1, 0.3)), (1, "b", m(0.1, 0.2, 0.3)), (2, "c", m(0.3, 0.0, 0.3))])[1] == "b"
    assert ps.choose([(0, "a", m(0.1, 0.1, 0.3)), (1, "b", m(0.1, 0.2, 0.3))])[1] == "a"
    assert ps.choose([(0, "a", m(0.1, 0.1, 0.3)), (1, "b", m(0.1, 0.1, 0.2))])[1] == "a"
    assert ps.choose([(0, "a", m(0.1, 0.1, 0.3)), (1, "b", m(0.1, 0.1, 0.3)), (2, "c", m(0.1, 0.1, 0.3))])[1] == "b"


def test_selection_local_own_site_and_g4(tmp_path):
    d = str(tmp_path)
    fed = dict(ps.GRIDS["fedavg"])
    dil = dict(ps.GRIDS["diloco_q"])
    _write(d, fed["lr 1e-4"]["all"], {"A0", "A1"})
    _write(d, fed["lr 2e-4"]["all"], set())
    _write(d, fed["lr 5e-4"]["all"], {"C0"})
    many = {f"B{k}" for k in range(7)}                        # DiLoCo much worse than FedAvg at site B
    for runs in dil.values():
        _write(d, runs["all"], many)
    for setting, runs in ps.GRIDS["local"]:
        if setting == "lr 2e-4":
            continue                                          # the hand-over run is not finished: local waits
        for site, rid in runs.items():
            # each writer is wrong on its own site's studies only at lr 5e-4; other sites' studies must not count
            _write(d, rid, {f"{site}{k}" for k in range(3)} if setting == "lr 5e-4" else {"A5", "B5", "C5"} - {f"{site}5"})
    res = ps.main(["--eval-dir", d, "--out", os.path.join(d, "sel.json")])
    assert res["fedavg"]["chosen"] == "lr 2e-4"
    assert res["diloco_q"]["chosen"] == "eta_out 0.7"         # all equal: the middle value
    assert res["local"]["chosen"] is None and res["local"]["missing"] == ["lr 2e-4"]
    assert res["local"]["settings"]["lr 1e-4"]["worst_rate"] == 0.0
    assert res["local"]["settings"]["lr 5e-4"]["worst_rate"] == 0.3
    assert res["g4"]["failed"] is True
    assert res["g4"]["tests"]["pooled"]["baseline_only_errors"] == 7       # only DiLoCo wrong
