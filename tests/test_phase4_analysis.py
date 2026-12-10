import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import phase4_analysis as P  # noqa: E402


def test_better_rule():
    sig, ns = 0.01, 0.5
    assert P.better_rule([(sig, ns), (sig, ns), (ns, ns)]) == "a"          # 2 of 3 significant, never worse
    assert P.better_rule([(ns, sig), (ns, sig), (ns, sig)]) == "b"
    assert P.better_rule([(sig, ns), (ns, ns), (ns, ns)]) == "none"        # only 1 of 3
    assert P.better_rule([(sig, ns), (sig, ns), (ns, sig)]) == "none"      # significantly worse on the third


def test_vs_local_flags_tradeoff():
    # site A: merged wrong on 6 studies the local writer gets right -> one-sided p = 1/64 < 0.05
    local = {f"a{i}": ("A", False, 0.0) for i in range(10)} | {"b0": ("B", False, 0.0), "c0": ("C", False, 0.0)}
    merged = {u: (s, u in {f"a{i}" for i in range(6)}, 0.0) for u, (s, _, _) in local.items()}
    out = P.vs_local(merged, local)
    assert out["A"]["merged_errors"] == 6 and out["A"]["local_errors"] == 0 and out["A"]["tradeoff"]
    assert not out["B"]["tradeoff"] and out["B"]["n"] == 1
