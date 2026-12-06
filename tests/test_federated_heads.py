"""Decision I38: the spotter's heads fitted federatedly (each hospital computes only on its own studies and
shares sums) equal the heads of the pooled fit: standardization, weights, chosen L2, cut-offs and predictions."""
import random

import torch

from clinguard.eval.metrics import CHEXBERT_CLASSES, NEG, POS, UNC
from clinguard.model import classifier as C

FINDINGS = ("Cardiomegaly", "Lung Opacity")


def _hospital(site, n, d, shift, rate, rng, gen):
    """(uids, features, labels) for one synthetic hospital: features carry a signal for each finding."""
    uids = [f"{site}{i}" for i in range(n)]
    x = torch.randn(n, d, generator=gen, dtype=torch.float64) + shift
    labels = {}
    for i, u in enumerate(uids):
        row = [""] * len(CHEXBERT_CLASSES)
        for j, f in enumerate(FINDINGS):
            r = rng.random()
            v = UNC if r < 0.05 else (POS if r < 0.05 + rate[j] else NEG)
            row[CHEXBERT_CLASSES.index(f)] = v
            if v == POS:
                x[i, j] += 1.5
        labels[u] = row
    return uids, x.float(), labels


def _data(seed=0, d=12):
    rng, gen = random.Random(seed), torch.Generator().manual_seed(seed)
    spec = {"A": (60, 0.0, (0.10, 0.30)), "B": (90, 0.4, (0.35, 0.15)), "C": (45, -0.3, (0.20, 0.25))}
    train = {s: _hospital(s, n, d, sh, rt, rng, gen) for s, (n, sh, rt) in spec.items()}
    calib = {s: _hospital(s + "c", n // 3, d, sh, rt, rng, gen) for s, (n, sh, rt) in spec.items()}
    return train, calib


def _pool(parts):
    uids = [u for p in parts.values() for u in p[0]]
    x = torch.cat([p[1] for p in parts.values()])
    labels = {k: v for p in parts.values() for k, v in p[2].items()}
    return uids, x, labels


def test_combined_moments_equal_the_pooled_mean_and_spread():
    train, _ = _data()
    mean, std = C.combine_moments([C._site_moments(x) for _, x, _ in train.values()])
    x = _pool(train)[1].double()
    assert torch.allclose(mean, x.mean(0), atol=1e-12) and torch.allclose(std, x.std(0) + 1e-6, atol=1e-12)


def test_federated_cutoff_equals_the_pooled_cutoff_including_ties():
    rng = random.Random(3)
    for _ in range(50):
        parts = []
        for n in (7, 12, 5):
            s = [round(rng.gauss(0, 1), 1) for _ in range(n)]          # rounded: many tied scores
            parts.append((s, [rng.random() < 0.4 for _ in range(n)]))
        pooled = C.choose_cutoff([v for s, _ in parts for v in s], [t for _, y in parts for t in y])
        assert C.choose_cutoff_federated(parts) == pooled


def test_federated_heads_equal_the_pooled_heads():
    train, calib = _data()
    grid = (1e-2, 1e-1, 1.0)
    pooled = C.fit_classifiers(_pool(train), _pool(calib), findings=FINDINGS, l2_grid=grid)
    fed = C.fit_classifiers_federated(train, calib, findings=FINDINGS, l2_grid=grid)
    for f in FINDINGS:
        p, q = pooled["models"][f], fed["models"][f]
        assert p["l2"] == q["l2"]
        assert torch.allclose(p["w"], q["w"], atol=1e-7) and abs(p["b"] - q["b"]) < 1e-7
        assert abs(p["cutoff"] - q["cutoff"]) < 1e-7
        for k in ("net", "correct", "wrong", "train_positive", "train_n", "calib_positive", "calib_n"):
            assert p[k] == q[k], k
    for parts in (train, calib):
        uids, x, _ = _pool(parts)
        assert C.predict(pooled, uids, x) == C.predict(fed, uids, x)
