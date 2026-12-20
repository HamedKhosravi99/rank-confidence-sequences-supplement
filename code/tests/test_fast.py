"""Direct checks of lower bounds, histories, and unresolved paths."""

import numpy as np
import pytest

from rcs import ExactCertifier, ExactILPCertifier, true_pair_masks, weak_orders, transitive_closure
from rcs.fast import FastExactCertifier, _bounds, _pack, _fix


@pytest.mark.parametrize("m", [2, 3, 4, 5, 6])
def test_bounds(m):
    rng = np.random.default_rng(71514 + m)
    all_masks = true_pair_masks(m)
    levels = weak_orders(m)
    for _ in range(12):
        c = rng.integers(-30, rng.choice([1, 20, 100, 1000]), size=(m, m))
        np.fill_diagonal(c, 0)
        v = levels[rng.integers(len(levels))]
        d = transitive_closure((v[:, None] > v[None, :]) & (rng.random((m, m)) < rng.uniform()))
        mask = all_masks[~all_masks[:, d].any(axis=1)]
        g = mask.reshape(len(mask), -1) @ c.ravel()
        truth = np.where(mask, g[:, None, None], 2**60).min(axis=0)
        assert np.all(_bounds(c, d) <= truth)
        for i, j in np.argwhere(~(d | np.eye(m, dtype=bool))):
            z, o = _fix(d, i, j)
            s = mask[mask[:, i, j]]
            assert not s[:, z].any()
            assert s[:, o].all()
            assert _pack(c, z, o, i, j, 1 << 60) <= truth[i, j]


def test_quantization():
    rng = np.random.default_rng(812)
    from fractions import Fraction

    for m in (2, 3, 8, 20, 40):
        for a in (0.57, 0.05, 1e-37):
            c = FastExactCertifier(m, a)
            n = m * (m - 1)
            e = rng.uniform(0, n / a, 23)
            lower = c._minorant(e, c._q)
            for u, v in zip(e, lower):
                exact = (Fraction(float(u)) - Fraction(c._c)) * (Fraction(2) ** c._q)
                assert int(v) <= exact <= int(v) + 2


@pytest.mark.parametrize("m", [2, 3, 4, 5, 6])
def test_histories(m):
    rng = np.random.default_rng(30855 + m)
    for k in range(5):
        a = 0.05 if k % 2 == 1 else 0.36
        f = FastExactCertifier(m, a)
        ref = ExactCertifier(m, a)
        for t in range(9):
            w = rng.normal(np.log(1 / a) - 3 + t / 3, 1.6, size=(m, m))
            d = f.update(w)
            assert np.array_equal(d, ref.update(w))
            assert not f.uncertain.any()
            assert f.failed == ref.failed


def test_past_matters():
    f = FastExactCertifier(3, 0.05, fallback=False)
    w = np.zeros((3, 3))
    for a, b in ((0, 1), (1, 2), (2, 0)):
        w.fill(0)
        w[a, b] = 200
        d = f.update(w)
        assert d[a, b]
        if b == 2:
            assert d[0, 2]
    assert f.failed and d.sum() == 6 and not f.uncertain.any()


def test_boundary_defer_and_retry():
    for fallback in (True, False):
        f = FastExactCertifier(3, 0.05, fallback=fallback)
        d = f.update(np.full((3, 3), np.log(20.0)))
        assert not d.any() and f.uncertain.sum() == 6
        assert f.n_unresolved == 6 and (f.n_ilp_solves > 0) == fallback
        d = f.update(np.full((3, 3), np.log(21.0)))
        assert d.sum() == 6 and not f.uncertain.any()


def test_more_than_256_looks():
    f = FastExactCertifier(4, 0.05)
    for _ in range(268):
        assert not f.update(np.zeros((4, 4))).any()
    w = np.full((4, 4), -np.inf)
    w[3, 1] = np.inf
    assert f.update(w)[3, 1]


def test_rejects_bad_data():
    with pytest.raises(ValueError):
        FastExactCertifier(2, 1.0)
    with pytest.raises(ValueError):
        FastExactCertifier(1, 0.05)
    with pytest.raises(ValueError):
        FastExactCertifier(2, 0.05, tol_rel=-1.0)
    f = FastExactCertifier(3, 0.05)
    with pytest.raises(ValueError):
        f.update(np.full((3, 3), np.nan))
    with pytest.raises(ValueError):
        f.update(np.zeros((2, 2)))
    assert f._t == -1


def test_compare_ilp_on_small_stream():
    rng = np.random.default_rng(5206)
    fast = FastExactCertifier(7, 0.05)
    original = ExactILPCertifier(7, 0.05)
    for _ in range(8):
        w = rng.uniform(-1, 5.1, size=(7, 7))
        assert np.array_equal(original.update(w), fast.update(w))


@pytest.mark.parametrize("setting", ["sample", "fixed"])
@pytest.mark.parametrize("stop", [False, True])
def test_fast_ilp_replay(setting, stop):
    from rcs.cli import certify

    scores = np.random.default_rng(400).random((195, 5)) < np.array([0.9, 0.82, 0.5, 0.4, 0.2])
    args = dict(setting=setting, stop=stop, k=2, every=0.08, seed=773)
    got = certify(scores, method="fast-ilp", **args)
    ref = certify(scores, method="ilp", **args)
    for key in ("lower", "upper", "stopped_at", "items_seen", "evaluations", "status", "certified", "failed"):
        np.testing.assert_array_equal(getattr(got, key), getattr(ref, key))


def test_cli_optional(tmp_path):
    from rcs import RankConfidenceSequence
    from rcs.cli import main

    assert isinstance(RankConfidenceSequence(4).certifier, ExactCertifier)
    assert type(RankConfidenceSequence(9).certifier) is ExactILPCertifier
    assert isinstance(RankConfidenceSequence(9, method="fast-ilp").certifier, FastExactCertifier)
    csv = tmp_path / "scores.csv"
    csv.write_text("item,a,b,c\n" + "".join(f"q{i},1,0,1\n" for i in range(60)))
    assert main([str(csv), "--k", "2", "--method", "fast-ilp", "--setting", "fixed"]) == 0
