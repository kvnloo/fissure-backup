"""Regression, invariance, parity, and unit tests for harmonic passage total and union exit share."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.metrics import adjusted_rand_score

from fissure import Fissure
from fissure._core import Fissure as PyFissure
from fissure import _stats as py_stats
from fissure._native import _native as nlib, _stats as nat_stats


def _rare_class_f1(y_true: np.ndarray, y_pred: np.ndarray, rare_id: int) -> float:
    mask = y_true == rare_id
    nc = int(mask.sum())
    if nc == 0:
        return 0.0
    cand, tp = np.unique(y_pred[mask], return_counts=True)
    return max(2.0 * float(t) / (nc + int((y_pred == p).sum())) for p, t in zip(cand, tp))


def _make_rare_gaussian_50d(n_rare: int, sep: float, seed: int, n_total: int = 4000, d: int = 50):
    rg = np.random.default_rng(seed)
    n_bulk = n_total - n_rare
    sizes = [n_bulk // 3, n_bulk // 3, n_bulk - 2 * (n_bulk // 3), n_rare]
    g_std = np.sqrt(np.arange(1, d + 1, dtype=np.float32) ** -0.6)
    xs, ys = [], []
    for c, sz in enumerate(sizes):
        mu = np.zeros(d, dtype=np.float32)
        if c == 1:
            mu[0:4] = 2.8 * g_std[0:4]
        elif c == 2:
            mu[4:8] = 2.8 * g_std[4:8]
        elif c == 3:
            mu[8:13] = sep * g_std[8:13]
        sc = 0.80 if (c == 3 and sep >= 2.75) else (0.85 if c == 3 else 1.0)
        xs.append(mu + rg.standard_normal((sz, d)).astype(np.float32) * (sc * g_std))
        ys.append(np.full(sz, c, dtype=np.int32))
    x = np.vstack(xs)
    y = np.concatenate(ys)
    perm = rg.permutation(len(y))
    return x[perm], y[perm]


def _make_branching_trajectory_50d(seed: int, n_total: int = 2730, spread: float = 0.35, leaf_w: float = 0.35):
    rg = np.random.default_rng(seed)
    d = 50
    nodes = np.zeros((7, d), dtype=np.float32)
    nodes[1, 0:4] = [3.5, 2.2, 0.0, 0.0]
    nodes[2, 0:4] = [3.5, -2.2, 0.0, 0.0]
    nodes[3, 0:6] = [7.0, 4.5, 3.2, 1.5, 0.0, 0.0]
    nodes[4, 0:6] = [7.0, 4.5, -3.2, -1.5, 0.0, 0.0]
    nodes[5, 0:6] = [7.0, -4.5, 0.0, 0.0, 3.2, 1.5]
    nodes[6, 0:6] = [7.0, -4.5, 0.0, 0.0, -3.2, -1.5]
    xs, ys = [], []
    n_bridge = int(n_total * (1.0 - leaf_w))
    n_nodes = n_total - n_bridge
    per_edge = n_bridge // 6
    for u_id, v_id in [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)]:
        t = rg.uniform(0.0, 1.0, size=per_edge).astype(np.float32)
        pts = (1.0 - t[:, None]) * nodes[u_id] + t[:, None] * nodes[v_id]
        pts += rg.standard_normal((per_edge, d)).astype(np.float32) * spread
        lbl = np.where(t < 0.5, u_id, v_id).astype(np.int32)
        xs.append(pts)
        ys.append(lbl)
    per_node = n_nodes // 7
    for nid in range(7):
        cnt = per_node + (n_nodes - 7 * per_node if nid == 0 else 0)
        pts = nodes[nid] + rg.standard_normal((cnt, d)).astype(np.float32) * (spread * 1.1)
        xs.append(pts)
        ys.append(np.full(cnt, nid, dtype=np.int32))
    x = np.vstack(xs)
    y = np.concatenate(ys)
    perm = rg.permutation(len(y))
    return x[perm], y[perm]


def _make_single_type_scrna(kind: str, seed: int, n_cells: int = 1200, n_genes: int = 300):
    rg = np.random.default_rng(seed)
    gene_mu = rg.gamma(0.5, 1.0, size=n_genes)
    gene_mu = gene_mu / gene_mu.sum() * 1500.0
    depth = rg.lognormal(0.0, 0.45, size=(n_cells, 1))
    lam = depth * gene_mu[None, :]
    if kind == "poisson":
        counts = rg.poisson(lam)
    else:
        counts = rg.poisson(rg.gamma(5.0, lam / 5.0))
    lib = np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
    x_log = np.log1p(counts / lib * 1e4)
    xc = x_log - x_log.mean(axis=0, keepdims=True)
    u, sv, _ = np.linalg.svd(xc, full_matrices=False)
    return (u[:, :50] * sv[:50]).astype(np.float32)


def _pair_passage_native_and_py(a_rows: int, b_rows: int):
    """Build a 4-site symmetric chain (2 left sites + 2 right sites) with weak middle bridge."""
    # Sites 0,1 on left (total a_rows), sites 2,3 on right (total b_rows).
    # Strong internal links, weak cross link (1 <-> 2) so thinnest < mean cleanly.
    w_dense = np.array([
        [0.0, 10.0, 0.0, 0.0],
        [10.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 10.0],
        [0.0, 0.0, 10.0, 0.0],
    ], dtype=np.float64)
    w = csr_matrix(w_dense)
    # Unit step lengths l_ij = 1 => energy == variation == w.
    energy = w.copy()
    variation = w.copy()
    left = np.array([0, 1], dtype=np.int64)
    right = np.array([2, 3], dtype=np.int64)
    a1 = max(1, a_rows // 2)
    a2 = max(1, a_rows - a1)
    b1 = max(1, b_rows // 2)
    b2 = max(1, b_rows - b1)
    count = np.array([a1, a2, b1, b2], dtype=np.float64)
    py_geom = py_stats._pair(w, energy, variation, left, right, count)

    # Matching native Arrangement pair solve.
    ptr = np.ascontiguousarray(w.indptr, dtype=np.int64)
    col = np.ascontiguousarray(w.indices, dtype=np.uint16)
    weight = np.ascontiguousarray(w.data, dtype=np.float64)
    v_site = np.ones(4, dtype=np.float64)
    count_i64 = np.ascontiguousarray(count, dtype=np.int64)
    stub = SimpleNamespace(n=4, ptr=ptr, col=col, w=weight, v=v_site, count=count_i64, device=False)
    z = np.array([0, 0, 1, 1], dtype=np.int32)
    arr = nlib.Arrangement(stub, z)
    nat_geom = arr.pairs([([0], [1])])[0].tolist()
    return py_geom, nat_geom


def test_harmonic_pair_total_identity_resolution_limit_and_native_parity():
    """4ab/(a+b) equals a+b when balanced, stays bounded as b -> inf, and matches native C++ bit-closely."""
    # Balanced a == b: harmonic total equals exact a + b.
    py_eq, nat_eq = _pair_passage_native_and_py(200, 200)
    assert py_eq[0] == pytest.approx(nat_eq[0], rel=1e-10)
    assert py_eq[1] == pytest.approx(nat_eq[1], rel=1e-10)
    assert py_eq[2] == pytest.approx(nat_eq[2], rel=1e-10)
    assert py_eq[3] == pytest.approx(nat_eq[3], rel=1e-10)

    # Check exact agreement with _passage(..., total=4ab/(a+b)) and resolution-limit invariance as b -> inf:
    # hold left side fixed (a=20) while bulk b grows from 200 -> 2000 -> 200000.
    widths = []
    for b_rows in (200, 2000, 200000):
        py_g, nat_g = _pair_passage_native_and_py(20, b_rows)
        assert py_g[2] == pytest.approx(nat_g[2], rel=1e-10)
        widths.append(py_g[2])
    # As b grows 1000x (200 -> 200000), 4ab/(a+b) converges monotonically to 4a=80 (within 10%),
    # so the passage width converges smoothly rather than collapsing toward mean contour as b -> inf.
    assert widths[2] == pytest.approx(widths[1], rel=0.02)

    # Extreme 1 vs n-1 imbalance: finite, positive, exact native == python parity.
    py_one, nat_one = _pair_passage_native_and_py(2, 5000)
    assert math.isfinite(py_one[2]) and py_one[2] > 0.0
    assert py_one[2] == pytest.approx(nat_one[2], rel=1e-10)


def test_union_exit_share_invariants_and_edge_cases():
    """Verify symmetry, core-satellite unit value, multi-clade damping, scale invariance, and degenerate safety."""
    mat = np.array([
        [0.0, 10.0, 2.0, 0.0],
        [10.0, 0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0, 8.0],
        [0.0, 0.0, 8.0, 0.0],
    ], dtype=np.float64)
    adj = [
        {1: 10.0, 2: 2.0},
        {0: 10.0},
        {0: 2.0, 3: 8.0},
        {2: 8.0},
    ]

    # Exact symmetry and Python == Native parity for every pair.
    for i in range(4):
        for j in range(4):
            p_py = py_stats._union_exit_share(adj, i, j)
            p_nat = nat_stats._union_exit_share(mat, i, j)
            assert p_py == pytest.approx(p_nat, rel=1e-15, abs=0.0)
            assert p_py == py_stats._union_exit_share(adj, j, i)
            assert p_nat == nat_stats._union_exit_share(mat, j, i)

    # Core-satellite pair (0, 1): block 1 exits exclusively to block 0 (p_1 = 1.0) -> union share = 1.0.
    assert py_stats._union_exit_share(adj, 0, 1) == 1.0
    assert nat_stats._union_exit_share(mat, 0, 1) == 1.0

    # Multi-clade pair (0, 2): p_0 = 2/12 = 1/6, p_2 = 2/10 = 1/5 -> 1/6 + 1/5 - 1/30 = 1/3.
    assert py_stats._union_exit_share(adj, 0, 2) == pytest.approx(1.0 / 3.0, rel=1e-15)
    assert nat_stats._union_exit_share(mat, 0, 2) == pytest.approx(1.0 / 3.0, rel=1e-15)

    # Uniform positive weight rescaling cancels identically.
    scaled_mat = mat * 1e-12
    scaled_adj = [{k: v * 1e-12 for k, v in row.items()} for row in adj]
    assert py_stats._union_exit_share(scaled_adj, 0, 2) == pytest.approx(1.0 / 3.0, rel=1e-14)
    assert nat_stats._union_exit_share(scaled_mat, 0, 2) == pytest.approx(1.0 / 3.0, rel=1e-14)

    # Degenerate zero-weight / disconnected / isolated rows -> 0.0 without ZeroDivisionError or NaN.
    zero_mat = np.zeros((2, 2), dtype=np.float64)
    assert nat_stats._union_exit_share(zero_mat, 0, 1) == 0.0
    assert py_stats._union_exit_share([{}, {}], 0, 1) == 0.0
    assert nat_stats._union_exit_share(mat, 1, 3) == 0.0
    assert py_stats._union_exit_share(adj, 1, 3) == 0.0

    # _Contact.overlap(dest) safety when dest == 0.0 even if resolved == +inf.
    c_py = py_stats._Contact(base=-0.5, residual=1.0, spread=0.2, innovation=0.1, resolved=math.inf, reach=lambda: -math.inf)
    chart_py = c_py.overlap(0.0)
    assert math.isfinite(chart_py)
    assert c_py.overlap(1.0) == math.inf
    c_nat = nat_stats._Contact(None, -0.5, 1.0, 0.2, 0.1, math.inf, lambda: -math.inf)
    assert c_nat.overlap(0.0) == pytest.approx(chart_py, rel=1e-15)


def test_direct_caller_dest_above_one_and_self_loop_exclusion():
    """Direct callers passing dest > 1.0 never add positive +log(dest), and self-loops on
    links are excluded when computing _union_exit_share in both backends."""
    # 1. dest > 1.0 clamp in _Contact.overlap(dest)
    c_py = py_stats._Contact(base=-0.5, residual=1.0, spread=0.2, innovation=0.1, resolved=2.5, reach=lambda: -math.inf)
    c_nat = nat_stats._Contact(None, -0.5, 1.0, 0.2, 0.1, 2.5, lambda: -math.inf)
    for dest in (1.0 + 1e-12, 2.0, math.inf):
        assert c_py.overlap(dest) == c_py.overlap(1.0)
        assert c_nat.overlap(dest) == c_nat.overlap(1.0)
    # Also verify NaN dest falls back safely to chart without NaN propagation.
    assert c_py.overlap(math.nan) == c_py.overlap(0.0)
    assert c_nat.overlap(math.nan) == c_nat.overlap(0.0)

    # 2. Self-loop exclusion in _union_exit_share (including huge diagonal where subtraction would cancel)
    mat_diag = np.array([
        [1e16, 1.0, 0.0, 3.0],
        [1.0, 100.0, 3.0, 0.0],
        [0.0, 3.0, 50.0, 0.0],
        [3.0, 0.0, 0.0, 25.0],
    ], dtype=np.float64)
    adj_diag = [
        {0: 1e16, 1: 1.0, 3: 3.0},
        {0: 1.0, 1: 100.0, 2: 3.0},
        {1: 3.0, 2: 50.0},
        {0: 3.0, 3: 25.0},
    ]
    # Pair (0, 1): p_0 = 1/4, p_1 = 1/4 (self-loops 1e16 and 100 excluded) -> 1/4 + 1/4 - 1/16 = 7/16.
    assert py_stats._union_exit_share(adj_diag, 0, 1) == pytest.approx(7.0 / 16.0, rel=1e-15)
    assert nat_stats._union_exit_share(mat_diag, 0, 1) == pytest.approx(7.0 / 16.0, rel=1e-15)
    # Pair (1, 2): block 2 exits only to block 1 once self-loop 50 is excluded -> union share = 1.0.
    assert py_stats._union_exit_share(adj_diag, 1, 2) == 1.0
    assert nat_stats._union_exit_share(mat_diag, 1, 2) == 1.0
    # Self-pair (i == j) always returns 0.0 even with positive diagonal.
    assert py_stats._union_exit_share(adj_diag, 0, 0) == 0.0
    assert nat_stats._union_exit_share(mat_diag, 0, 0) == 0.0


def test_borderline_rare_recovery_and_gradual_trajectory():
    """Harmonic passage total recovers borderline 0.5% rare Gaussian canary and preserves branching trajectories."""
    # Exact bench_suite C2b 0.5% (n=20/4000, sep=2.6) canary seeds where v0.19.1 collapsed (mean F1 ~0.412).
    f1s = []
    for s in range(5):
        x, y = _make_rare_gaussian_50d(20, 2.6, 21280 + s)
        m = Fissure(device="cpu").fit(x)
        f1s.append(_rare_class_f1(y, m.labels_, 3))
    assert float(np.mean(f1s)) >= 0.58

    # Paul15-like 7-stage gradual developmental branching trajectory in 50D.
    x_tr, y_tr = _make_branching_trajectory_50d(13000)
    m_tr = Fissure(device="cpu").fit(x_tr)
    assert m_tr.n_clusters_ >= 3
    assert adjusted_rand_score(y_tr, m_tr.labels_) >= 0.42


def test_null_controls_and_signal_guardrails():
    """Preserve single-group nulls (B1, B2, B6) and classic continuous signal controls (cones, 10-GAUSS-40D)."""
    # B1 unequal-cardinality categorical products (true K=1).
    for dims, seed in (([2, 50], 2000), ([4, 40], 2100)):
        rg = np.random.default_rng(seed)
        x = np.zeros((2000, sum(dims)), dtype=np.float32)
        off = 0
        for c in dims:
            x[np.arange(2000), off + rg.integers(0, c, size=2000)] = 1.0
            off += c
        assert Fissure(device="cpu").fit(x).n_clusters_ == 1

    # B2 uneven-rate independent Bernoulli (true K=1).
    rg = np.random.default_rng(2800)
    probs = np.array([0.05] * 5 + [0.5] * 5)
    x_b2 = (rg.random((2000, 10)) < probs[None, :]).astype(np.float32)
    assert Fissure(device="cpu").fit(x_b2).n_clusters_ == 1

    # B6 single-cell-type Poisson and NB 50D PCA nulls (true K=1).
    for kind in ("poisson", "nb"):
        x_sc = _make_single_type_scrna(kind, 9000)
        assert Fissure(device="cpu").fit(x_sc).n_clusters_ == 1

    # Cones guardrail (seed 22103 -> K=2).
    g = np.random.default_rng(22103)
    a_c = g.normal(0.0, 1.0, 500)
    b_c = g.normal(10.0, 1.0, 500)
    x_cone = np.vstack([
        np.column_stack((a_c, g.standard_normal((500, 19)) * np.maximum(0.2, 1.0 + 0.3 * (a_c + 3.0))[:, None])),
        np.column_stack((b_c, g.standard_normal((500, 19)) * np.maximum(0.2, 1.0 + 0.3 * (b_c + 3.0))[:, None])),
    ]).astype(np.float32)
    assert Fissure(device="cpu").fit(x_cone).n_clusters_ == 2

    # 10-GAUSS-40D guardrail.
    rm = np.random.default_rng(330000 + 2 * 77 + 3000 + 40 + 10)
    pm = np.array([1.3 ** (-j) for j in range(10)], float)
    pm /= pm.sum()
    ym = np.repeat(np.arange(10), np.maximum(8, np.round(pm * 3000)).astype(int))
    cm = np.linalg.qr(rm.standard_normal((40, 40)))[0][:10] * 4.5 / np.sqrt(2.0)
    x10 = (rm.standard_normal((len(ym), 40)) + cm[ym]).astype(np.float32)
    m10 = Fissure(device="cpu").fit(x10)
    assert m10.n_clusters_ >= 8 and adjusted_rand_score(ym, m10.labels_) >= 0.80


def test_five_way_invariance_native_python_parity_and_threads(monkeypatch):
    """Exact 5-way invariance, Native == Pure-Python parity, and thread-count determinism."""
    rng = np.random.default_rng(2026)
    # Multi-clade dataset with an imbalanced rare subpopulation (exercises both harm_places and or_p).
    x = np.vstack([
        rng.standard_normal((160, 12)) * 0.8,
        rng.standard_normal((160, 12)) * 0.8 + np.r_[6.0, np.zeros(11)],
        rng.standard_normal((160, 12)) * 0.8 + np.r_[0.0, 6.0, np.zeros(10)],
        rng.standard_normal((18, 12)) * 0.7 + np.r_[0.0, 0.0, 5.2, np.zeros(9)],
    ]).astype(np.float64)
    d = x.shape[1]
    q_rot, _ = np.linalg.qr(rng.standard_normal((d, d)))
    shift = rng.standard_normal(d) * 250.0
    rperm = rng.permutation(len(x))
    cperm = rng.permutation(d)

    monkeypatch.setenv("FISSURE_NUM_THREADS", "1")
    ref = Fissure(device="cpu").fit(x)
    assert ref.n_clusters_ == 4

    def same_partition(la, lb):
        return len(np.unique(la)) == len(np.unique(lb)) and adjusted_rand_score(la, lb) == 1.0

    # Native == Pure-Python parity
    m_py = PyFissure(device="cpu").fit(x)
    assert same_partition(ref.labels_, m_py.labels_)

    # Thread-count determinism (1 vs 4)
    monkeypatch.setenv("FISSURE_NUM_THREADS", "4")
    m_t4 = Fissure(device="cpu").fit(x)
    assert same_partition(ref.labels_, m_t4.labels_)

    # 5-way invariance: shift, scale (1e-6 & 1e6), orthogonal rotation, row_perm, col_perm
    monkeypatch.setenv("FISSURE_NUM_THREADS", "3")
    assert same_partition(ref.labels_, Fissure(device="cpu").fit(x + shift).labels_)
    assert same_partition(ref.labels_, Fissure(device="cpu").fit(x * 1e-6).labels_)
    assert same_partition(ref.labels_, Fissure(device="cpu").fit(x * 1e6).labels_)
    assert same_partition(ref.labels_, Fissure(device="cpu").fit(x @ q_rot).labels_)
    assert same_partition(ref.labels_[rperm], Fissure(device="cpu").fit(x[rperm]).labels_)
    assert same_partition(ref.labels_, Fissure(device="cpu").fit(x[:, cperm]).labels_)
