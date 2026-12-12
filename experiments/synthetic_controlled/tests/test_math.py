"""Deterministic tests of the mathematics (run: python -P -m pytest experiments/synthetic_controlled/tests -q).

Sections refer to the study prompt (revised version): 3.1-3.4 formulation and
calibration, 9.2 interpretation identity, 11.0 metric audit, E03 duplication, E07
dependence controls.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import core  # noqa: E402
import evaluate as ev  # noqa: E402
import generators as gen  # noqa: E402
from methods import RMFCM as R  # noqa: E402
from methods.FCM import FCM  # noqa: E402
from methods.FCM_MFCM import FCM_MFCM  # noqa: E402

RNG = np.random.default_rng(12345)


def toy(n=60, p=3, c=3, seed=0):
    r = np.random.default_rng(seed)
    X = np.vstack([r.normal(k * 3, 1 + k, size=(n // c, p)) for k in range(c)])
    return X


# ---------------------------------------------------------------- 3.1 equivalence with the repository
@pytest.mark.parametrize("lam", [0.0, 1e-3, 0.05, 2.0])
def test_run_rmfcm_matches_repository(lam):
    X = toy()
    centers = [0, 25, 50]
    a = core.run_rmfcm(X, centers, 2.0, lam)
    b = R.RMFCM(X, centers, 2.0, lam, interpretation=False)
    assert a["J"] == pytest.approx(b[0], rel=0, abs=0)
    assert np.array_equal(a["labels"], b[1])
    assert np.array_equal(a["Z"], b[2])
    assert a["n_iter"] == b[3]
    assert a["J"] == pytest.approx(a["J_local"] + lam * a["J_global"], rel=1e-12)


def test_reduced_objective_equals_original_at_optimal_U():
    X = toy(p=4)
    V = X[[1, 30, 55]]
    D = core.distances(X, V)
    for lam in [0.0, 0.01, 1.0]:
        U, Z = R.update_membership(D, 2.0, lam)
        A, B, S = core.reduced_costs(D, 2.0, lam)
        Jl, Jg = core.objective_parts(U, Z, D, 2.0)
        assert Jl + lam * Jg == pytest.approx(float(np.sum(Z ** 2 * S)), rel=1e-10)


def test_membership_solves_convex_subproblem():
    """Compare the closed form with an independent numerical minimization for one object."""
    r = np.random.default_rng(3)
    p, c, m = 3, 2, 2.0
    d = r.uniform(0.1, 4.0, size=(p, c))
    for lam in [0.0, 0.3, 3.0]:
        U, Z = R.update_membership(d[:, None, :], m, lam)
        u0 = U[:, 0, :]

        def f(u):
            u = u.reshape(p, c)
            return np.sum(u ** m * d) + lam * np.sum(u.sum(axis=0) ** m * d.sum(axis=0))

        cons = [{"type": "eq", "fun": lambda u: u.sum() - 1.0}]
        res = minimize(f, np.full(p * c, 1.0 / (p * c)), bounds=[(0, 1)] * (p * c), constraints=cons,
                       method="SLSQP", options={"ftol": 1e-14, "maxiter": 500})
        assert f(u0.ravel()) <= res.fun + 1e-9


# ---------------------------------------------------------------- 3.4 deterministic example
def test_threshold_example_1_over_196():
    x = np.array([[0.0, 0.0]])
    V = np.array([[0.0, 10.0], [1.0, 1.0]])
    D = core.distances(x, V)
    A, B, S0 = core.reduced_costs(D, 2.0, 0.0)
    assert A[0, 0] == 0.0 and B[0, 0] == 100.0
    assert A[0, 1] == pytest.approx(0.5) and B[0, 1] == pytest.approx(2.0)
    for lam, expect in [(1 / 196 * 0.5, 0), (1 / 196 * 2.0, 1)]:
        _, Z = R.update_membership(D, 2.0, lam)
        assert int(np.argmax(Z[0])) == expect
    _, Z = R.update_membership(D, 2.0, 1 / 196)
    assert Z[0, 0] == pytest.approx(Z[0, 1], rel=1e-9)  # tie at the threshold
    _, Z = R.update_membership(D, 2.0, 0.0)   # lambda = 0: zero unit cost -> all mass to group 1
    assert Z[0, 0] == 1.0


def test_zero_dissimilarities_rules():
    x = np.array([[1.0, 2.0, 3.0]])
    V = np.array([[1.0, 2.0, 9.0], [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  # partial, total coincidence
    D = core.distances(x, V)
    for lam in [0.0, 0.5]:
        U, Z = R.update_membership(D, 2.0, lam)
        assert U.sum() == pytest.approx(1.0) and np.all(U >= 0)
        if lam > 0:
            assert Z[0, 1] == 1.0          # only exact coincidence has zero cost when lam > 0
        else:
            assert Z[0, 0] == pytest.approx(0.5) and Z[0, 1] == pytest.approx(0.5)  # two zero-cost groups
        # inside group 0 the mass stays on the two zero coordinates, uniformly
        if Z[0, 0] > 0:
            assert U[0, 0, 0] == pytest.approx(U[1, 0, 0]) and U[2, 0, 0] == 0.0


def test_tiny_positive_distances_are_not_zero():
    x = np.array([[0.0, 0.0]])
    V = np.array([[1e-9, 5.0], [3.0, 3.0]])
    D = core.distances(x, V)
    U, Z = R.update_membership(D, 2.0, 1e-3)
    assert np.all(np.isfinite(U)) and U.sum() == pytest.approx(1.0)
    A, B, S = core.reduced_costs(D, 2.0, 1e-3)
    assert A[0, 0] > 0


# ---------------------------------------------------------------- 3.2 properties
def test_bounds_of_S_and_equality():
    X = toy(p=5)
    D = core.distances(X, X[[0, 20, 40]])
    p, m = 5, 2.0
    A, B, S = core.reduced_costs(D, m, 0.0)
    assert np.all(A >= 0) and np.all(A <= p ** (-m) * B * (1 + 1e-12))
    d = np.full((p, 1, 1), 2.0)
    A1, B1, _ = core.reduced_costs(d, m, 0.0)
    assert A1[0, 0] == pytest.approx(p ** (-m) * B1[0, 0])


def test_within_group_ratios_do_not_depend_on_lambda():
    X = toy(p=4)
    D = core.distances(X, X[[3, 33, 44]] + 0.137)
    U1, _ = R.update_membership(D, 2.0, 0.0)
    U2, _ = R.update_membership(D, 2.0, 5.0)
    r1 = U1 / U1.sum(axis=0, keepdims=True)
    r2 = U2 / U2.sum(axis=0, keepdims=True)
    assert np.allclose(r1, r2, rtol=1e-10)


def test_p1_is_fcm_scaled():
    X = toy(p=1)
    V = X[[0, 25, 50]] + 0.137
    D = core.distances(X, V)
    lam = 0.7
    U, Z = R.update_membership(D, 2.0, lam)
    d = D[0]
    fcm = (1.0 / d) / (1.0 / d).sum(axis=1, keepdims=True)
    assert np.allclose(Z, fcm, rtol=1e-10)
    Jl, Jg = core.objective_parts(U, Z, D, 2.0)
    assert Jl + lam * Jg == pytest.approx((1 + lam) * np.sum(fcm ** 2 * d), rel=1e-10)


def test_large_lambda_tends_to_fcm_memberships():
    X = toy(p=3)
    D = core.distances(X, X[[0, 25, 50]] + 0.137)
    _, Z = R.update_membership(D, 2.0, 1e8)
    B = D.sum(axis=0)
    fcm = (1.0 / B) / (1.0 / B).sum(axis=1, keepdims=True)
    assert np.allclose(Z, fcm, atol=1e-6)


def test_sqrtS_triangle_counterexample():
    # p = m = 2, displacements (1,0), (0,1), (1,1): sqrt S = sqrt lam, sqrt lam, sqrt(1/2 + 2 lam)
    def sqrtS(dx, lam):
        d = np.asarray(dx, float)[:, None, None] ** 2
        return np.sqrt(core.reduced_costs(d, 2.0, lam)[2][0, 0])
    for lam, violated in [(0.1, True), (0.3, False)]:
        lhs = sqrtS([1, 1], lam)
        rhs = sqrtS([1, 0], lam) + sqrtS([0, 1], lam)
        assert (lhs > rhs) == violated


# ---------------------------------------------------------------- 3.3 calibration
def test_calibration_example_columns():
    X = np.column_stack([[-2, -1, 0, 1, 2], [0, 0, 0, 0, 1], [7, 7, 7, 7, 7]]).astype(float)
    Xe, keep = core.drop_constant(X)
    assert list(keep) == [0, 1]
    cal = core.calibrate(Xe, 2.0)
    assert cal["p"] == 2 and list(cal["Jplus"]) == [0] and cal["H"] == 1.0 and cal["lam"] == 0.25


def test_calibration_empty_and_degenerate():
    X = np.column_stack([[0, 0, 0, 0, 1], [1, 1, 1, 0, 1]]).astype(float)
    cal = core.calibrate(X, 2.0)
    assert cal["lam"] == 0.0 and cal["status"] == "empty_Jplus" and np.isnan(cal["H"])
    with pytest.raises(ValueError):
        core.drop_constant(np.ones((5, 2)))
    b = np.array([0, 1, 0, 1, 0, 1], float)[:, None]   # balanced binary, even n
    cal = core.calibrate(np.column_stack([b, np.arange(6.0)]), 2.0)
    assert cal["mad"][0] == 0.5 and cal["nJplus"] == 2


def test_calibration_invariances():
    X = toy(p=3)
    lam = core.calibrate(X, 2.0)["lam"]
    assert core.calibrate(X + 13.0, 2.0)["lam"] == pytest.approx(lam, rel=1e-12)
    assert core.calibrate(X[:, [2, 0, 1]], 2.0)["lam"] == pytest.approx(lam, rel=1e-12)
    assert core.calibrate(X * 37.0, 2.0)["lam"] == pytest.approx(lam, rel=1e-10)
    Y = X.copy()
    Y[:, 0] *= 10
    assert core.calibrate(Y, 2.0)["lam"] != pytest.approx(lam, rel=1e-6)


def test_auxiliary_criterion_minimizer():
    rmin, rmax, p, m = 0.3, 2.0, 3, 2.0
    grid = np.logspace(-6, 1, 20001)
    lam_star = grid[np.argmin(core.auxiliary_criterion(grid, rmin, rmax, p, m))]
    assert lam_star == pytest.approx(rmin / rmax * p ** (-m), rel=2e-3)


# ---------------------------------------------------------------- E03 uniform duplication
@pytest.mark.parametrize("q", [2, 5, 10])
def test_uniform_duplication_identities(q):
    X = toy(p=2)
    V = X[[0, 25, 50]]
    m = 2.0
    cal, cal_q = core.calibrate(X, m), core.calibrate(np.repeat(X, q, axis=1), m)
    assert cal_q["H"] == pytest.approx(cal["H"]) and cal_q["lam"] == pytest.approx(q ** (-m) * cal["lam"])
    D = core.distances(X, V)
    Dq = core.distances(np.repeat(X, q, axis=1), np.repeat(V, q, axis=1))
    A, B, S = core.reduced_costs(D, m, cal["lam"])
    Aq, Bq, Sq = core.reduced_costs(Dq, m, cal_q["lam"])
    assert np.allclose(Aq, q ** (1 - m) * A) and np.allclose(Bq, q * B) and np.allclose(Sq, q ** (1 - m) * S)
    _, Z = R.update_membership(D, m, cal["lam"])
    _, Zq = R.update_membership(Dq, m, cal_q["lam"])
    assert np.allclose(Z, Zq, rtol=1e-10)
    a = core.run_rmfcm(X, [0, 25, 50], m, cal["lam"])
    b = core.run_rmfcm(np.repeat(X, q, axis=1), [0, 25, 50], m, cal_q["lam"])
    assert np.array_equal(a["labels"], b["labels"])
    assert b["J"] == pytest.approx(q ** (1 - m) * a["J"], rel=1e-6)


# ---------------------------------------------------------------- 9.2 interpretation identity
def test_T_equals_J_plus_B():
    X = toy(p=3)
    res = core.run_rmfcm(X, [0, 25, 50], 2.0, 0.01)
    T, J, B, V, g, mass = R.interpretation_ssq(X, res["U"], res["Z"], 2.0, 0.01, res["V"])
    assert np.allclose(T, J + B, rtol=1e-10)


# ---------------------------------------------------------------- 11.0 metric audit
def test_legacy_fuzzy_pair_count_can_be_negative():
    Z = np.full((3, 2), 0.5)
    y = np.array([0, 1, 1])
    import metrics as legacy
    a, b, c, d = legacy.fuzzy_pair_counts(Z, y)
    assert a == pytest.approx(-0.25)          # manuscript/implementation: a = (sum N^2 - n)/2
    a2, b2, c2, d2, P, T, M = ev.coassoc_counts(Z, y)
    assert min(a2, b2, c2, d2) >= 0 and a2 + b2 + c2 + d2 == pytest.approx(M)


def test_coassoc_equals_crisp_ari_and_jaccard():
    from sklearn.metrics import adjusted_rand_score
    r = np.random.default_rng(1)
    y = r.integers(0, 3, 80)
    lab = (y + (r.random(80) < 0.3)) % 3
    Z = np.eye(3)[lab]
    assert ev.fari_co(Z, y) == pytest.approx(adjusted_rand_score(y, lab), abs=1e-12)
    import metrics as legacy
    assert ev.fj_co(Z, y) == pytest.approx(legacy.fuzzy_jaccard(Z, y), abs=1e-12)
    perm = r.permutation(80)
    assert ev.fari_co(Z[perm], y[perm]) == pytest.approx(ev.fari_co(Z, y))


def test_fr_crisp_relation_to_rand():
    from sklearn.metrics import rand_score
    import metrics as legacy
    r = np.random.default_rng(2)
    y = r.integers(0, 4, 50)
    lab = (y + (r.random(50) < 0.4)) % 4
    fr = legacy.FR_Index(np.eye(4)[lab], y)
    assert fr == pytest.approx(1 - (2 / 4) * (1 - rand_score(y, lab)), abs=1e-12)


# ---------------------------------------------------------------- baselines equivalence (p = 2)
def test_fcm_mfcm_equals_fcm_for_p2():
    X = toy(p=2)
    a = FCM(X, [0, 25, 50], 2.0)
    b = FCM_MFCM(X, [0, 25, 50], 2.0, 0.5)
    la = np.argmax(a[2], axis=1)
    assert np.mean(la == b[1]) > 0.99


# ---------------------------------------------------------------- E07 dependence control
def test_dependence_permutation_preserves_marginals_and_lambda():
    cond = {"mus": [[0, 0], [0, 3]], "Sigmas": [np.eye(2), np.eye(2)], "props": [0.5, 0.5], "n": 200}
    s0 = gen.sample(cond, 0, 0)
    lam0 = core.calibrate(s0["X"], 2.0)["lam"]
    for mode in ["positive", "negative", "permuted"]:
        c2 = dict(cond, dependence={"col": 1, "ref": 0, "mode": mode})
        s = gen.sample(c2, 0, 0)
        for i in range(2):
            assert np.array_equal(np.sort(s["X"][s["y"] == i, 1]), np.sort(s0["X"][s0["y"] == i, 1]))
        assert core.calibrate(s["X"], 2.0)["lam"] == pytest.approx(lam0, rel=1e-12)


def test_paired_latents_and_group_sizes():
    assert list(gen.group_sizes(500, [0.9, 0.1])) == [450, 50]
    assert gen.group_sizes(7, [1 / 3, 1 / 3, 1 / 3]).sum() == 7
    c1 = {"mus": [[0, 0], [0, 1]], "Sigmas": [np.eye(2), np.eye(2)], "props": [0.5, 0.5], "n": 100}
    c2 = dict(c1, Sigmas=[np.diag([4.0, 1.0]), np.eye(2)])
    a, b = gen.sample(c1, 1, 3), gen.sample(c2, 1, 3)
    assert np.allclose(a["X"][a["y"] == 1], b["X"][b["y"] == 1])     # same latent noise
    assert np.allclose(a["X"][a["y"] == 0][:, 0] * 2, b["X"][b["y"] == 0][:, 0])
