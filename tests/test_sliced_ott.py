"""simreturn.inference.sliced_ott and support_outliers (backgrounds env: ott-jax, JAX_ENABLE_X64=True).

Imports are lazy: sliced_ott needs ott, which the frozen simformer env does not have.
"""
import numpy as np
import pytest

pytestmark = pytest.mark.backgrounds


@pytest.fixture(scope="module")
def so():
    pytest.importorskip("ott")
    import jax

    if not jax.config.jax_enable_x64:
        pytest.skip("sliced_ott needs JAX_ENABLE_X64=True")
    from simreturn.inference import sliced_ott

    return sliced_ott


def test_parity_with_the_numpy_oracle(so):
    rng = np.random.default_rng(0)
    x, y = 0.1 + 1.2 * rng.normal(size=(3000, 7)), rng.normal(size=(3000, 7))
    V = so.unit_directions(7, 300, seed=1)
    co, cn = so.ott_slice_costs(x, y, V), so.np_slice_costs(x, y, V)
    assert np.max(np.abs(co - cn) / cn) < 1e-12                       # uniform_solver: sort and pair
    w = np.exp(rng.normal(size=3000))
    cw, cnw = so.ott_slice_costs(x, y[:2000], V, a=w), so.np_slice_costs(x, y[:2000], V, a=w)
    assert np.max(np.abs(cw - cnw) / cnw) < 1e-9                       # quantile_solver: weighted, n != m


def test_a_dilation_reads_r_minus_one_for_any_shape(so):
    rng = np.random.default_rng(2)

    def banana(n):                                                     # mean 0, strongly curved
        z = rng.normal(size=(n, 5))
        z[:, 1] += 1.5 * (z[:, 0] ** 2 - 1)
        return z

    a, p = banana(8000), banana(8000)
    v = so.sliced_w2(1.3 * p, a, n_proj=1000, seed=3)["sliced_w2"]
    assert abs(v - 0.3) < 0.03            # exact 0.3; null floor ~0.03 at n = 8000 adds in quadrature


def test_the_parity_guard_stops_the_caller(so, monkeypatch):
    rng = np.random.default_rng(5)
    x, y = rng.normal(size=(500, 4)), rng.normal(size=(500, 4))
    real = so.np_slice_costs
    monkeypatch.setattr(so, "np_slice_costs", lambda *a, **k: real(*a, **k) * (1 + 1e-6))
    with pytest.raises(RuntimeError, match="parity"):
        so.sliced_w2(x, y, n_proj=50, seed=0)


def test_trim_far_drops_a_handful_and_keeps_a_feature():
    from simreturn.inference.support_outliers import trim_far

    rng = np.random.default_rng(4)
    names = ["a", "b", "c", "d"]
    ref = rng.normal(size=(50000, 4))
    ref_e = np.column_stack([ref, rng.normal(size=50000)])            # a support chain with one more param
    sup = [(ref_e, names + ["e"]), (ref, names)]
    cloud = 1.3 * rng.normal(size=(10000, 5))                         # broader but legitimate
    keep, rec = trim_far(cloud, names + ["e"], sup)
    assert rec["n_far"] == 0 and keep.all()
    cloud[:5, 2] = 40.0                                               # a handful of massive outliers
    keep, rec = trim_far(cloud, names + ["e"], sup)
    assert rec["dropped"] and rec["n_far"] == 5 and int((~keep).sum()) == 5
    cloud[5:8, 4] = -40.0                                             # outliers in the partial param too
    keep, rec = trim_far(cloud, names + ["e"], sup)
    assert rec["n_far"] == 8 and "e" in rec["where_top"]
    cloud[:300, 2] = 40.0                                             # 3%: a real feature, kept
    keep, rec = trim_far(cloud, names + ["e"], sup)
    assert rec["kept_as_feature"] and not rec["dropped"] and keep.all()
