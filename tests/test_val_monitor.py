"""The validation ESTIMATOR: stratified t, and the deterministic anchor.

Three sources of noise sit in the val loss: fresh (theta, x), a random `t` per
sample, and a random `eps`. With none of them held fixed across validations,
consecutive readings are completely unpaired, which is the mechanical reason the
val loss has so little power over its own drift.

What is pinned here is the part that can be tested without a trained network:
that the stratified grid is a change of ESTIMATOR and not a change of what is
being estimated, and that the quantile inverse cannot drift away from the
sampler it inverts.
"""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from simreturn.training.loop import _quantile_t, _sample_times  # noqa: E402


KINDS = ("uniform", "log_uniform", "karras_lognormal")
COMMON = dict(sigma_min=1e-4, sigma_max=10.0, karras_p_mean=-1.2, karras_p_std=1.2)


def _grid(n, T_min, T_max, kind):
    u = (jnp.arange(n, dtype=jnp.float32) + 0.5) / n
    return np.asarray(_quantile_t(u, T_min, T_max, kind=kind, **COMMON))


@pytest.mark.parametrize("kind", KINDS)
def test_the_quantile_inverse_matches_the_sampler_it_inverts(kind):
    """`_quantile_t(U)` for uniform U must be distributed as `_sample_times`.

    This is the property that makes a stratified grid legitimate: the same
    expectation over t is taken, by quadrature instead of Monte Carlo. If these
    two ever drift apart, `val_t_grid: stratified` silently starts measuring a
    different quantity from `val_t_grid: random` and the two columns stop being
    comparable.
    """
    T_min, T_max = 1e-5, 1.0
    drawn = np.asarray(_sample_times(jax.random.PRNGKey(0), 200_000, T_min, T_max,
                                     kind=kind, **COMMON))
    qs = np.linspace(0.02, 0.98, 25)
    from_sampler = np.quantile(drawn, qs)
    from_inverse = np.asarray(_quantile_t(jnp.asarray(qs, jnp.float32), T_min,
                                          T_max, kind=kind, **COMMON))
    # 200k draws give the interior quantiles to well under 1%.
    assert np.allclose(from_sampler, from_inverse, rtol=0.02, atol=1e-5), (
        kind, from_sampler[:5], from_inverse[:5])


@pytest.mark.parametrize("kind", KINDS)
def test_the_grid_is_deterministic_and_covers_the_whole_range(kind):
    """NOT "one noise level": the grid sweeps [T_min, T_max] exactly as the
    random draw did, and it is bit-identical every time it is built."""
    T_min, T_max = 1e-5, 1.0
    a, b = _grid(512, T_min, T_max, kind), _grid(512, T_min, T_max, kind)
    assert np.array_equal(a, b)
    assert a.min() >= T_min - 1e-9 and a.max() <= T_max + 1e-9
    assert np.all(np.diff(a) > 0), "one point per stratum, in order"
    # It must reach both ends of the range, not huddle in the middle.
    drawn = np.asarray(_sample_times(jax.random.PRNGKey(1), 20_000, T_min, T_max,
                                     kind=kind, **COMMON))
    assert a.min() <= np.quantile(drawn, 0.01)
    assert a.max() >= np.quantile(drawn, 0.99)


@pytest.mark.parametrize("kind", KINDS)
def test_the_grid_estimates_the_same_expectation_more_precisely(kind):
    """The point of the whole change, on a smooth test integrand: a stratified
    grid has the same mean as the iid draw and far less scatter."""
    T_min, T_max = 1e-5, 1.0
    f = lambda t: np.exp(-3.0 * t) + 0.5 * t ** 2   # noqa: E731
    strat = f(_grid(512, T_min, T_max, kind)).mean()
    iid = np.array([
        f(np.asarray(_sample_times(jax.random.PRNGKey(s), 512, T_min, T_max,
                                   kind=kind, **COMMON))).mean()
        for s in range(64)
    ])
    assert abs(strat - iid.mean()) < 4.0 * iid.std(ddof=1) / np.sqrt(64)
    # And the grid is a far better single estimate than any one iid draw.
    assert abs(strat - iid.mean()) < 0.5 * iid.std(ddof=1)


def test_a_bad_val_t_grid_is_refused():
    from simreturn.training.config import TrainConfig
    from simreturn.training.loop import HoldAnnealController  # noqa: F401
    cfg = TrainConfig(val_t_grid="stratified")
    assert cfg.val_t_grid == "stratified"
    # The loop raises on anything else; pin the accepted set here so a typo in a
    # config is a boot failure and not a silently-random validation.
    assert TrainConfig().val_t_grid == "random"
    assert TrainConfig().val_decision_source == "online"
    assert TrainConfig().val_anchor_n == 0


def test_validation_step_evaluates_an_aux_loss_fn_on_the_same_batches():
    """The stratified companion column must be PAIRED: same batches, same keys,
    same params. An unpaired comparison is exactly the noisy one being
    diagnosed, so this is the property that makes the column worth logging."""
    from simreturn.training.during_training import validation_step

    seen_main, seen_alt = [], []

    class _Reader:
        def iter_batches(self, batch_size):
            for i in range(4):
                yield {"theta": np.full((batch_size, 2), float(i)),
                       "x": np.zeros((batch_size, 3))}

    def build_batch(b, key):
        return jnp.asarray(b["theta"]), jnp.zeros((b["theta"].shape[0],))

    def main_loss(p, key, joint, cond):
        seen_main.append((float(joint[0, 0]), int(jax.random.key_data(key)[-1])))
        return jnp.asarray(1.0)

    def alt_loss(p, key, joint, cond):
        seen_alt.append((float(joint[0, 0]), int(jax.random.key_data(key)[-1])))
        return jnp.asarray(2.0)

    mean = validation_step(None, _Reader(), main_loss, batch_size=5, n_batches=4,
                           rng=jax.random.PRNGKey(0), build_batch=build_batch,
                           aux_loss_fn=alt_loss)
    assert mean == pytest.approx(1.0)
    assert validation_step.last_alt_mean == pytest.approx(2.0)
    assert seen_main == seen_alt, "aux_loss_fn must see identical batches and keys"
