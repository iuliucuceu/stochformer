"""Time grids for the FM/dual velocity-ODE sampler and its density.

WHY THIS EXISTS
---------------
`sampling._velocity_ode_sample` integrates the velocity head with Heun on
`linspace(T_min, T_max, steps + 1)`. On the linear path `x_t = t theta +
(1 - t) eps` the noise level in data units is `sigma = (1 - t) / t`, so a
uniform `dt = 0.005` (200 steps) takes its LAST step from `sigma = 0.005`
straight to 0. Nothing narrower than that step can be resolved: the final
trapezoid averages the steep slope at `1 - dt` with the flat one at `t = 1`
and removes only half, which leaves a width floor of `dt / 2`.

Sampled sd over true sd at posterior width `w` (network units), 200 steps,
with exact Gaussian fields through the repo sampler (deterministic; pinned by
`tests/test_fm_time_grid.py::test_exact_field_uniform_broadens_and_lnsigma_does_not`):

    w            0.03    0.01    0.005   0.003   0.001
    "uniform"    1.003   1.027   1.096   1.260   2.660
    "lnsigma"    1 to within 1.5e-3 at every w

Trained networks broaden on "uniform" too, by less than the exact field.

THE "lnsigma" GRID
------------------
`steps` Heun steps, the same count as "uniform", spent as

    T_min  ->  t(sigma_max)                         one step
    t(sigma_max) ... t(sigma_min)                   steps - 2 steps, uniform in ln(sigma)
    t(sigma_min)  ->  T_max                         one step

with `t(sigma) = 1 / (1 + sigma)` and `(sigma_max, sigma_min)` the run's own
values (`DiffusionMetadata`). It starts at `T_min` and ends at `T_max` exactly,
so the source and the data end are the ones the "uniform" grid integrates
between; only the spacing changes. Reusing the run's sigma range is deliberate:
it is the range the DSM twin's reverse SDE already steps through, uniformly in
ln(sigma), so the two objectives are sampled on the same noise levels.

The two end steps are large on purpose and each has a guard, because both
`sigma` fields are otherwise INERT for the linear path and a default left in a
YAML must not silently set the sampler's resolution:

  * noise end: one Heun step from `T_min` to `t(sigma_max)`. Its width error
    grows fast as `sigma_max` drops (several percent at 3 with exact fields),
    so it is refused below `MIN_SIGMA_MAX`.
  * data end: one Heun step from `sigma_min` to 0, which is this grid's own
    `dt / 2` floor (about `sigma_min / 2`). Refused when that step is longer
    than the uniform grid's step at the same count, `1 - t(sigma_min) >
    (T_max - T_min) / steps` (on the linear path `1 - t(sigma_min) =
    sigma_min / (1 + sigma_min)`): past that point "lnsigma" would be COARSER
    at the data end than the grid it replaces. At 200 steps the bound is
    `sigma_min <= 0.005`.

`log_prob._fm_latent_log_q_fn` builds its grid with the same function
(`sampling._fm_time_grid`) from the same resolved `time_grid`, so the proposal
density and the draws cannot be put on different grids. The density integrates
the flow with RK4 (probjax `odeint`) and the draws with Heun: on "lnsigma" both
are converged and the density describes the drawn width; on "uniform" they are
different maps for posterior directions narrower than ~0.01 network units, and
`log_prob_posterior` warns (`test_density_matches_the_draws_on_lnsigma` and
`test_density_does_not_match_the_draws_on_uniform`, same test file).

Paths: the two one-sided paths. Linear ("stochastic_interpolant"), `t(sigma) =
1 / (1 + sigma)`, and trig, `x_t = sin(pi t/2) theta + cos(pi t/2) eps`, so
`sigma = cot(pi t/2)` and `t(sigma) = (2/pi) arctan(1/sigma)`. Same steps, same
sigma range, same end steps; only `t(sigma)` differs. The uniform grid is worse
on trig than on linear: its last step spans sigma from `tan(pi dt/2)` = 0.0079
(200 steps) to 0, against 0.005. On "vp_equiv" `sigma(t) = sigma_min
(sigma_max / sigma_min)^(1 - t)`, so the uniform grid is already uniform in
ln(sigma) and is returned unchanged. "ot" is two-sided and is refused.

Env: `lnsigma_grid` is pure numpy and `fm_time_grid` imports jax, but importing
this module loads jax anyway (through the `simreturn.training` package).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..training.config import TIME_GRID_KINDS

__all__ = [
    "TIME_GRID_KINDS",
    "MIN_SIGMA_MAX",
    "validate_time_grid",
    "lnsigma_grid",
    "fm_time_grid",
]

#: Smallest `sigma_max` the "lnsigma" grid accepts: the noise-end step then
#: spans at most 1/6 of the time axis (see the module docstring for the errors).
MIN_SIGMA_MAX: float = 5.0


def validate_time_grid(kind: Any) -> str:
    """`kind` as a known grid name, `None` meaning the default ("uniform")."""
    kind = "uniform" if kind is None else str(kind)
    if kind not in TIME_GRID_KINDS:
        raise ValueError(f"time_grid must be one of {TIME_GRID_KINDS}; got {kind!r}.")
    return kind


#: `t(sigma)` per one-sided path, `sigma = gamma_t / m_t`. Both are decreasing in
#: sigma and map (0, inf) onto (0, 1); everything else in the grid is shared.
_T_OF_SIGMA = {
    "stochastic_interpolant": lambda s: 1.0 / (1.0 + s),
    "trig": lambda s: (2.0 / np.pi) * np.arctan(1.0 / s),
}


def lnsigma_grid(
    T_min: float, T_max: float, steps: int, sigma_min: float | None, sigma_max: float | None,
    path_kind: str = "stochastic_interpolant",
) -> np.ndarray:
    """The "lnsigma" grid, `(steps + 1,)` float64, increasing.

    `path_kind` picks `t(sigma)`: "stochastic_interpolant" (linear, the
    default) or "trig". Pure numpy so the tests and the exact-field checks can
    use it without jax. Raises on every bound that would make it coarse; see
    the module docstring.
    """
    if path_kind not in _T_OF_SIGMA:
        raise NotImplementedError(
            f"time_grid='lnsigma' is defined for the one-sided linear and trig paths "
            f"{tuple(_T_OF_SIGMA)}; got path_kind={path_kind!r}.")
    t_of_sigma = _T_OF_SIGMA[path_kind]
    steps = int(steps)
    T_min, T_max = float(T_min), float(T_max)
    if steps < 3:
        raise ValueError(
            f"time_grid='lnsigma' needs at least 3 steps (two end steps plus one "
            f"in ln sigma); got {steps}.")
    if sigma_min is None or sigma_max is None:
        raise ValueError(
            "time_grid='lnsigma' takes its sigma range from the checkpoint's "
            f"diffusion metadata, which has sigma_min={sigma_min!r}, "
            f"sigma_max={sigma_max!r}.")
    sigma_min, sigma_max = float(sigma_min), float(sigma_max)
    if not 0.0 < sigma_min < sigma_max:
        raise ValueError(
            f"time_grid='lnsigma' needs 0 < sigma_min < sigma_max; got "
            f"sigma_min={sigma_min:g}, sigma_max={sigma_max:g}.")
    if sigma_max < MIN_SIGMA_MAX:
        raise ValueError(
            f"time_grid='lnsigma': sigma_max={sigma_max:g} is below {MIN_SIGMA_MAX:g}, "
            f"so the single step from T_min to t(sigma_max) = {t_of_sigma(sigma_max):.3f} "
            "is too long for Heun (5.7% width error at sigma_max = 3 with exact fields).")
    last = 1.0 - t_of_sigma(sigma_min)
    uniform_step = (T_max - T_min) / steps
    if last > uniform_step:
        raise ValueError(
            f"time_grid='lnsigma': sigma_min={sigma_min:g} makes the last step "
            f"({last:.3g} in t) longer than the uniform grid's ({uniform_step:.3g} at "
            f"{steps} steps), i.e. coarser at the data end than the grid it replaces. "
            "Lower the run's sigma_min or raise num_steps.")

    sigma = np.exp(np.linspace(np.log(sigma_max), np.log(sigma_min), steps - 1))
    grid = np.concatenate([[T_min], t_of_sigma(sigma), [T_max]])
    # float32 is the coarsest dtype the samplers run in: near t = 1 its spacing is
    # 6e-8 against steps of sigma_min * d ln(sigma) (6e-6 at sigma_min = 1e-4,
    # sigma_max = 10, 200 steps).
    if not np.all(np.diff(grid.astype(np.float32)) > 0.0):
        raise ValueError(
            "time_grid='lnsigma': the grid is not strictly increasing in float32 "
            f"(T_min={T_min:g}, T_max={T_max:g}, sigma_min={sigma_min:g}, "
            f"sigma_max={sigma_max:g}, steps={steps}).")
    return grid


def fm_time_grid(
    kind: Any, *, T_min: float, T_max: float, steps: int, path_kind: str,
    sigma_min: float | None = None, sigma_max: float | None = None,
):
    """The velocity-ODE time grid, `(steps + 1,)` jnp array from `T_min` to `T_max`.

    "uniform" (and every grid on "vp_equiv") is exactly `jnp.linspace(T_min,
    T_max, steps + 1)`, so uniform draws stay bit-identical to the samplers'
    original grid (pinned by `test_uniform_grid_is_the_old_expression_bit_for_bit`
    in `tests/test_fm_time_grid.py`).
    """
    import jax.numpy as jnp

    kind = validate_time_grid(kind)
    if kind == "uniform" or path_kind == "vp_equiv":
        return jnp.linspace(T_min, T_max, int(steps) + 1)
    if path_kind not in _T_OF_SIGMA:
        raise NotImplementedError(
            f"time_grid={kind!r} is defined for the one-sided linear path "
            f"('stochastic_interpolant') and the trig path; got path_kind={path_kind!r}.")
    return jnp.asarray(lnsigma_grid(T_min, T_max, steps, sigma_min, sigma_max,
                                    path_kind=path_kind))
