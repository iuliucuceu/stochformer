"""The simulator pacer prints progress + the NaN guard fires inside _simulate_chunked.

Runs in either env (only uses numpy + jax PRNG + the offline_writer module
itself; no backgrounds physics).
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _restore_x64():
    """`offline_writer` import unconditionally enables JAX x64; restore on teardown.

    Without this, subsequent tests that train the simformer (Haiku conv layers
    initialised in f32) hit a cross-dtype error in `lax.conv_general_dilated`.
    """
    import jax

    prior = jax.config.read("jax_enable_x64")
    yield
    jax.config.update("jax_enable_x64", prior)


def test_pacer_emits_progress_lines(capsys, monkeypatch):
    import jax

    from simreturn.core.pacer import Pacer
    from simreturn.simulator import offline_writer

    # Stub out the heavy `simulate_batch_jax` so the test stays under 1s.
    # Returns finite (B, n_cg) float32 noise.
    def _fake_sim(key, thetas, ctx):
        import jax.numpy as jnp
        return jnp.full((thetas.shape[0], 16), -30.0, dtype=jnp.float32)

    monkeypatch.setattr(offline_writer, "simulate_batch_jax", _fake_sim)

    thetas = np.zeros((96, 5), dtype=np.float32)
    pacer = Pacer(total=96, tag="bootstrap", every_seconds=0.0)
    out = offline_writer._simulate_chunked(
        thetas, ctx=None, key_base=jax.random.PRNGKey(0), sim_chunk_size=32,
        opts=offline_writer.SimRunOptions(),
        pacer=pacer, sim_t0=pacer.t0, jit_state={"announced": False},
    )
    assert out.shape == (96, 16)
    captured = capsys.readouterr().out
    assert "[bootstrap" in captured            # pacer fired
    assert "[sim" in captured                  # JIT-time banner fired
    assert "jit-compiling simulate_batch_jax" in captured


def test_nan_guard_in_simulate_chunked(monkeypatch):
    """A non-finite chunk output makes _simulate_chunked raise loudly."""
    import jax

    from simreturn.simulator import offline_writer

    def _fake_sim_with_nan(key, thetas, ctx):
        import jax.numpy as jnp
        out = jnp.full((thetas.shape[0], 8), -30.0, dtype=jnp.float32)
        return out.at[1].set(jnp.nan)

    monkeypatch.setattr(offline_writer, "simulate_batch_jax", _fake_sim_with_nan)

    thetas = np.zeros((4, 5), dtype=np.float32)
    with pytest.raises(RuntimeError, match="non-finite values in chunk"):
        offline_writer._simulate_chunked(
            thetas, ctx=None, key_base=jax.random.PRNGKey(0), sim_chunk_size=4,
            opts=offline_writer.SimRunOptions(),
            pacer=None, sim_t0=0.0, jit_state={"announced": True},
        )
