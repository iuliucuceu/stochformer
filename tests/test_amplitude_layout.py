"""The amplitude layout: `asinh` channels, the float16 budget, and the contract.

CPU-fast and numpy-only. Covers gates G11 (amplitude round-trip) and the
storage half of G10/G16, plus the `DatasetShard` contract for both segmented
layouts. The parts that need live `backgrounds` draws (G10's bit-identity of the
pooled block across layouts, G16's reconstruction of `S_bar` from the stored
amplitudes) live in `test_amplitude_layout_build.py`.

The G11 budget is the interesting one: the float16 relative
precision of `asinh` is **not flat**. `dz/z = a coth(a) . eps_f16` with
`a = asinh(|z|)`, so it degrades linearly in `a` and reaches 4.1e-3 at the
prior's `a_max = 8.35`. A test written to a flat 2e-3 budget passes or fails
depending on where the drawn values land between float16 grid points, which is a
flaky test rather than a gate, so these assert the ANALYTIC bound, and separately
assert the error is small against the intrinsic complex-Gaussian scatter, which is
the thing that actually matters.
"""

from __future__ import annotations

import numpy as np
import pytest

from simreturn.core.contracts import (
    N_AMPLITUDE_CHANNELS_SEG,
    N_POOLED_CHANNELS_SEG,
    SEGMENTED_LAYOUTS,
    DatasetShard,
)
from simreturn.data.amplitude_channels import (
    FLOAT16_EPS,
    FLOAT16_MAX,
    MEASURED_ASINH_MAX,
    N_AMPLITUDE_CHANNELS,
    amplitude_channel_labels,
    amplitude_roundtrip_budget,
    from_amplitude6,
    store_amplitude6,
    to_amplitude6,
)
from simreturn.data.whitening import SEGMENTED_DIAG_FLOOR, MatrixWhitening


N_FINE = 64


def _z(rng, n=N_FINE, scale=None, leading=()):
    shape = leading + (n, 3)
    z = (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2.0)
    if scale is not None:
        z = z * np.sqrt(np.asarray(scale))[..., :, None]
    return z


# ---------------------------------------------------------------------------


class TestAsinhChannels:
    def test_shape_and_channel_order(self):
        rng = np.random.default_rng(0)
        z = _z(rng)
        u = to_amplitude6(z)
        assert u.shape == (N_AMPLITUDE_CHANNELS, N_FINE) == (6, N_FINE)
        # component-major, Re before Im
        for i in range(3):
            assert np.allclose(u[2 * i], np.arcsinh(np.real(z[:, i])))
            assert np.allclose(u[2 * i + 1], np.arcsinh(np.imag(z[:, i])))
        assert amplitude_channel_labels()[0] == "asinh(Re z~_0)"
        assert amplitude_channel_labels()[-1] == "asinh(Im z~_2)"

    def test_exactly_invertible_in_float64(self):
        rng = np.random.default_rng(1)
        z = _z(rng)
        back = from_amplitude6(to_amplitude6(z))
        assert np.abs(back - z).max() / np.abs(z).max() < 1e-14

    def test_batched(self):
        rng = np.random.default_rng(2)
        z = _z(rng, leading=(4, 7))
        u = to_amplitude6(z)
        assert u.shape == (4, 7, 6, N_FINE)
        assert np.abs(from_amplitude6(u) - z).max() / np.abs(z).max() < 1e-14

    def test_odd_and_monotone(self):
        """`asinh` is odd and monotone, so sign and ordering survive."""
        rng = np.random.default_rng(3)
        z = _z(rng)
        assert np.allclose(to_amplitude6(-z), -to_amplitude6(z))
        x = np.sort(np.real(z[:, 0]))
        assert np.all(np.diff(np.arcsinh(x)) >= 0)

    def test_no_floor_is_needed_at_zero(self):
        """The reason `asinh` was chosen over `log10`: it is finite at 0."""
        z = np.zeros((N_FINE, 3), dtype=np.complex128)
        u = to_amplitude6(z)
        assert np.isfinite(u).all()
        assert np.all(u == 0.0)
        assert np.abs(from_amplitude6(u)).max() == 0.0

    def test_range_survives_the_measured_M_kk_envelope(self):
        """`M_kk` spans 8.3 decades but an AMPLITUDE carries `M^{1/2}`, so half.

        Driven to the worst case over the prior: `M_kk = 3.2e5` gives `|z~| ~ 2e3` and
        `asinh` ~ 8.4, against a float16 max of 65504.
        """
        rng = np.random.default_rng(4)
        z = _z(rng, scale=np.full(N_FINE, 3.2e5))
        u = to_amplitude6(z)
        assert np.abs(u).max() < 12.0
        assert np.abs(u).max() < FLOAT16_MAX / 8.0

        # And the mechanism, as a contrast: forming the OUTER PRODUCT is what
        # creates the overflow problem. The amplitude carries `M^{1/2}` and is
        # then compressed logarithmically, so it stays O(10); `tr ~ M` reaches
        # the full `M` linearly, and `I2 ~ M^2`, `det ~ M^3` go further still.
        S = np.einsum("ni,nj->nij", z, np.conjugate(z))
        tr = np.real(np.einsum("nii->n", S))
        assert tr.max() > 1e5, "fixture is not at the top of the M_kk envelope"
        assert np.abs(u).max() < 20.0
        # a full-rank sample at the same scale shows the inherited dex directly
        rng2 = np.random.default_rng(41)
        w = _z(rng2, scale=np.full(N_FINE, 3.2e5))
        S_full = sum(
            np.einsum("ni,nj->nij", v, np.conjugate(v))
            for v in (z, w, _z(rng2, scale=np.full(N_FINE, 3.2e5)))
        )
        tr_f = np.real(np.einsum("nii->n", S_full))
        det_f = np.real(np.linalg.det(S_full))
        assert np.log10(det_f.max()) > 2.0 * np.log10(tr_f.max())


class TestFloat16Budget:
    def test_roundtrip_respects_the_analytic_bound(self):
        """G11, corrected: the budget is `|x| a coth(a) eps_f16`, not a flat 2e-3."""
        rng = np.random.default_rng(5)
        # cover the whole measured range, including the a_max end
        scale = np.logspace(-6, np.log10(3.2e5), N_FINE)
        z = _z(rng, scale=scale)
        u = to_amplitude6(z)
        u16 = u.astype(np.float16).astype(np.float64)
        back = from_amplitude6(u16)
        err_re = np.abs(np.real(back) - np.real(z))
        err_im = np.abs(np.imag(back) - np.imag(z))
        bud_re = amplitude_roundtrip_budget(np.real(z))
        bud_im = amplitude_roundtrip_budget(np.imag(z))
        # a small absolute slack for the components that are near zero, where the
        # bound is proportional to |x| and float16's own subnormal grid dominates
        assert np.all(err_re <= bud_re + 1e-7)
        assert np.all(err_im <= bud_im + 1e-7)

    def test_a_flat_budget_would_be_exceeded_at_large_amplitude(self):
        """Pins WHY a flat budget is wrong, so it cannot come back."""
        x = np.array([1e-3, 1.0, 30.0, 2.1e3])
        rel = amplitude_roundtrip_budget(x) / x
        assert rel[0] == pytest.approx(FLOAT16_EPS, rel=1e-3)      # a -> 0 limit
        assert rel[-1] > 2e-3                                       # flat 2e-3 fails
        assert rel[-1] == pytest.approx(MEASURED_ASINH_MAX * FLOAT16_EPS, rel=0.02)
        assert np.all(np.diff(rel) > 0), "the budget must grow with |z|"

    def test_error_is_negligible_against_the_intrinsic_scatter(self):
        """The thing that actually matters: 0.4% of a quantity whose sd is 100%."""
        rng = np.random.default_rng(6)
        z = _z(rng, scale=np.full(N_FINE, 3.2e5))
        back = from_amplitude6(to_amplitude6(z).astype(np.float16).astype(np.float64))
        rel = np.abs(back - z) / np.abs(z)
        assert rel.max() < 1e-2
        assert np.median(rel) < 1e-3

    def test_no_saturation_and_no_nonfinite(self):
        rng = np.random.default_rng(7)
        z = _z(rng, scale=np.logspace(-8, np.log10(3.2e5), N_FINE))
        u16 = store_amplitude6(z)
        assert u16.dtype == np.float16
        assert np.isfinite(u16.astype(np.float64)).all()
        assert np.abs(u16.astype(np.float64)).max() < FLOAT16_MAX

    def test_float16_saturation_is_unreachable_for_any_finite_double(self):
        """Stronger than "trivially safe".

        `asinh` grows logarithmically, so `asinh(1.8e308) = 710`: float16 can
        represent the `asinh` of ANY finite float64. The saturation branch in
        `store_amplitude6` is therefore defensive only (it would matter for a
        narrower storage dtype), and the guard that can actually fire is the
        non-finite one.
        """
        assert np.arcsinh(np.finfo(np.float64).max) < 720.0
        assert np.arcsinh(np.finfo(np.float64).max) < FLOAT16_MAX
        huge = np.full((4, 3), 1e300 + 1e300j)
        u16 = store_amplitude6(huge)
        assert np.isfinite(u16.astype(np.float64)).all()
        assert np.abs(u16.astype(np.float64)).max() < 720.0

    def test_nonfinite_input_raises(self):
        """The guard that CAN fire: an inf/nan upstream must not reach the shard."""
        rng = np.random.default_rng(20)
        z = _z(rng)
        z[3, 1] = np.inf
        with pytest.raises(FloatingPointError, match="non-finite"):
            store_amplitude6(z)
        z[3, 1] = np.nan
        with pytest.raises(FloatingPointError, match="non-finite"):
            store_amplitude6(z)

    def test_subnormals_are_representable_and_harmless(self):
        """The worst case is the SMALLEST M_kk, not the largest.

        There `asinh(x) = x` to machine precision, so a subnormal-magnitude
        amplitude is stored as itself. Its RELATIVE error is poor (float16 has
        ~2 mantissa bits at 1e-7), but the honest statement is about the ABSOLUTE
        error against the typical amplitude scale of O(1): a near-zero amplitude
        carries essentially no information because the Gaussian score is flat
        there. So this asserts representability and a tiny absolute error, not a
        small relative one.
        """
        x = np.array([1e-5, 1e-6, 1e-7])
        assert np.allclose(np.arcsinh(x), x, rtol=1e-12)
        stored = x.astype(np.float16).astype(np.float64)
        assert np.all(stored > 0), "underflowed to zero"
        assert np.abs(stored - x).max() < 1e-7        # against a typical |z~| ~ 1
        # ... and the relative error really is poor down there, which is fine.
        assert (np.abs(stored - x) / x).max() > 0.05


class TestWhitenAmplitude:
    @pytest.fixture
    def whitener(self):
        rng = np.random.default_rng(8)
        A = rng.normal(size=(N_FINE, 3, 3)) + 1j * rng.normal(size=(N_FINE, 3, 3))
        C = np.einsum("nij,nkj->nik", A, np.conjugate(A)) + 3.0 * np.eye(3)
        return MatrixWhitening.from_C_noise_ref(
            C, np.geomspace(7e-5, 2.9e-2, N_FINE), np.zeros(12),
            diag_floor=SEGMENTED_DIAG_FLOOR,
        ), C

    def test_roundtrip(self, whitener):
        w, _ = whitener
        rng = np.random.default_rng(9)
        z = _z(rng)
        assert np.abs(w.unwhiten_amplitude(w.whiten_amplitude(z)) - z).max() < 1e-10

    def test_whitens_to_unit_covariance(self, whitener):
        """`z ~ CN(0, C_ref)` -> `z~ ~ CN(0, I)`, which is what makes `asinh` safe."""
        w, C = whitener
        rng = np.random.default_rng(10)
        L = np.linalg.cholesky(C)
        n_draw = 20000
        eps = (rng.normal(size=(n_draw, N_FINE, 3))
               + 1j * rng.normal(size=(n_draw, N_FINE, 3))) / np.sqrt(2.0)
        z = np.einsum("nij,mnj->mni", L, eps)
        zt = w.whiten_amplitude(z)
        cov = np.einsum("mni,mnj->nij", zt, np.conjugate(zt)) / n_draw
        d = np.real(np.einsum("nii->ni", cov))
        assert np.abs(d - 1.0).max() < 0.1
        off = np.abs(cov - np.eye(3)[None] * cov).max()
        assert off < 0.1

    def test_consistent_with_the_matrix_whitening_of_the_outer_product(self, whitener):
        """`whiten(z z^H) == (L^-1 z)(L^-1 z)^H`, i.e. the two paths agree per bin.

        This is the per-bin version of G16: the amplitude and pooled blocks must
        describe the same data. It holds exactly BEFORE pooling; after pooling the
        order matters, which is what the whitening order fixes.
        """
        w, _ = whitener
        rng = np.random.default_rng(11)
        z = _z(rng)
        S = np.einsum("ni,nj->nij", z, np.conjugate(z))
        via_matrix = w.whiten(S)
        zt = w.whiten_amplitude(z)
        via_amp = np.einsum("ni,nj->nij", zt, np.conjugate(zt))
        scale = np.maximum(np.abs(via_matrix), 1e-300)
        assert (np.abs(via_matrix - via_amp) / scale).max() < 1e-9

    def test_wrong_grid_is_refused(self, whitener):
        w, _ = whitener
        rng = np.random.default_rng(12)
        with pytest.raises(ValueError, match="do not hand it the coarse whitener"):
            w.whiten_amplitude(_z(rng, n=N_FINE // 2))


class TestSegmentedShardContract:
    N, N_SEG, N_CG, NF = 3, 7, 12, 20

    def _meta(self):
        from simreturn.core.metadata import (
            FreqGrid,
            SegmentConfig,
            SimulationMetadata,
        )
        from simreturn.core.parameters import default_schema

        # A tiny grid whose chunk Fourier count is exactly self.NF.
        t_chunk = 1000.0
        freq = FreqGrid(
            f_min=2.0 / t_chunk, f_max=(self.NF + 1) / t_chunk,
            t_obs_seconds=t_chunk, n_fine=None, n_cg=self.N_CG,
            cg_scheme="hybrid_fourier",
        )
        return SimulationMetadata(
            schema=default_schema(), freq=freq, channels="XYZ",
            segments=SegmentConfig(n_seg=self.N_SEG, n_block=self.N_SEG),
        )

    def _shard(self, layout, **kw):
        n, s, c, f = self.N, self.N_SEG, self.N_CG, self.NF
        base = dict(
            theta=np.zeros((n, 13), np.float32),
            x=np.zeros((n, s, N_POOLED_CHANNELS_SEG, c), np.float32),
            seed=0, channel="XYZ", p_glitch_applied=0.0,
            data_layout=layout,
            presence=np.ones((n, s), bool),
        )
        if layout == "amplitude6_xyz_seg":
            base["z_amp"] = np.zeros((n, s, N_AMPLITUDE_CHANNELS_SEG, f), np.float16)
        base.update(kw)
        return DatasetShard(**base)

    def test_metadata_grid_matches_the_fixture(self):
        m = self._meta()
        assert m.freq.effective_n_fine() == self.NF

    @pytest.mark.parametrize("layout", SEGMENTED_LAYOUTS)
    def test_valid_shard_validates(self, layout):
        self._shard(layout).validate(self._meta())

    def test_amplitude_layout_is_the_pooled_layout_plus_one_array(self):
        """The structural claim, as a test: `x` keeps its meaning."""
        m = self._meta()
        a = self._shard("amplitude6_xyz_seg")
        b = self._shard("matrix9_xyz_seg")
        a.validate(m)
        b.validate(m)
        assert a.x.shape == b.x.shape
        assert b.z_amp is None and a.z_amp is not None

    def test_missing_presence_is_refused(self):
        s = self._shard("matrix9_xyz_seg", presence=None)
        with pytest.raises(ValueError, match="must carry `presence`"):
            s.validate(self._meta())

    def test_missing_z_amp_is_refused_on_the_amplitude_layout(self):
        s = self._shard("amplitude6_xyz_seg")
        s.z_amp = None
        with pytest.raises(ValueError, match="must carry `z_amp`"):
            s.validate(self._meta())

    def test_stray_z_amp_on_the_pooled_layout_is_refused(self):
        s = self._shard("matrix9_xyz_seg")
        s.z_amp = np.zeros((self.N, self.N_SEG, 6, self.NF), np.float16)
        with pytest.raises(ValueError, match="silently ignored amplitude block"):
            s.validate(self._meta())

    def test_wrong_channel_count_is_refused(self):
        s = self._shard("matrix9_xyz_seg")
        s.x = np.zeros((self.N, self.N_SEG, 9, self.N_CG), np.float32)
        with pytest.raises(ValueError, match=r"\(n, n_seg, 22, n_cg\)"):
            s.validate(self._meta())

    def test_missing_segment_axis_is_refused(self):
        s = self._shard("matrix9_xyz_seg")
        s.x = np.zeros((self.N, N_POOLED_CHANNELS_SEG, self.N_CG), np.float32)
        with pytest.raises(ValueError, match=r"\(n, n_seg, 22, n_cg\)"):
            s.validate(self._meta())

    def test_glitch_arrays_need_the_segment_axis(self):
        s = self._shard("matrix9_xyz_seg")
        s.glitch_mask = np.zeros((self.N, 4), bool)          # segment axis missing
        with pytest.raises(ValueError, match="glitch_mask on a segmented shard"):
            s.validate(self._meta())

    @pytest.mark.parametrize("layout", SEGMENTED_LAYOUTS)
    def test_npz_roundtrip(self, layout, tmp_path):
        rng = np.random.default_rng(13)
        s = self._shard(layout)
        s.x = rng.normal(size=s.x.shape).astype(np.float32)
        s.presence = rng.random((self.N, self.N_SEG)) > 0.1
        s.glitch_mask = rng.random((self.N, self.N_SEG, 4)) > 0.5
        s.glitch_params = rng.normal(size=(self.N, self.N_SEG, 4, 4)).astype(np.float32)
        if s.z_amp is not None:
            s.z_amp = rng.normal(size=s.z_amp.shape).astype(np.float16)
        p = tmp_path / "s.npz"
        s.save(p)
        rt = DatasetShard.load(p)
        rt.validate(self._meta())
        assert rt.data_layout == layout
        assert np.array_equal(rt.x, s.x)
        assert np.array_equal(rt.presence, s.presence)
        assert np.array_equal(rt.glitch_mask, s.glitch_mask)
        if layout == "amplitude6_xyz_seg":
            assert rt.z_amp.dtype == np.float16
            assert np.array_equal(rt.z_amp, s.z_amp)
        else:
            assert rt.z_amp is None

    def test_legacy_layouts_are_untouched(self):
        """Every non-segmented shard must validate exactly as before."""
        from simreturn.core.metadata import FreqGrid, SimulationMetadata
        from simreturn.core.parameters import default_schema

        m = SimulationMetadata(
            schema=default_schema(),
            freq=FreqGrid(f_min=3e-5, f_max=2.9e-2, t_obs_seconds=1e6, n_cg=40),
            channels="XYZ",
        )
        DatasetShard(
            theta=np.zeros((2, 13), np.float32), x=np.zeros((2, 9, 40), np.float32),
            seed=0, channel="XYZ", p_glitch_applied=0.0, data_layout="matrix9_xyz",
        ).validate(m)
        DatasetShard(
            theta=np.zeros((2, 13), np.float32), x=np.zeros((2, 40), np.float32),
            seed=0, channel="X", p_glitch_applied=0.0, data_layout="periodogram_1ch",
        ).validate(m)

    def test_byte_budget_matches_the_plan(self):
        """The byte budget, recomputed at the LOCKED n_cg = 162 (394 kB is the
        n_cg = 128 figure)."""
        pooled = 35 * 22 * 162 * 4
        amp = 35 * 6 * 834 * 2
        assert pooled == pytest.approx(499e3, rel=0.01)
        assert amp == pytest.approx(350e3, rel=0.01)
        assert amp < pooled, "the amplitude block should be SMALLER than the pooled one"
        assert pooled + amp == pytest.approx(849e3, rel=0.01)
