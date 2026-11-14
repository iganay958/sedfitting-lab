import numpy as np
import pytest

import mwrl
from conftest import make_config
from mwrl.inference import posterior as post


def test_posterior_normalized_and_marginals_consistent(benchmark_sim):
    res = mwrl.fit_grid(benchmark_sim)
    assert res.posterior.sum() == pytest.approx(1.0, abs=1e-10)
    for p in post.PARAMS:
        assert res.marginal(p).sum() == pytest.approx(1.0, abs=1e-10)
    m2 = res.marginal2d("log10_amax_mm", "log10_sigma0")
    assert m2.shape == (res.axes["log10_sigma0"].size, res.axes["log10_amax_mm"].size)
    assert np.allclose(m2.sum(axis=1), res.marginal("log10_sigma0"))


def test_truth_recovery_noise_free():
    """Identifiable case, truth on a grid node: the MAP must be the injected model."""
    inf = mwrl.InferenceConfig(mwrl.GridAxis(-2.0, 1.0, 31), mwrl.GridAxis(-2.0, 1.0, 31),
                               mwrl.GridAxis(10.0, 40.0, 31))
    cfg = make_config(sigma0=1.0, amax=0.1, temp=20.0, inference=inf)
    res = mwrl.fit_grid(mwrl.simulate(cfg))
    est = res.map_estimate
    assert est["log10_sigma0"] == pytest.approx(0.0, abs=1e-9)
    assert est["log10_amax_mm"] == pytest.approx(-1.0, abs=1e-9)
    assert est["temperature_K"] == pytest.approx(20.0, abs=1e-9)
    assert res.chi2_best < 0.05  # forward-model mismatch between 2D and radial paths is negligible


def test_likelihood_matches_brute_force(benchmark_sim):
    """The analytic (d.d, d.s, s.s) shortcut equals an explicit chi^2 with the full covariance."""
    sim = benchmark_sim
    res = mwrl.fit_grid(sim)
    i = (25, 20, 12)
    model = np.array([
        mwrl.physics.planck.planck_jy_sr(b.frequency_GHz, res.axes["temperature_K"][i[2]]) for b in sim.config.bands
    ])
    # rebuild the model profile at node i from the MAP profile machinery: refit on a 2-node grid around it
    S, a, T = (res.axes[p][k] for p, k in zip(post.PARAMS, i))
    tiny = mwrl.InferenceConfig(mwrl.GridAxis(S, S + 0.1, 2), mwrl.GridAxis(a, a + 0.1, 2), mwrl.GridAxis(T, T + 1, 2))
    r2 = mwrl.fit_grid(sim, sim.config.with_inference(
        log10_sigma0=tiny.log10_sigma0, log10_amax_mm=tiny.log10_amax_mm, temperature_K=tiny.temperature_K))
    # choose whichever node is the MAP there and compare its explicit chi^2
    prof = r2.best_fit_profile
    chi2 = sum(
        (sim.observed_profile[b] - prof[b]) @ np.linalg.solve(sim.thermal_covariance[b], sim.observed_profile[b] - prof[b])
        for b in range(3)
    )
    assert -2 * r2.log_likelihood[r2.map_index] == pytest.approx(chi2, rel=1e-6)
    assert model.shape == (3,)


def test_beam_ignored_is_biased_and_fits_worse(benchmark_sim):
    aware = mwrl.fit_grid(benchmark_sim, beam_aware=True)
    ignored = mwrl.fit_grid(benchmark_sim, beam_aware=False)
    assert aware.beam_aware and not ignored.beam_aware
    assert ignored.chi2_best > 50 * max(aware.chi2_best, 1.0)
    assert aware.summary()["parameters"]["temperature_K"]["truth_in_68"]
    # the misspecified model is confidently wrong about the grain size
    q = ignored.summary()["parameters"]["log10_amax_mm"]["truth_quantile"]
    assert q < 0.025 or q > 0.975


def test_beam_irrelevant_when_well_resolved():
    cfg = make_config(sigma0=0.3, beam=0.012, width=6.0, pix=0.002)
    sim = mwrl.simulate(cfg)
    a, b = mwrl.fit_grid(sim, beam_aware=True), mwrl.fit_grid(sim, beam_aware=False)
    for p in post.PARAMS:
        assert a.interval(p)[1] == pytest.approx(b.interval(p)[1], abs=2 * (a.axes[p][1] - a.axes[p][0]))


def test_optically_thick_does_not_invent_constraints():
    """Slab limit: only the ring centre is used and tau >> 1 in every band, so the data
    measure T but give no more than a lower limit on Sigma0."""
    inf = mwrl.InferenceConfig(mwrl.GridAxis(-3.0, 2.0, 51), mwrl.GridAxis(-2.0, 1.0, 46), mwrl.GridAxis(5.0, 80.0, 76))
    cfg = make_config(sigma0=60.0, amax=1.0, cal=0.05, beam=0.012, inference=inf,
                      extraction=mwrl.Extraction(0.276, 0.296, 0.02))
    sim = mwrl.simulate(cfg)
    assert sim.peak_optical_depth.min() > 10
    res = mwrl.fit_grid(sim)
    lo, _, hi = res.interval("log10_sigma0", 0.95)
    assert hi - lo > 0.5
    assert res.summary()["parameters"]["log10_sigma0"]["at_grid_edge"]
    a_lo, _, a_hi = res.interval("log10_amax_mm", 0.95)
    assert a_hi - a_lo > 1.0
    t_lo, t_med, t_hi = res.interval("temperature_K")
    assert t_lo <= 20.0 <= t_hi and t_hi - t_lo < 6.0


def test_ring_wings_constrain_sigma_even_when_centre_is_thick():
    """With the whole (known-shape) Gaussian ring in the fit, the optically thin wings
    carry the surface-density information: a property of the global ring model."""
    inf = mwrl.InferenceConfig(mwrl.GridAxis(-3.0, 2.0, 51), mwrl.GridAxis(-2.0, 1.0, 46), mwrl.GridAxis(5.0, 80.0, 76))
    res = mwrl.fit_grid(mwrl.simulate(make_config(sigma0=60.0, amax=1.0, cal=0.05, inference=inf)))
    lo, _, hi = res.interval("log10_sigma0", 0.95)
    assert lo < np.log10(60.0) < hi and hi - lo < 0.5


def test_calibration_error_broadens_posterior():
    inf = mwrl.InferenceConfig(mwrl.GridAxis(-1.0, 1.0, 41), mwrl.GridAxis(-2.0, 0.0, 41), mwrl.GridAxis(10.0, 30.0, 161))
    base = mwrl.fit_grid(mwrl.simulate(make_config(inference=inf)))
    cfg = make_config(cal=0.10, inference=inf)
    withcal = mwrl.fit_grid(mwrl.simulate(cfg))
    w0 = np.subtract(*base.interval("temperature_K")[::-2])
    w1 = np.subtract(*withcal.interval("temperature_K")[::-2])
    assert w1 > 1.5 * w0
    off = mwrl.fit_grid(mwrl.simulate(cfg), cfg.with_inference(include_calibration=False))
    assert np.allclose(off.posterior, base.posterior, atol=1e-9)


def test_fixed_temperature():
    cfg = make_config().with_inference(fixed_temperature_K=30.0)
    res = mwrl.fit_grid(mwrl.simulate(cfg))
    assert res.temperature_fixed and res.posterior.shape[2] == 1 and res.n_free == 2
    assert res.posterior.sum() == pytest.approx(1.0)
    assert res.summary()["parameters"]["temperature_K"] == {"fixed": 30.0, "truth": 20.0}


def test_grid_convergence():
    """Marginal medians stabilize when the grid is refined (calibration-limited posterior)."""
    sim = mwrl.simulate(make_config(sigma0=0.3, cal=0.05))
    meds = []
    for n in (41, 81):
        inf = mwrl.InferenceConfig(mwrl.GridAxis(-3.0, 1.0, n), mwrl.GridAxis(-2.0, 1.0, n), mwrl.GridAxis(5.0, 80.0, n))
        r = mwrl.fit_grid(sim, sim.config.with_inference(
            log10_sigma0=inf.log10_sigma0, log10_amax_mm=inf.log10_amax_mm, temperature_K=inf.temperature_K))
        meds.append([r.interval(p)[1] for p in post.PARAMS])
    assert np.allclose(meds[0][:2], meds[1][:2], atol=0.05)
    assert meds[0][2] == pytest.approx(meds[1][2], abs=1.0)


def test_mode_finder_and_quantiles():
    x = np.linspace(-3, 3, 121)
    pdf = 0.7 * np.exp(-0.5 * ((x + 1.5) / 0.2) ** 2) + 0.3 * np.exp(-0.5 * ((x - 1.0) / 0.2) ** 2)
    mass = pdf * post.cell_widths(x)
    modes = post.find_modes(x, mass)
    assert len(modes) == 2
    assert modes[0].peak == pytest.approx(-1.5, abs=0.05) and modes[0].mass == pytest.approx(0.7, abs=0.01)
    assert modes[1].peak == pytest.approx(1.0, abs=0.05) and modes[1].mass == pytest.approx(0.3, abs=0.01)
    single = np.exp(-0.5 * (x / 0.5) ** 2) * post.cell_widths(x)
    assert len(post.find_modes(x, single)) == 1
    lo, med, hi = post.quantiles(x, single, [0.16, 0.5, 0.84])
    assert med == pytest.approx(0.0, abs=1e-6) and hi == pytest.approx(0.5, abs=0.02) and lo == pytest.approx(-0.5, abs=0.02)
    assert post.mass_near(x, single, 0.0, 0.5) == pytest.approx(0.683, abs=0.01)


def test_save_and_load_run(tmp_path, benchmark_sim):
    res = [mwrl.fit_grid(benchmark_sim, beam_aware=True), mwrl.fit_grid(benchmark_sim, beam_aware=False)]
    out = mwrl.save_run(tmp_path / "run", benchmark_sim, res)
    for f in ("config.yaml", "provenance.json", "synthetic_images.fits", "profiles.nc", "posterior_0.nc",
              "posterior_1.nc", "summary.json", "figures/posterior_comparison.html"):
        assert (out / f).exists()
    back = mwrl.load_run(out)
    assert back["config"] == benchmark_sim.config
    assert np.allclose(back["posteriors"][0]["posterior"].values, res[0].posterior)
    assert np.allclose(back["profiles"]["observed_profile"].values, benchmark_sim.observed_profile)
    assert back["provenance"]["opacity_table_sha256"]


def test_app_runs_headless():
    pytest.importorskip("streamlit")
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    app = Path(mwrl.__file__).parent / "interface" / "app.py"
    at = AppTest.from_file(str(app), default_timeout=120).run()
    assert not at.exception and not at.error
    assert at.metric[0].value == "B3 + B6 + B7"
