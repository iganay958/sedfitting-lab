import subprocess
import sys

import numpy as np
import pytest

import mwrl
from conftest import make_config
from mwrl.experiments.survey import apply_parameter, main


def small_base(**kw):
    inf = mwrl.InferenceConfig(mwrl.GridAxis(-3.0, 1.5, 46), mwrl.GridAxis(-2.0, 1.5, 36), mwrl.GridAxis(5.0, 80.0, 31))
    return make_config(cal=0.05, inference=inf, **kw)


def test_profile_simulator_matches_2d(benchmark_sim):
    fast = mwrl.simulate_profiles(benchmark_sim.config)
    peak = benchmark_sim.noisefree_profile.max(axis=1, keepdims=True)
    assert np.abs(fast.noisefree_profile - benchmark_sim.noisefree_profile).max() < 1e-3 * peak.min()
    for a, b in zip(fast.thermal_covariance, benchmark_sim.thermal_covariance):
        assert np.allclose(a, b)
    assert np.allclose(fast.peak_optical_depth, benchmark_sim.peak_optical_depth)
    # the two data sets give the same posterior
    pa, pb = mwrl.fit_grid(fast), mwrl.fit_grid(benchmark_sim)
    assert pa.map_index == pb.map_index


def test_profile_noise_has_the_predicted_covariance():
    cfg = make_config(inject_noise=True, npix=256, pix=0.004, beam=0.05)
    clean = mwrl.simulate_profiles(make_config(npix=256, pix=0.004, beam=0.05))
    rng = np.random.default_rng(3)
    draws = np.array([mwrl.simulate_profiles(cfg, rng=rng).observed_profile[1] for _ in range(4000)])
    emp = np.cov((draws - clean.noisefree_profile[1]).T)
    assert np.abs(emp - clean.thermal_covariance[1]).max() < 0.1 * clean.thermal_covariance[1].max()


def test_apply_parameter():
    cfg = small_base()
    assert apply_parameter(cfg, "amax_mm", 3.0).source.amax_mm == 3.0
    assert all(b.beam_fwhm_arcsec == 0.02 for b in apply_parameter(cfg, "beam_fwhm_arcsec", 0.02).bands)
    assert apply_parameter(cfg, "rms_scale", 2.0).bands[0].rms_mJy_per_beam == pytest.approx(0.04)
    with pytest.raises(ValueError):
        mwrl.SurveyAxis("nonsense", (1.0,))
    with pytest.raises(ValueError):
        mwrl.SurveyConfig(mwrl.SurveyAxis("amax_mm", (1.0,)), mwrl.SurveyAxis("amax_mm", (2.0,)))


def test_noise_free_survey_metrics():
    sv = mwrl.SurveyConfig(mwrl.SurveyAxis.log("amax_mm", 0.1, 1.0, 2), mwrl.SurveyAxis.log("sigma0_g_cm2", 0.1, 1.0, 3),
                           n_realizations=50)
    res = mwrl.run_survey(small_base(), sv)
    assert sv.realizations == 1 and res.data.sizes["realization"] == 1
    assert res.data["bias"].shape == (2, 3, 3, 2)
    assert not res.errors
    truth = res.data["truth"].sel(fit="beam_aware", parameter="log10_sigma0").values
    assert np.allclose(truth, np.log10([[0.1, 0.1], [10**-0.5, 10**-0.5], [1.0, 1.0]]))
    for name in ("coverage68", "multimodal_fraction", "failure_rate", "prob_near_truth", "edge_fraction"):
        v = res.data[name].values
        assert np.all((v >= 0) & (v <= 1))
    # the misspecified model fits worse everywhere it matters
    assert res.data["reduced_chi2"].sel(fit="beam_ignored").mean() > res.data["reduced_chi2"].sel(fit="beam_aware").mean()


def test_noisy_survey_is_reproducible_and_calibrated():
    sv = mwrl.SurveyConfig(mwrl.SurveyAxis("amax_mm", (0.1,)), mwrl.SurveyAxis("sigma0_g_cm2", (0.5,)),
                           n_realizations=60, inject_noise=True, inject_calibration_error=True, fits=("beam_aware",))
    a = mwrl.run_survey(small_base(), sv)
    b = mwrl.run_survey(small_base(), sv)
    assert np.array_equal(a.data["median"].values, b.data["median"].values)
    assert a.data["median"].sel(parameter="temperature_K").values.std() > 0
    # matched model at one fixed truth on a coarse grid: intervals mostly contain the truth
    # (exact nominal coverage is checked with prior-drawn truths in scripts/check_calibration.py)
    assert np.all(a.data["coverage95"].values > 0.6)


def test_invalid_cells_are_reported_not_fatal():
    sv = mwrl.SurveyConfig(mwrl.SurveyAxis("beam_fwhm_arcsec", (0.002, 0.04)), mwrl.SurveyAxis("amax_mm", (0.1,)))
    res = mwrl.run_survey(small_base(), sv)
    assert np.isnan(res.metric("bias", "beam_aware", "log10_sigma0")[0, 0])
    assert np.isfinite(res.metric("bias", "beam_aware", "log10_sigma0")[0, 1])
    assert len(res.errors) == 1 and "pixels" in res.errors[0]


def test_survey_cli_save_and_maps(tmp_path):
    from pathlib import Path

    import yaml

    d = yaml.safe_load((Path(__file__).parents[1] / "configs" / "survey_sigma_amax.yaml").read_text())
    d["survey"].update(n_realizations=2)
    d["survey"]["x"]["n"], d["survey"]["y"]["n"] = 2, 2
    for p in d["inference"]["parameters"].values():
        p["n"] = 31
    cfg = tmp_path / "s.yaml"
    cfg.write_text(yaml.safe_dump(d))
    assert main([str(cfg), "-o", str(tmp_path / "out")]) == 0
    for f in ("survey.yaml", "survey.nc", "survey_metrics.csv", "map_bias.html", "map_coverage68.html"):
        assert (tmp_path / "out" / f).exists()
    base, sv = mwrl.load_survey_config(tmp_path / "out" / "survey.yaml")
    assert sv.n_realizations == 2 and base.name == "sigma_amax_B367"


def test_import_does_not_load_export_packages():
    """The browser version starts without astropy and xarray (see interface/app.py)."""
    code = "import sys, mwrl; print([m for m in ('astropy', 'xarray') if m in sys.modules])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
