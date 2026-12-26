"""Scattering, the selectable dust models, and fits that assume the wrong dust."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad

import mwrl
from conftest import make_config
from mwrl.physics.gaussian_ring import slab_intensity
from mwrl.physics.planck import planck_jy_sr
from mwrl.physics.slab import slab_factor


def with_dust(cfg, **kw):
    return replace(cfg, opacity=mwrl.OpacityConfig(**kw))


# ---- scattering -------------------------------------------------------
@pytest.mark.parametrize("mu", [1.0, 0.5])
@pytest.mark.parametrize("w", [0.1, 0.5, 2 / 3, 0.9, 0.99])
@pytest.mark.parametrize("t", [0.01, 1.0, 20.0])
def test_slab_integrates_the_miyake_nakagawa_source_function(t, w, mu):
    e = np.sqrt(1 - w)
    b = np.sqrt(3) * e

    def source(x):  # S / B = w J / B + 1 - w, Miyake & Nakagawa (1993)
        j = 1 - (np.exp(-b * x) + np.exp(-b * (t - x))) / (np.exp(-b * t) * (1 - e) + 1 + e)
        return w * j + 1 - w

    expected = quad(lambda x: source(x) * np.exp(-x / mu) / mu, 0, t, epsabs=1e-13, epsrel=1e-11, limit=200)[0]
    assert slab_factor(t * (1 - w), w, mu) == pytest.approx(expected, rel=1e-8)


def test_slab_limits():
    tau = np.geomspace(1e-9, 1e3, 40)
    assert np.array_equal(slab_factor(tau), -np.expm1(-tau))  # no scattering
    assert np.allclose(slab_factor(tau, 1e-9), -np.expm1(-tau), rtol=1e-7)
    for w in (0.3, 0.66, 0.95):
        assert slab_factor(1e-9, w) == pytest.approx(1e-9, rel=1e-6)  # optically thin: the albedo drops out
        e = np.sqrt(1 - w)
        thick = 1 - w / ((e + 1) * (np.sqrt(3) * e + 1))
        assert slab_factor(1e4, w) == pytest.approx(thick, rel=1e-10)
    for d in (1e-7, 1e-5, 1e-3):  # smooth across the removable singularity at w = 2/3
        below, at, above = slab_factor(1.0, 2 / 3 + np.array([-d, 0.0, d]))
        assert at == pytest.approx((below + above) / 2, rel=max(1e-9, 2 * d**2))
    with pytest.raises(ValueError):
        slab_factor(1.0, 1.0)


def test_scattering_dims_optically_thick_emission(opacity):
    nu, T, amax = 230.0, 20.0, 1.0
    assert opacity.albedo_at(nu, amax) == pytest.approx(0.86, abs=0.01)
    B = planck_jy_sr(nu, T)
    thick = [slab_intensity(nu, T, 1e4, amax, opacity, scattering=s) for s in (False, True)]
    assert thick[0] == pytest.approx(B, rel=1e-10)
    assert thick[1] == pytest.approx(0.62 * B, rel=0.01)
    thin = [slab_intensity(nu, T, 1e-6, amax, opacity, scattering=s) for s in (False, True)]
    assert thin[1] == pytest.approx(thin[0], rel=1e-4)


# ---- dust models ------------------------------------------------------
# kappa_abs [cm^2/g] at 230 GHz for amax = 1 mm: the published DSHARP table, and an independent Mie code for the others
REFERENCE = {"dsharp": 1.8788, "dsharp-zubko": 11.734, "ricci": 13.574, "dsharp-p90": 0.4199, "dsharp-zubko-p90": 2.6414}


@pytest.mark.parametrize("name", mwrl.DUST_MODELS)
def test_every_dust_model_is_usable(name):
    table = mwrl.OpacityTable.load(model=name)
    assert mwrl.OpacityTable.load(model=mwrl.DUST_MODELS[name].id) is table
    nu, am = np.array([20.0, 100.0, 230.0, 1000.0]), np.geomspace(1e-3, 100.0, 50)  # the range the app offers
    k, w = table.kappa_grid(nu, am), table.albedo_grid(nu, am)
    assert np.all(k > 0) and np.all((w > 0) & (w < 1))
    assert table.metadata["q"] == 3.5
    porosity = float(table.metadata.get("porosity", 0.0))
    assert porosity == mwrl.DUST_MODELS[name].porosity


def test_dust_model_reference_values():
    kappa = {n: mwrl.OpacityTable.load(model=n).kappa_abs_at(230.0, 1.0) for n in mwrl.DUST_MODELS}
    for name, value in REFERENCE.items():
        assert kappa[name] == pytest.approx(value, rel=2e-3), name
    # amorphous carbon absorbs far more than refractory organics
    assert kappa["dsharp-zubko"] > 4 * kappa["dsharp"] and kappa["ricci"] > 4 * kappa["dsharp"]


@pytest.mark.parametrize("name", ["dsharp", "dsharp-zubko"])
def test_porosity_removes_the_absorption_peak(name):
    solid, porous = (mwrl.OpacityTable.load(model=m) for m in (name, name + "-p90"))
    # small grains: only the mass matters
    assert porous.kappa_abs_at(230.0, 0.1) == pytest.approx(solid.kappa_abs_at(230.0, 0.01), rel=0.02)
    # the peak near amax = lambda / 2 pi is strong for compact grains and nearly gone for porous ones
    # (Kataoka et al. 2014; compare at the same amax x filling factor)
    assert solid.kappa_abs_at(230.0, 0.3) > 2 * solid.kappa_abs_at(230.0, 0.01)
    assert porous.kappa_abs_at(230.0, 3.0) < 1.25 * porous.kappa_abs_at(230.0, 0.1)


def test_unknown_models_and_tables_without_scattering_are_refused(opacity):
    with pytest.raises(ValueError, match="dsharp-zubko"):
        mwrl.OpacityConfig("nonsense")
    with pytest.raises(ValueError):
        mwrl.InferenceConfig(opacity_model="nonsense")
    bare = mwrl.OpacityTable(opacity.amax_mm / 10, opacity.frequency_GHz, opacity.kappa_abs)
    assert mwrl.simulate_profiles(make_config(), bare).observed_profile.max() > 0
    with pytest.raises(ValueError, match="scattering"):
        mwrl.simulate_profiles(with_dust(make_config(), scattering=True), bare)


def test_dust_settings_survive_yaml(tmp_path):
    cfg = with_dust(make_config(), model_name="M6", scattering=True)
    assert cfg.opacity.model_name == "dsharp-zubko-p90"
    assert cfg.fit_opacity == cfg.opacity  # the fit follows the true source by default
    cfg = cfg.with_inference(opacity_model="M1", scattering=False)
    assert cfg.fit_opacity == mwrl.OpacityConfig("dsharp", scattering=False)
    mwrl.save_config(cfg, tmp_path / "c.yaml")
    assert mwrl.load_config(tmp_path / "c.yaml") == cfg


# ---- simulation and fit -----------------------------------------------
@pytest.mark.parametrize("model", ["dsharp", "dsharp-zubko-p90"])
def test_scattering_ring_is_recovered(model):
    cfg = with_dust(make_config(sigma0=0.5, amax=1.0), model_name=model, scattering=True)
    sim, fast = mwrl.simulate(cfg), mwrl.simulate_profiles(cfg)
    assert np.allclose(sim.noisefree_profile, fast.noisefree_profile, atol=1e-3 * sim.noisefree_profile.max())
    fit = mwrl.fit_grid_adaptive(fast)
    assert fit.reduced_chi2 < 0.05
    for p in ("log10_sigma0", "log10_amax_mm", "temperature_K"):
        lo, _, hi = fit.interval(p, 0.95)
        assert lo <= fit.truth[p] <= hi, p


def test_wrong_dust_physics_in_the_fit_biases_it():
    cfg = with_dust(make_config(sigma0=2.5, amax=1.0), scattering=True)
    data = mwrl.simulate_profiles(cfg)
    right = mwrl.fit_grid(data)
    neglect = mwrl.fit_grid(data, cfg.with_inference(scattering=False))
    carbon = mwrl.fit_grid(data, cfg.with_inference(opacity_model="dsharp-zubko"))
    assert right.chi2_best < min(neglect.chi2_best, carbon.chi2_best)
    # an absorption-only fit reads the scattering-dimmed emission as cooler dust
    assert neglect.interval("temperature_K")[1] < right.interval("temperature_K")[1] - 2
    # more absorbing carbon needs less mass
    assert carbon.interval("log10_sigma0")[1] < right.interval("log10_sigma0")[1] - 0.15


def test_saved_runs_record_both_opacity_tables(tmp_path):
    cfg = with_dust(make_config(npix=256, pix=0.004), model_name="diana", scattering=True)
    cfg = cfg.with_inference(opacity_model="ricci")
    sim = mwrl.simulate(cfg)
    prov = mwrl.load_run(mwrl.save_run(tmp_path / "run", sim, [mwrl.fit_grid(sim)]))["provenance"]
    assert prov["opacity_table"].endswith("diana.npz") and prov["fit_opacity_table"].endswith("ricci.npz")
    assert prov["opacity_table_sha256"] != prov["fit_opacity_table_sha256"]


def test_survey_uses_the_dust_of_the_fit():
    base = with_dust(make_config(sigma0=2.5, amax=1.0), scattering=True).with_inference(scattering=False)
    sv = mwrl.SurveyConfig(mwrl.SurveyAxis("amax_mm", (1.0,)), mwrl.SurveyAxis("sigma0_g_cm2", (2.5,)),
                           adaptive=False)
    bias = mwrl.run_survey(base, sv).metric("bias", "beam_aware", "temperature_K")[0, 0]
    fit = mwrl.fit_grid(mwrl.simulate_profiles(base))
    assert bias == pytest.approx(fit.interval("temperature_K")[1] - 20.0) and bias < -2
