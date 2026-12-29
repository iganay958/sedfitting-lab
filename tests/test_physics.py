import numpy as np
import pytest

import mwrl
from mwrl.physics.gaussian_ring import intrinsic_intensity, slab_intensity, surface_density
from mwrl.physics.planck import planck_jy_sr


def test_planck_limits():
    # Rayleigh-Jeans at low frequency / high temperature: B = 2 nu^2 k T / c^2
    nu, T = 1.0, 1000.0
    rj = 2 * (nu * 1e9) ** 2 * 1.380649e-16 * T / 2.99792458e10**2 / 1e-23
    assert planck_jy_sr(nu, T) == pytest.approx(rj, rel=1e-4)
    # the full Planck function is well below RJ in Band 7 at 20 K
    rj345 = 2 * (345e9) ** 2 * 1.380649e-16 * 20.0 / 2.99792458e10**2 / 1e-23
    assert planck_jy_sr(345.0, 20.0) / rj345 == pytest.approx(0.640, abs=0.005)


def test_opacity_reference_values(opacity):
    # DSHARP mixture, independent Mie code with 400 grain sizes per decade: (GHz, amax [mm], kappa_abs)
    for nu, amax, kappa in ((100.0, 1.0, 0.30458), (230.0, 1.0, 1.86654), (230.0, 0.1, 0.41608),
                            (230.0, 0.258, 0.78174), (345.0, 0.172, 1.53930),  # steep rise near lambda / 2 pi
                            (100.0, 10.0, 0.39598), (230.0, 10.0, 1.21400)):
        assert opacity.kappa_abs_at(nu, amax) == pytest.approx(kappa, rel=2e-3)


def test_opacity_exact_on_nodes_and_vectorized(opacity):
    k = opacity.kappa_grid(opacity.frequency_GHz[[3, 50]], opacity.amax_mm[[10, 120]])
    assert np.allclose(k, opacity.kappa_abs[np.ix_([10, 120], [3, 50])], rtol=1e-12)
    assert opacity.kappa_abs_at(230.0, np.array([0.1, 1.0])).shape == (2,)


@pytest.mark.parametrize("nu,amax", [(10.0, 1.0), (2000.0, 1.0), (230.0, 1e-5), (230.0, 5e3)])
def test_opacity_refuses_extrapolation(opacity, nu, amax):
    with pytest.raises(ValueError):
        opacity.kappa_abs_at(nu, amax)


def test_optically_thin_and_thick_limits(opacity):
    nu, T, amax = 230.0, 20.0, 1.0
    kappa = opacity.kappa_abs_at(nu, amax)
    thin = slab_intensity(nu, T, 1e-6, amax, opacity)
    assert thin == pytest.approx(planck_jy_sr(nu, T) * kappa * 1e-6, rel=1e-5)
    thick = slab_intensity(nu, T, 1e4, amax, opacity)
    assert thick == pytest.approx(planck_jy_sr(nu, T), rel=1e-12)


def test_ring_profile(opacity):
    ring = mwrl.RingModel(2.5, 0.1, 20.0, 40.0, 5.0)
    assert surface_density(40.0, ring) == pytest.approx(2.5)
    assert surface_density(45.0, ring) == pytest.approx(2.5 * np.exp(-0.5))
    assert ring.radius_arcsec == pytest.approx(40.0 / 140.0)
    peak = intrinsic_intensity(40.0, ring, 230.0, opacity)
    assert peak == pytest.approx(slab_intensity(230.0, 20.0, 2.5, 0.1, opacity))


def test_config_validation_and_yaml_roundtrip(tmp_path):
    from conftest import make_config

    cfg = make_config()
    path = tmp_path / "c.yaml"
    mwrl.save_config(cfg, path)
    assert mwrl.load_config(path) == cfg
    with pytest.raises(ValueError):
        mwrl.RingModel(-1.0, 0.1, 20.0)
    with pytest.raises(ValueError):
        mwrl.GridAxis(1.0, 0.0, 10)
    with pytest.raises(ValueError):  # beam under-sampled by the pixels
        make_config(beam=0.004)
    with pytest.raises(ValueError):  # ring does not fit in the image
        make_config(npix=128)


def test_shipped_benchmark_config_loads():
    from pathlib import Path

    cfg = mwrl.load_config(Path(__file__).parents[1] / "configs" / "ring_benchmark_001.yaml")
    assert cfg.source.sigma0_g_cm2 == 2.5 and len(cfg.bands) == 3
