import numpy as np
import pytest

import mwrl
from mwrl.observation.extraction import annulus_index, azimuthal_average
from mwrl.observation.noise import correlated_noise, profile_covariance


def test_noise_rms_and_correlation_length():
    grid = mwrl.ImageGrid(512, 0.002)
    rng = np.random.default_rng(1)
    field = correlated_noise(grid, 0.04, 2.0, rng)
    assert field.std() == pytest.approx(2.0, rel=0.03)
    # correlation at a lag of one beam sigma is exp(-1/2)
    lag = int(round(0.04 / 2.3548 / 0.002))
    corr = np.mean(field * np.roll(field, lag, axis=1)) / field.var()
    assert corr == pytest.approx(np.exp(-0.5 * (lag * 0.002 / (0.04 / 2.3548)) ** 2), abs=0.05)


def test_profile_covariance_matches_monte_carlo():
    grid = mwrl.ImageGrid(256, 0.004)
    edges = mwrl.Extraction(0.16, 0.40, 0.02).edges_arcsec
    cov = profile_covariance(grid, edges, 0.06, 1.0)
    assert np.all(np.linalg.eigvalsh(cov) > 0)
    idx = annulus_index(grid, edges)
    rng = np.random.default_rng(7)
    samples = np.array(
        [azimuthal_average(correlated_noise(grid, 0.06, 1.0, rng), grid, edges, idx) for _ in range(1500)]
    )
    emp = np.cov(samples.T)
    assert np.allclose(np.diag(emp), np.diag(cov), rtol=0.15)
    # neighbouring annuli are positively correlated, as predicted
    r_pred = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])
    r_emp = emp[0, 1] / np.sqrt(emp[0, 0] * emp[1, 1])
    assert r_pred > 0.1 and r_emp == pytest.approx(r_pred, abs=0.08)
    assert np.abs(emp - cov).max() < 0.15 * cov.max()


def test_seed_reproducibility():
    from conftest import make_config

    a = mwrl.simulate(make_config(inject_noise=True, seed=5, npix=256, pix=0.004))
    b = mwrl.simulate(make_config(inject_noise=True, seed=5, npix=256, pix=0.004))
    c = mwrl.simulate(make_config(inject_noise=True, seed=6, npix=256, pix=0.004))
    assert np.array_equal(a.noisy_images, b.noisy_images)
    assert not np.array_equal(a.noisy_images, c.noisy_images)
    assert np.array_equal(a.convolved_images, c.convolved_images)
