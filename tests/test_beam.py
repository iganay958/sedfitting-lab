import numpy as np
import pytest

import mwrl
from conftest import make_config
from mwrl.inference.radial_operator import build_operator, fine_radial_grid
from mwrl.observation.beam import beam_solid_angle_sr, convolve_gaussian, fwhm_to_sigma
from mwrl.observation.extraction import pixel_radius_arcsec
from mwrl.physics.gaussian_ring import intrinsic_intensity


def test_beam_solid_angle():
    # Omega = pi FWHM^2 / (4 ln 2)
    fwhm_rad = 0.04 * np.pi / 180 / 3600
    assert beam_solid_angle_sr(0.04) == pytest.approx(np.pi * fwhm_rad**2 / (4 * np.log(2)), rel=1e-12)


def test_flux_conservation(benchmark_sim):
    sim = benchmark_sim
    for i in range(3):
        flux_in = sim.intrinsic_images[i].sum()
        flux_out = sim.convolved_images[i].sum() / sim.beam_solid_angle_sr[i]
        assert flux_out == pytest.approx(flux_in, rel=1e-10)


def test_convolution_of_point_source_is_the_beam():
    img = np.zeros((128, 128))
    img[64, 64] = 1.0
    out = convolve_gaussian(img, 5.0)
    y, x = np.indices(img.shape)
    expected = np.exp(-0.5 * ((x - 64) ** 2 + (y - 64) ** 2) / 25.0) / (2 * np.pi * 25.0)
    assert np.allclose(out, expected, atol=1e-7)


def _radial_model(cfg, sim, i, opacity, beam=True, pixels=True):
    band = cfg.bands[i]
    sb = fwhm_to_sigma(band.beam_fwhm_arcsec) if beam else None
    r = fine_radial_grid(cfg.source.radius_arcsec, cfg.source.width_sigma_arcsec, sb)
    op = build_operator(r, sim.r_edges_arcsec, sb,
                        pixel_radii=pixel_radius_arcsec(cfg.image) if pixels else None)
    return op.apply(intrinsic_intensity(r * cfg.source.distance_pc, cfg.source, band.frequency_GHz, opacity))


@pytest.mark.parametrize("beam,width", [(0.04, 5.0), (0.02, 5.0), (0.08, 3.0), (0.04, 1.3)])
def test_radial_operator_matches_2d_simulation(opacity, beam, width):
    cfg = make_config(beam=beam, width=width)
    sim = mwrl.simulate(cfg)
    for i in range(3):
        model = _radial_model(cfg, sim, i, opacity) * sim.beam_solid_angle_sr[i]
        err = np.abs(model - sim.noisefree_profile[i]).max() / sim.noisefree_profile[i].max()
        assert err < 1e-3
        # a continuous annulus (no knowledge of the pixel grid) agrees to pixelization accuracy
        cont = _radial_model(cfg, sim, i, opacity, pixels=False) * sim.beam_solid_angle_sr[i]
        assert np.abs(cont - sim.noisefree_profile[i]).max() / sim.noisefree_profile[i].max() < 1e-2


def test_no_beam_operator_matches_intrinsic_profile(opacity, benchmark_sim):
    cfg, sim = benchmark_sim.config, benchmark_sim
    for i in range(3):
        model = _radial_model(cfg, sim, i, opacity, beam=False)
        assert np.abs(model - sim.intrinsic_profile[i]).max() / sim.intrinsic_profile[i].max() < 1e-3


def test_narrow_beam_approaches_intrinsic(opacity):
    cfg = make_config(beam=0.006, pix=0.001, npix=1024)
    sim = mwrl.simulate(cfg)
    for i in range(3):
        conv = sim.noisefree_profile[i] / sim.beam_solid_angle_sr[i]
        assert np.abs(conv - sim.intrinsic_profile[i]).max() / sim.intrinsic_profile[i].max() < 5e-3
