"""Full 2D synthetic observation of a Gaussian ring."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from ..config import ExperimentConfig
from ..physics.gaussian_ring import intrinsic_intensity, optical_depth
from ..physics.opacity import OpacityTable
from .beam import beam_solid_angle_sr, convolve_gaussian, fwhm_to_sigma
from .extraction import annulus_index, azimuthal_average, pixel_radius_arcsec
from .noise import correlated_noise, profile_covariance


@dataclass(frozen=True)
class Simulation:
    """Synthetic multi-band observation.  Band axis follows ``config.bands``."""

    config: ExperimentConfig
    intrinsic_images: np.ndarray  # (band, y, x)  Jy/sr
    convolved_images: np.ndarray  # (band, y, x)  Jy/beam, noise-free
    noisy_images: np.ndarray  # (band, y, x)  Jy/beam, what is "observed"
    r_edges_arcsec: np.ndarray
    r_centers_arcsec: np.ndarray
    observed_profile: np.ndarray  # (band, radius) Jy/beam, from noisy_images
    noisefree_profile: np.ndarray  # (band, radius) Jy/beam, from convolved_images
    intrinsic_profile: np.ndarray  # (band, radius) Jy/sr, annular mean of the intrinsic map
    thermal_covariance: Tuple[np.ndarray, ...]  # per band (radius, radius) (Jy/beam)^2
    beam_solid_angle_sr: np.ndarray  # (band,)
    applied_gain: np.ndarray  # (band,) multiplicative calibration factor used
    peak_optical_depth: np.ndarray  # (band,) absorption tau at the ring centre

    @property
    def band_names(self):
        return [b.name for b in self.config.bands]

    @property
    def extent_arcsec(self):
        g = self.config.image
        lo = -(g.npix // 2) * g.pixel_scale_arcsec
        hi = lo + g.npix * g.pixel_scale_arcsec
        return lo, hi

    def profile_sigma(self) -> np.ndarray:
        """1-sigma thermal uncertainty of each profile point, (band, radius)."""
        return np.array([np.sqrt(np.diag(c)) for c in self.thermal_covariance])


def simulate(config: ExperimentConfig, opacity: OpacityTable | None = None) -> Simulation:
    """Generate intrinsic, beam-convolved and (optionally) noisy images + profiles.

    The intensity map is convolved first and only then converted to Jy/beam.
    ``config.inject_noise = False`` adds no random noise, but the per-band RMS
    still defines the uncertainty model used by the likelihood.
    """
    opacity = opacity or OpacityTable.for_config(config.opacity)
    grid, src = config.image, config.source
    r_arcsec = pixel_radius_arcsec(grid)
    r_au = r_arcsec * src.distance_pc
    edges = config.extraction.edges_arcsec
    index = annulus_index(grid, edges)

    n = len(config.bands)
    shape = (n, grid.npix, grid.npix)
    intrinsic = np.empty(shape)
    convolved = np.empty(shape)
    noisy = np.empty(shape)
    omega = np.empty(n)
    gains = np.ones(n)
    tau_peak = np.empty(n)
    covs = []
    for i, band in enumerate(config.bands):
        intrinsic[i] = intrinsic_intensity(
            r_au, src, band.frequency_GHz, opacity, config.opacity.scattering)
        omega[i] = beam_solid_angle_sr(band.beam_fwhm_arcsec)
        sigma_pix = fwhm_to_sigma(band.beam_fwhm_arcsec) / grid.pixel_scale_arcsec
        convolved[i] = convolve_gaussian(intrinsic[i], sigma_pix) * omega[i]
        tau_peak[i] = optical_depth(src.radius_au, src, band.frequency_GHz, opacity)
        rng = np.random.default_rng([int(config.seed), i])
        observed = convolved[i]
        if config.inject_calibration_error and band.calibration_fraction > 0:
            gains[i] = 1.0 + band.calibration_fraction * rng.standard_normal()
            observed = observed * gains[i]
        if config.inject_noise:
            observed = observed + correlated_noise(
                grid, band.beam_fwhm_arcsec, band.rms_Jy_per_beam, rng
            )
        noisy[i] = observed
        covs.append(profile_covariance(grid, edges, band.beam_fwhm_arcsec, band.rms_Jy_per_beam))

    def profiles(cube):
        return np.array([azimuthal_average(img, grid, edges, index) for img in cube])

    return Simulation(
        config=config,
        intrinsic_images=intrinsic,
        convolved_images=convolved,
        noisy_images=noisy,
        r_edges_arcsec=edges,
        r_centers_arcsec=config.extraction.centers_arcsec,
        observed_profile=profiles(noisy),
        noisefree_profile=profiles(convolved),
        intrinsic_profile=profiles(intrinsic),
        thermal_covariance=tuple(covs),
        beam_solid_angle_sr=omega,
        applied_gain=gains,
        peak_optical_depth=tau_peak,
    )
