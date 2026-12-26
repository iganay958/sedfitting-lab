"""Profile-space simulator: the same observation as ``simulate`` without 2D images.

The noise-free profile comes from the radial beam operator (validated against
the 2D simulator to better than 1e-3), and noise is drawn directly from the
profile covariance, which is statistically identical to adding beam-correlated
image noise and then averaging over annuli.  About 100x faster than
``simulate``; used for surveys with many true models and noise realizations.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Tuple

import numpy as np

from ..config import ExperimentConfig, Extraction, ImageGrid
from ..inference.radial_operator import build_operator, fine_radial_grid
from ..physics.gaussian_ring import intrinsic_intensity, optical_depth
from ..physics.opacity import OpacityTable
from .beam import beam_solid_angle_sr, fwhm_to_sigma
from .extraction import pixel_radius_arcsec
from .noise import profile_covariance


@dataclass(frozen=True)
class ProfileData:
    """Radial-profile data set; accepted by ``fit_grid`` in place of a Simulation."""

    config: ExperimentConfig
    r_edges_arcsec: np.ndarray
    r_centers_arcsec: np.ndarray
    observed_profile: np.ndarray  # (band, radius) Jy/beam
    noisefree_profile: np.ndarray  # (band, radius) Jy/beam
    thermal_covariance: Tuple[np.ndarray, ...]
    beam_solid_angle_sr: np.ndarray
    applied_gain: np.ndarray
    peak_optical_depth: np.ndarray

    def profile_sigma(self) -> np.ndarray:
        return np.array([np.sqrt(np.diag(c)) for c in self.thermal_covariance])


@lru_cache(maxsize=64)
def _unit_covariance(image: ImageGrid, extraction: Extraction, fwhm: float):
    cov = profile_covariance(image, extraction.edges_arcsec, fwhm, 1.0)
    scale = np.sqrt(np.diag(cov))
    corr = cov / np.outer(scale, scale)
    for jitter in (0.0, 1e-10, 1e-8, 1e-6, 1e-4):
        try:
            chol = np.linalg.cholesky(corr + jitter * np.eye(len(corr))) * scale[:, None]
            break
        except np.linalg.LinAlgError:
            continue
    else:
        raise np.linalg.LinAlgError("profile covariance is not positive definite")
    return cov, chol


@lru_cache(maxsize=128)
def _operator(image: ImageGrid, extraction: Extraction, r0: float, w: float, fwhm: float):
    sig = fwhm_to_sigma(fwhm)
    edges = extraction.edges_arcsec
    pix_r = np.sort(pixel_radius_arcsec(image).ravel())
    return build_operator(fine_radial_grid(r0, w, sig), edges, sig, pixel_radii=pix_r[pix_r < edges[-1]])


def simulate_profiles(
    config: ExperimentConfig,
    opacity: Optional[OpacityTable] = None,
    rng: Optional[np.random.Generator] = None,
) -> ProfileData:
    """Observed radial profiles for ``config`` (noise and gains as configured)."""
    opacity = opacity or OpacityTable.for_config(config.opacity)
    src = config.source
    rng = rng if rng is not None else np.random.default_rng(int(config.seed))
    n, n_r = len(config.bands), config.extraction.n_bins
    clean = np.empty((n, n_r))
    observed = np.empty((n, n_r))
    omega, gains, tau = np.empty(n), np.ones(n), np.empty(n)
    covs = []
    for i, band in enumerate(config.bands):
        op = _operator(config.image, config.extraction, src.radius_arcsec, src.width_sigma_arcsec,
                       band.beam_fwhm_arcsec)
        omega[i] = beam_solid_angle_sr(band.beam_fwhm_arcsec)
        clean[i] = op.apply(
            intrinsic_intensity(op.r_fine * src.distance_pc, src, band.frequency_GHz, opacity,
                                config.opacity.scattering)
        ) * omega[i]
        tau[i] = optical_depth(src.radius_au, src, band.frequency_GHz, opacity)
        cov1, chol1 = _unit_covariance(config.image, config.extraction, band.beam_fwhm_arcsec)
        rms = band.rms_Jy_per_beam
        covs.append(cov1 * rms**2)
        obs = clean[i]
        if config.inject_calibration_error and band.calibration_fraction > 0:
            gains[i] = 1.0 + band.calibration_fraction * rng.standard_normal()
            obs = obs * gains[i]
        if config.inject_noise:
            obs = obs + rms * (chol1 @ rng.standard_normal(n_r))
        observed[i] = obs
    return ProfileData(
        config=config,
        r_edges_arcsec=config.extraction.edges_arcsec,
        r_centers_arcsec=config.extraction.centers_arcsec,
        observed_profile=observed,
        noisefree_profile=clean,
        thermal_covariance=tuple(covs),
        beam_solid_angle_sr=omega,
        applied_gain=gains,
        peak_optical_depth=tau,
    )
