"""Beam-correlated Gaussian image noise and its radial-profile covariance.

Noise model (a deliberate simplification, not CLEAN-image noise): white
Gaussian noise convolved with a Gaussian kernel of width sigma_b / sqrt(2), so
that the pixel-to-pixel correlation function is

    rho(d) = exp[-d^2 / (2 sigma_b^2)],

i.e. the noise is correlated on the scale of the synthesized beam.  The field
is scaled to the requested RMS in Jy/beam.
"""
import numpy as np
from scipy import ndimage

from .beam import fwhm_to_sigma
from .extraction import annulus_index


def _multiplier(shape, sigma_pix):
    """Fourier multiplier of a unit-integral periodic Gaussian (rfft2 layout)."""
    ones = np.ones((shape[0], shape[1] // 2 + 1))
    return ndimage.fourier_gaussian(ones, sigma=sigma_pix, n=shape[1])


def correlated_noise(grid, beam_fwhm_arcsec, rms, rng) -> np.ndarray:
    """One noise realization with pixel RMS ``rms`` and beam-scale correlation."""
    shape = (grid.npix, grid.npix)
    sigma_k = fwhm_to_sigma(beam_fwhm_arcsec) / grid.pixel_scale_arcsec / np.sqrt(2.0)
    white = rng.standard_normal(shape)
    mult = _multiplier(shape, sigma_k)
    field = np.fft.irfft2(np.fft.rfft2(white) * mult, s=shape)
    # exact std of the filtered field: sqrt(mean |multiplier|^2) over the full FFT plane
    full = np.fft.irfft2(mult**2, s=shape)[0, 0]
    return field * (rms / np.sqrt(full))


def profile_covariance(grid, edges_arcsec, beam_fwhm_arcsec, rms) -> np.ndarray:
    """Thermal covariance of the azimuthally averaged profile, (n_bins, n_bins).

    C = rms^2 W R W^T with R the pixel correlation matrix rho(|p-q|) and W the
    annular-averaging operator; evaluated with one FFT per annulus.
    """
    shape = (grid.npix, grid.npix)
    n_bins = len(edges_arcsec) - 1
    idx = annulus_index(grid, edges_arcsec)
    good = idx >= 0
    counts = np.bincount(idx[good], minlength=n_bins).astype(float)
    sigma_b = fwhm_to_sigma(beam_fwhm_arcsec) / grid.pixel_scale_arcsec
    sigma_k = sigma_b / np.sqrt(2.0)
    mult2 = _multiplier(shape, sigma_k) ** 2
    norm = np.fft.irfft2(mult2, s=shape)[0, 0]  # so that rho(0) = 1
    cov = np.empty((n_bins, n_bins))
    for i in range(n_bins):
        w = (idx == i) / counts[i]
        smooth = np.fft.irfft2(np.fft.rfft2(w) * mult2, s=shape) / norm
        cov[i] = np.bincount(idx[good], weights=smooth[good], minlength=n_bins) / counts
    cov = 0.5 * (cov + cov.T)
    return rms**2 * cov
