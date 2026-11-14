"""Circular Gaussian beams: widths, solid angles and image convolution."""
import numpy as np
from scipy import ndimage

FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
ARCSEC_TO_RAD = np.pi / (180.0 * 3600.0)


def fwhm_to_sigma(fwhm):
    return fwhm * FWHM_TO_SIGMA


def beam_solid_angle_sr(fwhm_arcsec: float) -> float:
    """Omega_b = 2 pi sigma_b^2 for a circular Gaussian beam, in steradian."""
    sigma_rad = fwhm_to_sigma(fwhm_arcsec) * ARCSEC_TO_RAD
    return 2.0 * np.pi * sigma_rad**2


def convolve_gaussian(image: np.ndarray, sigma_pix: float) -> np.ndarray:
    """Convolve with a unit-integral Gaussian (exact Fourier multiplier).

    The kernel is not truncated and the boundary is periodic, so the image sum
    is conserved to rounding error.  Callers must make sure the source and the
    beam tails fit inside the field of view (``ExperimentConfig.validate``).
    """
    if sigma_pix <= 0:
        return np.array(image, dtype=float, copy=True)
    ft = np.fft.rfft2(image)
    ft = ndimage.fourier_gaussian(ft, sigma=sigma_pix, n=image.shape[-1])
    return np.fft.irfft2(ft, s=image.shape)


def intensity_to_jy_per_beam(intensity_jy_sr, fwhm_arcsec: float):
    """Convert an (already convolved) intensity map from Jy/sr to Jy/beam."""
    return np.asarray(intensity_jy_sr) * beam_solid_angle_sr(fwhm_arcsec)
