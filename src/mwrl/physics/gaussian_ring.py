"""Gaussian dust ring: surface density, optical depth and intrinsic emission."""
import numpy as np

from .planck import planck_jy_sr
from .slab import slab_factor


def ring_shape(r, r0, w):
    """Dimensionless Gaussian profile g(r) = exp[-(r-r0)^2 / (2 w^2)].

    ``r``, ``r0`` and ``w`` only need to share a unit (au or arcsec).
    """
    r = np.asarray(r, dtype=float)
    return np.exp(-0.5 * ((r - r0) / w) ** 2)


def surface_density(r_au, model):
    """Sigma_d(r) in g cm^-2."""
    return model.sigma0_g_cm2 * ring_shape(r_au, model.radius_au, model.width_sigma_au)


def optical_depth(r_au, model, frequency_GHz, opacity):
    """Face-on absorption optical depth tau_nu(r) = kappa_abs * Sigma_d (without the scattering part)."""
    kappa = opacity.kappa_abs_at(frequency_GHz, model.amax_mm)
    return kappa * surface_density(r_au, model)


def slab_intensity(frequency_GHz, temperature_K, sigma_g_cm2, amax_mm, opacity, scattering=False):
    """Uniform face-on slab in Jy sr^-1: B_nu(T) [1 - exp(-kappa Sigma)] without scattering."""
    tau = opacity.kappa_abs_at(frequency_GHz, amax_mm) * np.asarray(sigma_g_cm2, dtype=float)
    albedo = opacity.albedo_at(frequency_GHz, amax_mm) if scattering else 0.0
    return planck_jy_sr(frequency_GHz, temperature_K) * slab_factor(tau, albedo)


def intrinsic_intensity(r_au, model, frequency_GHz, opacity, scattering=False):
    """Intrinsic specific intensity I_nu(r) of the ring in Jy sr^-1."""
    sigma = surface_density(r_au, model)
    return slab_intensity(frequency_GHz, model.temperature_K, sigma, model.amax_mm, opacity, scattering)
