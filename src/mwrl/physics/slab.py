"""Emergent intensity of a vertically isothermal slab, with or without scattering."""
import numpy as np


def slab_factor(tau_abs, albedo=0.0, mu=1.0):
    """I_nu / B_nu(T) of an isothermal slab with absorption optical depth ``tau_abs``.

    ``albedo`` is the effective albedo w = k_sca(1-g) / (k_abs + k_sca(1-g)) and
    ``mu`` the cosine of the inclination.  Solution of Sierra et al. (2019), as
    used by Sierra et al. (2021, ApJS 257, 14, Eqs. 2-3)::

        I / B = 1 - exp(-t/mu) + w F(t, w),    t = tau_abs / (1 - w),  e = sqrt(1 - w)

        F = { [1 - exp(-(b + 1/mu) t)] / (b mu + 1) + [exp(-t/mu) - exp(-b t)] / (b mu - 1) }
            / { exp(-b t) (e - 1) - (e + 1) },    b = sqrt(3) e

    which integrates the source function of Miyake & Nakagawa (1993).  The arXiv
    version of the 2021 paper prints exp(+b t) in the last bracket; the sign
    above is the one that satisfies the transfer equation.  Without scattering
    (w = 0) this is 1 - exp(-tau_abs/mu).
    """
    tau_abs, w = np.asarray(tau_abs, dtype=float), np.asarray(albedo, dtype=float)
    if np.any(w < 0) or np.any(w >= 1):
        raise ValueError("the albedo must lie in [0, 1)")
    if not np.any(w):
        return -np.expm1(-tau_abs / mu)
    e = np.sqrt(1.0 - w)
    b = np.sqrt(3.0) * e
    t = tau_abs / (1.0 - w)
    p, q = np.expm1(-t / mu), np.expm1(-b * t)  # exp - 1 keeps optically thin slabs accurate
    # [exp(-t/mu) - exp(-b t)] / (b mu - 1) tends to (t/mu) exp(-t/mu) where b mu = 1 (w = 2/3 face-on)
    d = b * mu - 1.0
    near = np.abs(d) < 1e-6
    ratio = np.where(near, (1.0 + p) * t / mu, (p - q) / np.where(near, 1.0, d))
    bracket = -(p + q + p * q) / (b * mu + 1.0) + ratio
    return -p + w * bracket / (q * (e - 1.0) - 2.0)
