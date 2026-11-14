"""Planck function (full expression; never Rayleigh-Jeans)."""
import numpy as np

H_CGS = 6.62607015e-27  # erg s
KB_CGS = 1.380649e-16  # erg / K
C_CGS = 2.99792458e10  # cm / s
JY_CGS = 1e-23  # erg s^-1 cm^-2 Hz^-1


def planck_jy_sr(frequency_GHz, temperature_K):
    """B_nu(T) in Jy sr^-1.  Inputs broadcast against each other."""
    nu = np.asarray(frequency_GHz, dtype=float) * 1e9
    T = np.asarray(temperature_K, dtype=float)
    x = H_CGS * nu / (KB_CGS * T)
    return (2.0 * H_CGS * nu**3 / C_CGS**2) / np.expm1(x) / JY_CGS
