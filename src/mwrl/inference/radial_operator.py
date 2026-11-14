"""Fast radial forward operator for an axisymmetric source and circular beam.

For an axisymmetric intensity I(r) convolved with a circular Gaussian beam,

    I_conv(R) = int_0^inf I(r) (r / s^2) exp[-(R^2 + r^2) / (2 s^2)] I0(R r / s^2) dr,

which is evaluated with the exponentially scaled Bessel function ``i0e``.  The
operator H returned here maps I(r) sampled on a fine radial grid to the
area-weighted annular averages of the convolved profile, so a model profile is
simply ``H @ I``.  With ``sigma_beam = None`` H only does the annular
averaging of the *intrinsic* profile (the deliberately misspecified
"beam-ignored" model).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.special import i0e


@dataclass(frozen=True)
class RadialOperator:
    r_fine: np.ndarray  # (n_r,) radii where the intrinsic profile is sampled
    matrix: np.ndarray  # (n_bins, n_r)
    sigma_beam: Optional[float]

    def apply(self, intrinsic_profile):
        """Annular averages; ``intrinsic_profile`` has the radius on its last axis."""
        return np.asarray(intrinsic_profile) @ self.matrix.T


def fine_radial_grid(r0, w, sigma_beam=None, n_sigma=8.0, per_scale=8.0, n_max=6000):
    """Uniform grid covering r0 +- n_sigma*w and resolving both w and the beam."""
    scale = w if sigma_beam is None else min(w, sigma_beam)
    lo, hi = max(0.0, r0 - n_sigma * w), r0 + n_sigma * w
    n = int(np.clip(np.ceil((hi - lo) / (scale / per_scale)) + 1, 200, n_max))
    return np.linspace(lo, hi, n)


def _trapezoid_weights(r):
    w = np.empty_like(r)
    dr = np.diff(r)
    w[1:-1] = 0.5 * (dr[:-1] + dr[1:])
    w[0], w[-1] = 0.5 * dr[0], 0.5 * dr[-1]
    return w


def build_operator(
    r_fine, edges, sigma_beam=None, sub_per_scale=12.0, pixel_radii=None
) -> RadialOperator:
    """Build H for annuli with the given ``edges`` (same angular unit as r_fine).

    By default each annulus is a continuous area-weighted average.  If
    ``pixel_radii`` (radii of all image pixel centres) is given, the annulus is
    instead averaged over the radii of the pixels that actually fall in it, so
    the operator reproduces the pixel-based ``azimuthal_average`` measurement.
    """
    r_fine = np.asarray(r_fine, dtype=float)
    edges = np.asarray(edges, dtype=float)
    n_bins = edges.size - 1
    dr_fine = r_fine[1] - r_fine[0]
    if pixel_radii is not None:
        pixel_radii = np.sort(np.asarray(pixel_radii, dtype=float).ravel())
    quad = _trapezoid_weights(r_fine)
    H = np.zeros((n_bins, r_fine.size))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        scale = dr_fine if sigma_beam is None else min(sigma_beam / sub_per_scale, hi - lo)
        n_sub = int(max(8, np.ceil((hi - lo) / scale) * (2 if sigma_beam is None else 1)))
        if pixel_radii is None:
            R = lo + (np.arange(n_sub) + 0.5) * (hi - lo) / n_sub  # midpoint rule in R
            area_w = R / R.sum()  # area weighting: dA ~ R dR
        else:
            a, b = np.searchsorted(pixel_radii, [lo, hi], side="left")
            rad = pixel_radii[a:b]
            if rad.size == 0:
                raise ValueError("an annulus contains no pixels")
            sub = np.minimum(((rad - lo) / (hi - lo) * n_sub).astype(int), n_sub - 1)
            counts = np.bincount(sub, minlength=n_sub)
            keep = counts > 0
            R = np.bincount(sub, weights=rad, minlength=n_sub)[keep] / counts[keep]
            area_w = counts[keep] / rad.size
        if sigma_beam is None:
            # linear interpolation of I(r) at each R; zero outside the fine grid
            pos = (R - r_fine[0]) / dr_fine
            j = np.floor(pos).astype(int)
            t = pos - j
            ok = (j >= 0) & (j < r_fine.size - 1)
            np.add.at(H[i], j[ok], (area_w * (1 - t))[ok])
            np.add.at(H[i], j[ok] + 1, (area_w * t)[ok])
        else:
            s2 = sigma_beam**2
            RR, rr = R[:, None], r_fine[None, :]
            kern = (rr / s2) * np.exp(-0.5 * (RR - rr) ** 2 / s2) * i0e(RR * rr / s2)
            H[i] = area_w @ (kern * quad[None, :])
    return RadialOperator(r_fine=r_fine, matrix=H, sigma_beam=sigma_beam)
