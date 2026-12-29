"""Posterior summaries on a regular grid: marginals, intervals, modes."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

PARAMS = ("log10_sigma0", "log10_amax_mm", "temperature_K")


def cell_widths(axis: np.ndarray) -> np.ndarray:
    """Integration weight of each grid node (trapezoid rule; works for non-uniform axes)."""
    axis = np.asarray(axis, dtype=float)
    if axis.size == 1:
        return np.ones(1)
    d = np.diff(axis)
    w = np.empty_like(axis)
    w[1:-1] = 0.5 * (d[:-1] + d[1:])
    w[0], w[-1] = 0.5 * d[0], 0.5 * d[-1]
    return w


def cell_edges(axis: np.ndarray) -> np.ndarray:
    """Edges of the cells whose widths are ``cell_widths`` (nodes own half-cells at the ends)."""
    axis = np.asarray(axis, dtype=float)
    if axis.size == 1:
        return np.array([axis[0] - 0.5, axis[0] + 0.5])
    mid = 0.5 * (axis[:-1] + axis[1:])
    return np.concatenate([[axis[0]], mid, [axis[-1]]])


def quantiles(axis, mass, q) -> np.ndarray:
    """Quantiles of a 1D probability-mass marginal, treating mass as uniform within cells."""
    mass = np.asarray(mass, dtype=float)
    cdf = np.concatenate([[0.0], np.cumsum(mass)])
    cdf /= cdf[-1]
    return np.interp(np.asarray(q, dtype=float), cdf, cell_edges(axis))


@dataclass(frozen=True)
class Mode:
    peak: float  # axis value of the mode maximum
    lower: float  # axis range attributed to the mode
    upper: float
    mass: float  # posterior probability in the mode


def find_modes(axis, mass, min_mass=0.01, valley_ratio=0.5) -> List[Mode]:
    """Split a 1D marginal into separate modes.

    Two neighbouring local maxima count as distinct modes only if the
    probability *density* between them drops below ``valley_ratio`` times the
    lower of the two peaks.  Modes holding less than ``min_mass`` are dropped.
    """
    axis = np.asarray(axis, dtype=float)
    mass = np.asarray(mass, dtype=float)
    if axis.size < 3:
        return [Mode(float(axis[np.argmax(mass)]), float(axis[0]), float(axis[-1]), 1.0)]
    dens = mass / cell_widths(axis)
    n = dens.size
    peaks = [
        i
        for i in range(n)
        if (i == 0 or dens[i] > dens[i - 1]) and (i == n - 1 or dens[i] >= dens[i + 1])
    ]
    peaks = [p for p in peaks if dens[p] > 0]
    if not peaks:
        peaks = [int(np.argmax(dens))]
    merged = True
    while merged and len(peaks) > 1:
        merged = False
        for k in range(len(peaks) - 1):
            a, b = peaks[k], peaks[k + 1]
            valley = dens[a : b + 1].min()
            if valley >= valley_ratio * min(dens[a], dens[b]):
                peaks.pop(k if dens[a] < dens[b] else k + 1)
                merged = True
                break
    bounds = [0]
    for a, b in zip(peaks[:-1], peaks[1:]):
        bounds.append(a + int(np.argmin(dens[a : b + 1])))
    bounds.append(n)
    edges = cell_edges(axis)
    total = mass.sum()
    modes = []
    for k, p in enumerate(peaks):
        lo, hi = bounds[k], bounds[k + 1]
        m = mass[lo:hi].sum() / total
        if m >= min_mass:
            modes.append(Mode(float(axis[p]), float(edges[lo]), float(edges[hi]), float(m)))
    return sorted(modes, key=lambda m: -m.mass)


def mass_near(axis, mass, value, half_width) -> float:
    """Posterior probability within ``value +- half_width`` (cells split linearly)."""
    lo, hi = quantile_position(axis, mass, value - half_width), quantile_position(
        axis, mass, value + half_width
    )
    return float(hi - lo)


def quantile_position(axis, mass, value) -> float:
    """CDF of the marginal evaluated at ``value``."""
    mass = np.asarray(mass, dtype=float)
    cdf = np.concatenate([[0.0], np.cumsum(mass)]) / mass.sum()
    return min(1.0, float(np.interp(value, cell_edges(axis), cdf, left=0.0, right=1.0)))  # cdf may round to 1 + 2e-16
