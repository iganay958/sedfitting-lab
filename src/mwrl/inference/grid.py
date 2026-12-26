"""Grid-based Bayesian inference of (log10 Sigma0, log10 amax, T) for the ring.

Likelihood: joint multi-band Gaussian likelihood of the azimuthally averaged
profiles, with a beam-correlated thermal covariance per band (bands are
independent) and an optional marginalized multiplicative calibration error,
C = C_thermal + f^2 m m^T.

Speed: at fixed (Sigma0, amax) the spatial shape of the model is independent
of T, so with the whitened shape s the three numbers d.d, d.s and s.s per band
give chi^2 for every temperature analytically.  No 2D convolution is done in
the fit; models come from the radial operator.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import logsumexp

from ..config import ExperimentConfig, InferenceConfig, OpacityConfig
from ..physics.gaussian_ring import ring_shape
from ..physics.opacity import OpacityTable
from ..physics.planck import planck_jy_sr
from ..physics.slab import slab_factor
from ..observation.beam import beam_solid_angle_sr, fwhm_to_sigma
from ..observation.extraction import pixel_radius_arcsec
from . import posterior as post
from .radial_operator import build_operator, fine_radial_grid


@dataclass(frozen=True)
class FitResult:
    """Posterior on the grid.  ``posterior`` holds probability *mass* per node
    (sums to 1), with axes (log10_sigma0, log10_amax_mm, temperature_K)."""

    config: ExperimentConfig
    beam_aware: bool
    temperature_fixed: bool
    axes: Dict[str, np.ndarray]
    posterior: np.ndarray
    log_likelihood: np.ndarray
    log_evidence: float
    map_index: tuple
    best_fit_profile: np.ndarray  # (band, radius) Jy/beam at the MAP node
    chi2_best: float  # thermal-covariance chi^2 of the MAP model
    n_data: int
    jitter: float  # relative diagonal regularization that was needed (0 if none)
    truth: Optional[Dict[str, float]] = None
    label: str = ""
    refinements: int = 0  # number of automatic grid zooms (see fit_grid_adaptive)

    # ---- point estimates -------------------------------------------------
    @property
    def n_free(self) -> int:
        return 2 if self.temperature_fixed else 3

    @property
    def map_estimate(self) -> Dict[str, float]:
        return {p: float(self.axes[p][i]) for p, i in zip(post.PARAMS, self.map_index)}

    @property
    def reduced_chi2(self) -> float:
        dof = self.n_data - self.n_free
        return self.chi2_best / dof if dof > 0 else float("nan")

    # ---- marginals -------------------------------------------------------
    def marginal(self, param: str) -> np.ndarray:
        """1D marginal probability mass along ``param``."""
        k = post.PARAMS.index(param)
        return self.posterior.sum(axis=tuple(a for a in range(3) if a != k))

    def marginal_density(self, param: str) -> np.ndarray:
        return self.marginal(param) / post.cell_widths(self.axes[param])

    def marginal2d(self, param_x: str, param_y: str) -> np.ndarray:
        """2D joint probability mass, shape (len(y), len(x))."""
        kx, ky = post.PARAMS.index(param_x), post.PARAMS.index(param_y)
        other = ({0, 1, 2} - {kx, ky}).pop()
        m = self.posterior.sum(axis=other)
        return m.T if kx < ky else m

    def interval(self, param: str, level: float = 0.68):
        """(lower, median, upper) of the central credible interval."""
        lo, med, hi = post.quantiles(
            self.axes[param], self.marginal(param), [(1 - level) / 2, 0.5, (1 + level) / 2]
        )
        return float(lo), float(med), float(hi)

    def modes(self, param: str, **kw) -> List[post.Mode]:
        return post.find_modes(self.axes[param], self.marginal(param), **kw)

    def summary(self) -> dict:
        """JSON-friendly summary of the fit (and of the recovery, if truth is known)."""
        out = {
            "label": self.label,
            "beam_aware": self.beam_aware,
            "temperature_fixed": self.temperature_fixed,
            "chi2_best": self.chi2_best,
            "n_data": self.n_data,
            "reduced_chi2": self.reduced_chi2,
            "log_evidence": self.log_evidence,
            "covariance_jitter": self.jitter,
            "grid_refinements": self.refinements,
            "parameters": {},
        }
        for p in post.PARAMS:
            if p == "temperature_K" and self.temperature_fixed:
                entry = {"fixed": float(self.axes[p][0])}
            else:
                lo, med, hi = self.interval(p)
                modes = self.modes(p)
                dens = self.marginal_density(p)
                entry = {
                    "map": self.map_estimate[p],
                    "median": med,
                    "p16": lo,
                    "p84": hi,
                    "n_modes": len(modes),
                    "modes": [m.__dict__ for m in modes],
                    "grid_limited": bool(
                        (hi - lo) < 2.0 * (self.axes[p][1] - self.axes[p][0]) and len(modes) == 1
                    ),
                    # posterior density still substantial at a prior limit
                    "at_grid_edge": bool(max(dens[0], dens[-1]) > 0.1 * dens.max()),
                }
            if self.truth is not None:
                t = self.truth[p]
                entry["truth"] = t
                if "median" in entry:
                    entry["bias_median"] = entry["median"] - t
                    entry["bias_map"] = entry["map"] - t
                    entry["truth_in_68"] = bool(entry["p16"] <= t <= entry["p84"])
                    entry["truth_quantile"] = post.quantile_position(
                        self.axes[p], self.marginal(p), t
                    )
                    half = 0.3 if p.startswith("log10") else 0.2 * t
                    entry["prob_near_truth"] = post.mass_near(
                        self.axes[p], self.marginal(p), t, half
                    )
            out["parameters"][p] = entry
        return out


def _whitener(cov, independent):
    """Lower Cholesky factor of ``cov`` (diagonal only if ``independent``)."""
    if independent:
        return np.diag(np.sqrt(np.diag(cov))), 0.0
    scale = np.sqrt(np.diag(cov))
    corr = cov / np.outer(scale, scale)
    jitter = 0.0
    for jitter in (0.0, 1e-10, 1e-8, 1e-6, 1e-4):
        try:
            L = cholesky(corr + jitter * np.eye(len(corr)), lower=True)
            return scale[:, None] * L, jitter
        except np.linalg.LinAlgError:
            continue
    raise np.linalg.LinAlgError("profile covariance is not positive definite")


_SHAPE_CACHE: "OrderedDict" = OrderedDict()
_SHAPE_CACHE_SIZE = 64


def model_shapes(config: ExperimentConfig, beam_aware: bool, opacity: OpacityTable, cache: bool = True):
    """Model profiles per unit Planck function, one array (n_sigma, n_amax, n_radius) per band.

    At fixed (Sigma0, amax) the model is B_nu(T) times this shape [Jy/beam per
    Jy/sr], with or without scattering.  The shapes do not depend on the data or
    on the true Sigma0, amax, T and dust, so they are cached and reused across
    noise realizations and survey cells.
    """
    scattering = config.fit_opacity.scattering
    src = config.source
    key = (
        replace(config, source=replace(src, sigma0_g_cm2=1.0, amax_mm=1.0, temperature_K=1.0),
                name="", seed=0, inject_noise=False, inject_calibration_error=False, opacity=OpacityConfig(),
                inference=replace(config.inference, fixed_temperature_K=None, likelihood="independent",
                                  include_calibration=True, beam_aware=True,
                                  temperature_K=InferenceConfig().temperature_K,
                                  opacity_model=None, opacity_table=None, scattering=None)),
        bool(beam_aware), opacity.sha256 or id(opacity), scattering,
    )
    if cache and key in _SHAPE_CACHE:
        _SHAPE_CACHE.move_to_end(key)
        return _SHAPE_CACHE[key]
    inf = config.inference
    edges = config.extraction.edges_arcsec
    sigma0, amax = 10.0 ** inf.log10_sigma0.values, 10.0 ** inf.log10_amax_mm.values
    freqs = [b.frequency_GHz for b in config.bands]
    kappa = opacity.kappa_grid(freqs, amax)  # (na, nb)
    albedo = opacity.albedo_grid(freqs, amax) if scattering else np.zeros_like(kappa)
    r0, w = src.radius_arcsec, src.width_sigma_arcsec
    pix_r = np.sort(pixel_radius_arcsec(config.image).ravel())
    pix_r = pix_r[pix_r < edges[-1]]
    shapes = []
    for ib, band in enumerate(config.bands):
        sig_b = fwhm_to_sigma(band.beam_fwhm_arcsec) if beam_aware else None
        r_fine = fine_radial_grid(r0, w, sig_b)
        op = build_operator(r_fine, edges, sig_b, pixel_radii=pix_r)
        g = ring_shape(r_fine, r0, w)
        HT = op.matrix.T * beam_solid_angle_sr(band.beam_fwhm_arcsec)
        shape = np.empty((sigma0.size, amax.size, edges.size - 1))
        for ia in range(amax.size):
            shape[:, ia, :] = slab_factor(kappa[ia, ib] * sigma0[:, None] * g[None, :], albedo[ia, ib]) @ HT
        shapes.append(shape)
    if cache:
        _SHAPE_CACHE[key] = shapes
        while len(_SHAPE_CACHE) > _SHAPE_CACHE_SIZE:
            _SHAPE_CACHE.popitem(last=False)
    return shapes


def fit_grid(
    simulation,
    config: Optional[ExperimentConfig] = None,
    beam_aware: Optional[bool] = None,
    opacity: Optional[OpacityTable] = None,
    label: Optional[str] = None,
    prior_volume: Optional[float] = None,
    cache: bool = True,
) -> FitResult:
    """Evaluate the posterior of the ring parameters on the configured grid.

    ``simulation`` is a :class:`Simulation` or a :class:`ProfileData` (anything
    with ``config``, ``observed_profile`` and ``thermal_covariance``).
    ``beam_aware=False`` fits the intrinsic (unconvolved) ring model, annulus
    averaged, directly to the beam-convolved data: a deliberately misspecified
    model.  The dust model and scattering of the fit are ``config.fit_opacity``,
    which may differ from what was simulated; ``opacity`` replaces its table.
    """
    config = config or simulation.config
    inf = config.inference
    beam_aware = inf.beam_aware if beam_aware is None else bool(beam_aware)
    opacity = opacity or OpacityTable.for_config(config.fit_opacity)
    src = config.source
    data = simulation.observed_profile
    bands = config.bands

    logS, loga = inf.log10_sigma0.values, inf.log10_amax_mm.values
    fixed_T = inf.fixed_temperature_K is not None
    T = np.array([inf.fixed_temperature_K]) if fixed_T else inf.temperature_K.values
    shapes = model_shapes(config, beam_aware, opacity, cache=cache)
    if shapes[0].shape[2] != data.shape[1]:
        raise ValueError("the data profile and config.extraction have different numbers of radial bins")

    lnL = np.zeros((logS.size, loga.size, T.size))
    jitters = []
    chi2_thermal = np.zeros_like(lnL)
    for ib, band in enumerate(bands):
        L, jit = _whitener(simulation.thermal_covariance[ib], inf.likelihood == "independent")
        jitters.append(jit)
        d_w = solve_triangular(L, data[ib], lower=True)
        dd = d_w @ d_w
        flat = shapes[ib].reshape(-1, shapes[ib].shape[2])
        s_w = solve_triangular(L, flat.T, lower=True).T  # whitened shapes
        ds = (s_w @ d_w).reshape(logS.size, loga.size)
        ss = np.einsum("ij,ij->i", s_w, s_w).reshape(logS.size, loga.size)
        B = planck_jy_sr(band.frequency_GHz, T)[None, None, :]
        A = B**2 * ss[..., None]  # m C^-1 m
        q = dd - 2.0 * B * ds[..., None] + A  # r C^-1 r
        chi2_thermal += q
        f = band.calibration_fraction if inf.include_calibration else 0.0
        if f > 0:
            p = B * ds[..., None] - A  # m C^-1 r
            lnL += -0.5 * (q - f**2 * p**2 / (1.0 + f**2 * A) + np.log1p(f**2 * A))
        else:
            lnL += -0.5 * q

    # uniform priors within the grid limits; probability mass = density x cell volume
    wS, wa = post.cell_widths(logS), post.cell_widths(loga)
    wT = post.cell_widths(T)
    log_w = np.log(wS)[:, None, None] + np.log(wa)[None, :, None] + np.log(wT)[None, None, :]
    volume = (logS[-1] - logS[0]) * (loga[-1] - loga[0]) * (1.0 if fixed_T else T[-1] - T[0])
    if prior_volume is not None:
        volume = prior_volume
    log_mass = lnL + log_w
    norm = logsumexp(log_mass)
    posterior = np.exp(log_mass - norm)
    imap = np.unravel_index(int(np.argmax(lnL)), lnL.shape)
    best = np.array(
        [
            planck_jy_sr(b.frequency_GHz, T[imap[2]]) * shapes[ib][imap[0], imap[1]]
            for ib, b in enumerate(bands)
        ]
    )
    truth = {
        "log10_sigma0": float(np.log10(src.sigma0_g_cm2)),
        "log10_amax_mm": float(np.log10(src.amax_mm)),
        "temperature_K": float(src.temperature_K),
    }
    if label is None:
        label = "Beam aware" if beam_aware else "Beam ignored"
        if fixed_T:
            label += f", T fixed {T[0]:g} K"
    return FitResult(
        config=config,
        beam_aware=beam_aware,
        temperature_fixed=fixed_T,
        axes={"log10_sigma0": logS, "log10_amax_mm": loga, "temperature_K": T},
        posterior=posterior,
        log_likelihood=lnL,
        log_evidence=float(norm - np.log(volume)),
        map_index=tuple(int(i) for i in imap),
        best_fit_profile=best,
        chi2_best=float(chi2_thermal[imap]),
        n_data=int(data.size),
        jitter=float(max(jitters)),
        truth=truth,
        label=label,
    )


def fit_grid_adaptive(
    simulation,
    config: Optional[ExperimentConfig] = None,
    beam_aware: Optional[bool] = None,
    opacity: Optional[OpacityTable] = None,
    label: Optional[str] = None,
    max_refine: int = 4,
    min_cells: float = 6.0,
    support: float = 1e-5,
) -> FitResult:
    """``fit_grid`` followed by automatic zooms onto the posterior's support.

    High signal-to-noise data give posteriors narrower than a grid cell of the
    full prior range.  While any 68% interval spans fewer than ``min_cells``
    cells, each axis is re-gridded (same number of nodes) over the range where
    its marginal exceeds ``support`` times its peak, padded by two cells.  All
    modes found on the coarser grid are kept; the priors are still uniform
    over the *original* limits (the evidence uses the original volume).  A mode
    narrower than one cell of the first grid can be missed: start finer if in doubt.
    """
    config = config or simulation.config
    inf0 = config.inference
    fixed_T = inf0.fixed_temperature_K is not None
    volume = (
        (inf0.log10_sigma0.maximum - inf0.log10_sigma0.minimum)
        * (inf0.log10_amax_mm.maximum - inf0.log10_amax_mm.minimum)
        * (1.0 if fixed_T else inf0.temperature_K.maximum - inf0.temperature_K.minimum)
    )
    free = [p for p in post.PARAMS if not (p == "temperature_K" and fixed_T)]
    result = fit_grid(simulation, config, beam_aware, opacity, label, prior_volume=volume)
    for k in range(max_refine):
        changes, need = {}, False
        for p in free:
            ax = result.axes[p]
            step = ax[1] - ax[0]
            lo68, _, hi68 = result.interval(p)
            need = need or (hi68 - lo68) < min_cells * step
            m = result.marginal_density(p)
            keep = np.where(m > support * m.max())[0]
            lo = ax[max(keep[0] - 2, 0)]
            hi = ax[min(keep[-1] + 2, ax.size - 1)]
            if (hi - lo) < 0.7 * (ax[-1] - ax[0]):
                changes[p] = replace_axis(getattr(result.config.inference, p), lo, hi)
        if not need or not changes:
            break
        cfg = result.config.with_inference(**changes)
        result = fit_grid(simulation, cfg, beam_aware, opacity, label, prior_volume=volume, cache=False)
        result = _with_refinements(result, k + 1)
    return result


def replace_axis(axis, lo, hi):
    from ..config import GridAxis

    return GridAxis(float(lo), float(hi), int(axis.n))


def _with_refinements(result: FitResult, n: int) -> FitResult:
    from dataclasses import replace

    return replace(result, refinements=n)
