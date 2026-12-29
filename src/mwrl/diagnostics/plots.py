"""Plotly figures shared by notebooks and the interactive app.

Colour rules: a band always keeps the same colour, a fit always keeps the
colour of its position in the comparison, the truth is always neutral ink.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..config import ALMA_BANDS_GHZ
from ..inference import posterior as post
from ..observation.beam import fwhm_to_sigma
from ..physics.gaussian_ring import intrinsic_intensity, optical_depth
from ..physics.opacity import OpacityTable

CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQUENTIAL = [
    [0.0, "#fcfcfb"],
    [0.15, "#cde2fb"],
    [0.4, "#86b6ef"],
    [0.65, "#3987e5"],
    [0.85, "#1c5cab"],
    [1.0, "#0d366b"],
]
INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e6e5e1"

LABELS = {
    "log10_sigma0": "log<sub>10</sub> Σ<sub>0</sub> [g cm<sup>−2</sup>]",
    "log10_amax_mm": "log<sub>10</sub> a<sub>max</sub> [mm]",
    "temperature_K": "T [K]",
}
SHORT = {"log10_sigma0": "log Σ0", "log10_amax_mm": "log amax", "temperature_K": "T"}

_BAND_ORDER = list(ALMA_BANDS_GHZ)
# fixed per band, chosen so the usual combinations (B3/B6/B7, B1/B3/B6) are well separated
_BAND_COLOR = {"B1": "#eda100", "B2": "#e87ba4", "B3": "#2a78d6", "B4": "#1baf7a", "B5": "#008300",
               "B6": "#eb6834", "B7": "#6250d6", "B8": "#e34948", "B9": "#e34948"}


def band_color(name: str, position: int = 0) -> str:
    """Stable colour per band name (ALMA bands by identity, custom ones by position)."""
    if name in _BAND_COLOR:
        return _BAND_COLOR[name]
    return CATEGORICAL[(len(_BAND_ORDER) + position) % len(CATEGORICAL)]


def fit_color(i: int) -> str:
    return CATEGORICAL[i % len(CATEGORICAL)]


def _style(fig, height, **kw):
    fig.update_layout(
        height=height,
        margin=dict(l=60, r=20, t=80, b=50),
        font=dict(size=13, color=INK),
        plot_bgcolor="#fcfcfb",
        paper_bgcolor="#fcfcfb",
        legend=dict(orientation="h", yanchor="bottom", y=1.1, x=0),
        **kw,
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, ticks="outside", tickcolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, ticks="outside", tickcolor=GRID)
    return fig


def _as_list(results):
    return list(results) if isinstance(results, (list, tuple)) else [results]


# ----------------------------------------------------------------------
# observations
# ----------------------------------------------------------------------
def plot_observations(simulation, kind: str = "observed", max_pix: int = 220) -> go.Figure:
    """Image of each band.  ``kind``: 'intrinsic' (Jy/sr), 'convolved' or 'observed' (mJy/beam)."""
    cube = {
        "intrinsic": simulation.intrinsic_images,
        "convolved": simulation.convolved_images,
        "observed": simulation.noisy_images,
    }[kind]
    cfg = simulation.config
    grid, src = cfg.image, cfg.source
    fwhm_max = max(b.beam_fwhm_arcsec for b in cfg.bands)
    half = min(grid.half_width_arcsec, src.radius_arcsec + 4 * src.width_sigma_arcsec + 1.5 * fwhm_max)
    x = (np.arange(grid.npix) - grid.npix // 2) * grid.pixel_scale_arcsec
    sel = np.where(np.abs(x) <= half)[0]
    step = max(1, int(np.ceil(sel.size / max_pix)))
    sel = sel[::step]
    n = len(cfg.bands)
    scale, unit = (1.0, "Jy/sr") if kind == "intrinsic" else (1e3, "mJy/beam")
    fig = make_subplots(
        rows=1,
        cols=n,
        subplot_titles=[f"{b.name} · {b.frequency_GHz:g} GHz" for b in cfg.bands],
        horizontal_spacing=0.06,
    )
    for i, b in enumerate(cfg.bands):
        img = cube[i][np.ix_(sel, sel)] * scale
        fig.add_trace(
            go.Heatmap(
                x=x[sel],
                y=x[sel],
                z=img,
                colorscale=SEQUENTIAL,
                zmin=min(0.0, float(img.min())),
                zmax=float(cube[i].max() * scale),
                showscale=False,
                hovertemplate="x %{x:.3f}″  y %{y:.3f}″<br>%{z:.4g} " + unit + "<extra>" + b.name + "</extra>",
            ),
            row=1,
            col=i + 1,
        )
        if kind != "intrinsic":
            rb = 0.5 * b.beam_fwhm_arcsec
            cx = -half + rb + 0.06 * half
            fig.add_shape(
                type="circle", x0=cx - rb, x1=cx + rb, y0=cx - rb, y1=cx + rb,
                line=dict(color=INK, width=1.5), fillcolor="rgba(255,255,255,0.6)",
                row=1, col=i + 1,
            )
        fig.update_xaxes(title_text="Δx [arcsec]", row=1, col=i + 1, constrain="domain")
        fig.update_yaxes(scaleanchor=f"x{i + 1 if i else ''}", row=1, col=i + 1)
    fig.update_yaxes(title_text="Δy [arcsec]", row=1, col=1)
    return _style(fig, 150 + int(700 / max(n, 2)), showlegend=False)


def plot_radial_profiles(simulation, results=None) -> go.Figure:
    """Per-band profiles: observed points (+-1 sigma thermal), intrinsic ring, best-fit models.

    One panel per band because the bands have very different flux scales.
    """
    cfg = simulation.config
    results = [] if results is None else _as_list(results)
    r = simulation.r_centers_arcsec
    sig = simulation.profile_sigma() * 1e3
    n = len(cfg.bands)
    opacity = OpacityTable.for_config(cfg.opacity)
    r_fine = np.linspace(simulation.r_edges_arcsec[0], simulation.r_edges_arcsec[-1], 400)
    fig = make_subplots(
        rows=1, cols=n, horizontal_spacing=0.07,
        subplot_titles=[f"{b.name} · beam {b.beam_fwhm_arcsec:g}″" for b in cfg.bands],
    )
    for i, b in enumerate(cfg.bands):
        first = i == 0
        fig.add_trace(
            go.Scatter(
                x=r_fine,
                y=intrinsic_intensity(r_fine * cfg.source.distance_pc, cfg.source, b.frequency_GHz, opacity,
                                      cfg.opacity.scattering)
                * simulation.beam_solid_angle_sr[i] * 1e3,
                mode="lines", line=dict(color=MUTED, width=1.5, dash="dot"),
                name="Intrinsic (no beam)", legendgroup="intr", showlegend=first,
                hovertemplate="r %{x:.3f}″<br>%{y:.4g} mJy/beam<extra>intrinsic</extra>",
            ), row=1, col=i + 1,
        )
        for k, res in enumerate(results):
            fig.add_trace(
                go.Scatter(
                    x=r, y=res.best_fit_profile[i] * 1e3, mode="lines",
                    line=dict(color=fit_color(k), width=2),
                    name=f"Best fit · {res.label}", legendgroup=f"fit{k}", showlegend=first,
                    hovertemplate="r %{x:.3f}″<br>%{y:.4g} mJy/beam<extra>" + res.label + "</extra>",
                ), row=1, col=i + 1,
            )
        fig.add_trace(
            go.Scatter(
                x=r, y=simulation.observed_profile[i] * 1e3, mode="markers",
                marker=dict(color=INK, size=8, line=dict(color="#fcfcfb", width=2)),
                error_y=dict(type="data", array=sig[i], color=INK, thickness=1.2, width=0),
                name="Observed", legendgroup="obs", showlegend=first,
                hovertemplate="r %{x:.3f}″<br>%{y:.4g} mJy/beam<extra>observed</extra>",
            ), row=1, col=i + 1,
        )
        fig.update_xaxes(title_text="Radius [arcsec]", row=1, col=i + 1)
    fig.update_yaxes(title_text="Intensity [mJy/beam]", row=1, col=1)
    return _style(fig, 380)


def plot_residuals(simulation, results) -> go.Figure:
    """(observed - best fit) / sigma_thermal for every band and fit."""
    cfg = simulation.config
    results = _as_list(results)
    r = simulation.r_centers_arcsec
    sig = simulation.profile_sigma()
    n = len(cfg.bands)
    fig = make_subplots(rows=1, cols=n, horizontal_spacing=0.07, shared_yaxes=True,
                        subplot_titles=[b.name for b in cfg.bands])
    for i in range(n):
        for k, res in enumerate(results):
            fig.add_trace(
                go.Scatter(
                    x=r, y=(simulation.observed_profile[i] - res.best_fit_profile[i]) / sig[i],
                    mode="lines+markers", line=dict(color=fit_color(k), width=2), marker=dict(size=8),
                    name=res.label, legendgroup=f"fit{k}", showlegend=i == 0,
                    hovertemplate="r %{x:.3f}″<br>%{y:.2f} σ<extra>" + res.label + "</extra>",
                ), row=1, col=i + 1,
            )
        fig.add_hline(y=0, line=dict(color=MUTED, width=1), row=1, col=i + 1)
        fig.update_xaxes(title_text="Radius [arcsec]", row=1, col=i + 1)
    fig.update_yaxes(title_text="Residual [σ thermal]", row=1, col=1)
    return _style(fig, 320)


def plot_optical_depth(simulation, opacity: OpacityTable | None = None) -> go.Figure:
    """True optical depth profile of each band: absorption (solid) and, if the
    ring scatters, absorption + effective scattering (dashed)."""
    cfg = simulation.config
    src = cfg.source
    opacity = opacity or OpacityTable.for_config(cfg.opacity)
    r_au = np.linspace(max(0, src.radius_au - 4 * src.width_sigma_au), src.radius_au + 4 * src.width_sigma_au, 300)
    fig = go.Figure()
    peak = simulation.peak_optical_depth.max()
    for i, b in enumerate(cfg.bands):
        tau = optical_depth(r_au, src, b.frequency_GHz, opacity)
        name = f"{b.name} (peak τ = {tau.max():.2g}"
        if cfg.opacity.scattering:
            total = tau / (1.0 - opacity.albedo_at(b.frequency_GHz, src.amax_mm))
            name += f", {total.max():.2g} with scattering"
        fig.add_trace(go.Scatter(
            x=r_au / src.distance_pc, y=tau, mode="lines", name=name + ")", legendgroup=b.name,
            line=dict(color=band_color(b.name, i), width=2),
            hovertemplate="r %{x:.3f}″<br>τ = %{y:.3g}<extra>" + b.name + "</extra>",
        ))
        if cfg.opacity.scattering:
            peak = max(peak, total.max())
            fig.add_trace(go.Scatter(
                x=r_au / src.distance_pc, y=total, mode="lines", legendgroup=b.name, showlegend=False,
                line=dict(color=band_color(b.name, i), width=1.5, dash="dash"),
                hovertemplate="r %{x:.3f}″<br>τ = %{y:.3g}<extra>" + b.name + " with scattering</extra>",
            ))
    fig.add_hline(y=1, line=dict(color=MUTED, width=1, dash="dash"), annotation_text="τ = 1",
                  annotation_font_color=MUTED)
    fig.update_xaxes(title_text="Radius [arcsec]")
    fig.update_yaxes(title_text="Optical depth τ<sub>ν</sub>", type="log", dtick=1,
                     range=[np.log10(1e-2), np.log10(max(3.0, 2 * peak))])
    return _style(fig, 360)


def plot_spectral_index(simulation, opacity: OpacityTable | None = None) -> go.Figure:
    """Spectral index between adjacent bands: observed profiles versus the intrinsic ring."""
    cfg = simulation.config
    src = cfg.source
    opacity = opacity or OpacityTable.for_config(cfg.opacity)
    order = np.argsort([b.frequency_GHz for b in cfg.bands])
    r = simulation.r_centers_arcsec
    r_fine = np.linspace(r[0], r[-1], 300)
    fig = go.Figure()
    for k, (i, j) in enumerate(zip(order[:-1], order[1:])):
        bi, bj = cfg.bands[i], cfg.bands[j]
        lognu = np.log(bj.frequency_GHz / bi.frequency_GHz)
        Ii = simulation.observed_profile[i] / simulation.beam_solid_angle_sr[i]
        Ij = simulation.observed_profile[j] / simulation.beam_solid_angle_sr[j]
        with np.errstate(invalid="ignore", divide="ignore"):
            alpha_obs = np.log(Ij / Ii) / lognu
        true = np.log(
            intrinsic_intensity(r_fine * src.distance_pc, src, bj.frequency_GHz, opacity, cfg.opacity.scattering)
            / intrinsic_intensity(r_fine * src.distance_pc, src, bi.frequency_GHz, opacity, cfg.opacity.scattering)
        ) / lognu
        name = f"{bi.name}–{bj.name}"
        color = CATEGORICAL[k % len(CATEGORICAL)]
        fig.add_trace(go.Scatter(x=r_fine, y=true, mode="lines", line=dict(color=color, width=1.5, dash="dot"),
                                 name=f"{name} intrinsic", hovertemplate="r %{x:.3f}″<br>α = %{y:.2f}<extra>" + name + " intrinsic</extra>"))
        fig.add_trace(go.Scatter(x=r, y=alpha_obs, mode="lines+markers", line=dict(color=color, width=2),
                                 marker=dict(size=8), name=f"{name} observed",
                                 hovertemplate="r %{x:.3f}″<br>α = %{y:.2f}<extra>" + name + " observed</extra>"))
    fig.update_xaxes(title_text="Radius [arcsec]")
    fig.update_yaxes(title_text="Spectral index α", range=[1.0, 4.5])
    return _style(fig, 360)


# ----------------------------------------------------------------------
# posteriors
# ----------------------------------------------------------------------
def _free_params(results):
    params = ["log10_sigma0", "log10_amax_mm"]
    if any(not r.temperature_fixed for r in results):
        params.append("temperature_K")
    return params


def _hpd_levels(density, mass, levels=(0.68, 0.95)):
    """Density thresholds enclosing the given posterior fractions."""
    order = np.argsort(density.ravel())[::-1]
    cum = np.cumsum(mass.ravel()[order]) / mass.sum()
    d_sorted = density.ravel()[order]
    return [float(d_sorted[min(np.searchsorted(cum, lv), d_sorted.size - 1)]) for lv in levels]


def _truth_lines(fig, results, params, row_of, col_of):
    truth = results[0].truth
    if truth is None:
        return
    line = dict(color=INK, width=1.2, dash="dash")
    for px in params:
        for py in params:
            r, c = row_of[py], col_of[px]
            if r < c:
                continue
            fig.add_vline(x=truth[px], line=line, row=r, col=c)
            if r > c:
                fig.add_hline(y=truth[py], line=line, row=r, col=c)


def plot_corner(results) -> go.Figure:
    """Corner plot: 1D marginal densities and 2D joint posteriors, truth dashed.

    One result: joint posteriors as heat maps.  Several results: 68% and 95%
    highest-density contours, one colour per fit.
    """
    results = _as_list(results)
    params = _free_params(results)
    n = len(params)
    idx = {p: k + 1 for k, p in enumerate(params)}
    fig = make_subplots(rows=n, cols=n, shared_xaxes=True, horizontal_spacing=0.04, vertical_spacing=0.04)
    single = len(results) == 1
    for k, res in enumerate(results):
        color = fit_color(k)
        for p in params:
            if p == "temperature_K" and res.temperature_fixed:
                fig.add_vline(x=float(res.axes[p][0]), line=dict(color=color, width=2), row=idx[p], col=idx[p])
                continue
            fig.add_trace(
                go.Scatter(
                    x=res.axes[p], y=res.marginal_density(p), mode="lines",
                    line=dict(color=color, width=2, shape="hvh"), fill="tozeroy" if single else None,
                    fillcolor="rgba(42,120,214,0.15)",
                    name=res.label, legendgroup=f"fit{k}", showlegend=(p == params[0]) and not single,
                    hovertemplate=SHORT[p] + " %{x:.3g}<br>density %{y:.3g}<extra>" + res.label + "</extra>",
                ), row=idx[p], col=idx[p],
            )
        for ix, px in enumerate(params):
            for py in params[ix + 1:]:
                if "temperature_K" in (px, py) and res.temperature_fixed:
                    continue
                mass = res.marginal2d(px, py)
                dens = mass / np.outer(post.cell_widths(res.axes[py]), post.cell_widths(res.axes[px]))
                if single:
                    fig.add_trace(
                        go.Heatmap(
                            x=res.axes[px], y=res.axes[py], z=dens, colorscale=SEQUENTIAL, showscale=False,
                            hovertemplate=SHORT[px] + " %{x:.3g}<br>" + SHORT[py] + " %{y:.3g}<br>density %{z:.3g}<extra></extra>",
                        ), row=idx[py], col=idx[px],
                    )
                else:
                    for lv, width in zip(_hpd_levels(dens, mass), (2.2, 1.0)):
                        fig.add_trace(
                            go.Contour(
                                x=res.axes[px], y=res.axes[py], z=dens, showscale=False,
                                contours=dict(start=lv, end=lv, size=1, coloring="lines"),
                                colorscale=[[0, color], [1, color]], line=dict(width=width),
                                legendgroup=f"fit{k}", showlegend=False, hoverinfo="skip",
                            ), row=idx[py], col=idx[px],
                        )
    _truth_lines(fig, results, params, idx, idx)
    for p in params:
        fig.update_xaxes(title_text=LABELS[p], row=n, col=idx[p])
        if idx[p] > 1:
            fig.update_yaxes(title_text=LABELS[p], row=idx[p], col=1)
        fig.update_yaxes(showticklabels=False, rangemode="tozero", row=idx[p], col=idx[p])
        lo = min(r.axes[p][0] for r in results if not (p == "temperature_K" and r.temperature_fixed))
        hi = max(r.axes[p][-1] for r in results if not (p == "temperature_K" and r.temperature_fixed))
        for row in range(idx[p], n + 1):
            fig.update_xaxes(range=[lo, hi], row=row, col=idx[p])
        for col in range(1, idx[p]):
            fig.update_yaxes(range=[lo, hi], row=idx[p], col=col)
    for r in range(1, n + 1):
        for c in range(1, n + 1):
            if c > r:
                fig.update_xaxes(visible=False, row=r, col=c)
                fig.update_yaxes(visible=False, row=r, col=c)
            elif c > 1 and r != c:
                fig.update_yaxes(showticklabels=False, row=r, col=c)
    return _style(fig, 230 * n + 90)


def compare_posteriors(results: Sequence, labels: Sequence[str] | None = None) -> go.Figure:
    """Overlay the 1D marginal densities of several fits, one panel per parameter."""
    results = _as_list(results)
    labels = list(labels) if labels is not None else [r.label for r in results]
    params = _free_params(results)
    fig = make_subplots(rows=1, cols=len(params), horizontal_spacing=0.06)
    for c, p in enumerate(params, start=1):
        for k, (res, lab) in enumerate(zip(results, labels)):
            if p == "temperature_K" and res.temperature_fixed:
                fig.add_vline(x=float(res.axes[p][0]), line=dict(color=fit_color(k), width=2), row=1, col=c)
                continue
            fig.add_trace(
                go.Scatter(
                    x=res.axes[p], y=res.marginal_density(p), mode="lines",
                    line=dict(color=fit_color(k), width=2, shape="hvh"),
                    name=lab, legendgroup=f"fit{k}", showlegend=c == 1,
                    hovertemplate=SHORT[p] + " %{x:.3g}<br>density %{y:.3g}<extra>" + lab + "</extra>",
                ), row=1, col=c,
            )
        if results[0].truth is not None:
            fig.add_vline(x=results[0].truth[p], line=dict(color=INK, width=1.2, dash="dash"), row=1, col=c)
        fig.update_xaxes(title_text=LABELS[p], row=1, col=c)
        fig.update_yaxes(rangemode="tozero", showticklabels=False, row=1, col=c)
    fig.update_yaxes(title_text="Posterior density", row=1, col=1)
    return _style(fig, 340)


def plot_recovery(results, truth=None) -> go.Figure:
    """Median with 68% (thick) and 95% (thin) credible intervals against the truth."""
    results = _as_list(results)
    params = _free_params(results)
    truth = truth or results[0].truth
    fig = make_subplots(rows=1, cols=len(params), horizontal_spacing=0.05, shared_yaxes=True)
    labels = [r.label for r in results]
    for c, p in enumerate(params, start=1):
        for k, res in enumerate(results):
            if p == "temperature_K" and res.temperature_fixed:
                fig.add_trace(go.Scatter(
                    x=[float(res.axes[p][0])], y=[labels[k]], mode="markers",
                    marker=dict(symbol="x", size=10, color=fit_color(k)), showlegend=False,
                    hovertemplate="fixed at %{x:.3g}<extra>" + labels[k] + "</extra>"), row=1, col=c)
                continue
            lo95, med, hi95 = res.interval(p, 0.95)
            lo68, _, hi68 = res.interval(p, 0.68)
            for (lo, hi), width in (((lo95, hi95), 2), ((lo68, hi68), 6)):
                fig.add_trace(go.Scatter(
                    x=[lo, hi], y=[labels[k]] * 2, mode="lines", line=dict(color=fit_color(k), width=width),
                    showlegend=False, hoverinfo="skip"), row=1, col=c)
            fig.add_trace(go.Scatter(
                x=[med], y=[labels[k]], mode="markers",
                marker=dict(size=11, color=fit_color(k), line=dict(color="#fcfcfb", width=2)), showlegend=False,
                hovertemplate=(f"median %{{x:.3g}}<br>68%: {lo68:.3g} – {hi68:.3g}<br>95%: {lo95:.3g} – {hi95:.3g}"
                               "<extra>" + labels[k] + "</extra>")), row=1, col=c)
        if truth is not None:
            fig.add_vline(x=truth[p], line=dict(color=INK, width=1.2, dash="dash"), row=1, col=c)
        fig.update_xaxes(title_text=LABELS[p], row=1, col=c)
    fig.update_yaxes(autorange="reversed", categoryorder="array", categoryarray=labels)
    return _style(fig, 150 + 46 * len(results), showlegend=False)


# ----------------------------------------------------------------------
# reliability maps
# ----------------------------------------------------------------------
DIVERGING = [[0.0, "#1c5cab"], [0.25, "#86b6ef"], [0.5, "#f0efec"], [0.75, "#ef9a9a"], [1.0, "#b42b2b"]]
PARAM_UNITS = {"log10_sigma0": "dex", "log10_amax_mm": "dex", "temperature_K": "K"}
PARAM_TITLES = {"log10_sigma0": "Σ₀", "log10_amax_mm": "a_max", "temperature_K": "T"}
_UNIT_INTERVAL = {"coverage68", "coverage95", "multimodal_fraction", "prob_near_truth", "failure_rate", "edge_fraction"}


def _coverage_scale(nominal):
    """Gray at the nominal coverage, red below (over-confident), blue above (under-confident)."""
    return [[0.0, "#b42b2b"], [nominal / 2, "#ef9a9a"], [nominal, "#f0efec"],
            [(1 + nominal) / 2, "#86b6ef"], [1.0, "#1c5cab"]]


def _tick_text(values):
    return [f"{v:.3g}" for v in values]


def plot_reliability_map(survey_result, metric: str = "bias", parameters=None, fits=None) -> go.Figure:
    """Heat maps of one recovery metric over the survey grid.

    Rows: fitted parameter (each with its own colour scale).  Columns: fit
    (beam aware / beam ignored), sharing the row's colour scale so they can be
    compared directly.
    """
    from ..experiments.survey import FIT_LABELS, METRICS, SURVEY_PARAMETERS

    ds, sv = survey_result.data, survey_result.survey
    fits = list(fits or sv.fits)
    parameters = [p for p in (parameters or post.PARAMS) if np.isfinite(ds[metric].sel(parameter=p).values).any()]
    xv, yv = list(sv.x.values), list(sv.y.values)
    n_r, n_c = len(parameters), len(fits)
    fig = make_subplots(
        rows=n_r, cols=n_c, shared_xaxes=True, shared_yaxes=True,
        horizontal_spacing=0.03, vertical_spacing=0.08 if n_r > 1 else 0.0,
        subplot_titles=[f"{PARAM_TITLES[p]} · {FIT_LABELS[f]}" for p in parameters for f in fits],
    )
    annotate = len(xv) * len(yv) <= 150
    layout = {}
    for ir, p in enumerate(parameters):
        z_all = ds[metric].sel(parameter=p, fit=fits).values
        unit = "" if metric in _UNIT_INTERVAL else PARAM_UNITS[p]
        if metric == "bias":
            lim = float(np.nanmax(np.abs(z_all))) or 1.0
            axis = dict(colorscale=DIVERGING, cmin=-lim, cmax=lim)
        elif metric in ("coverage68", "coverage95"):
            axis = dict(colorscale=_coverage_scale(0.68 if metric == "coverage68" else 0.95), cmin=0.0, cmax=1.0)
        elif metric in _UNIT_INTERVAL:
            axis = dict(colorscale=SEQUENTIAL, cmin=0.0, cmax=1.0)
        else:
            axis = dict(colorscale=SEQUENTIAL, cmin=0.0, cmax=float(np.nanmax(z_all)) or 1.0)
        key = "coloraxis" + ("" if ir == 0 else str(ir + 1))
        layout[key] = dict(
            **axis,
            colorbar=dict(len=0.9 / n_r, y=1 - (ir + 0.5) / n_r, yanchor="middle", thickness=12,
                          title=dict(text=unit, side="right")),
        )
        for ic, f in enumerate(fits):
            z = ds[metric].sel(parameter=p, fit=f).values
            fig.add_trace(
                go.Heatmap(
                    x=list(range(len(xv))), y=list(range(len(yv))), z=z, coloraxis=key,
                    xgap=2, ygap=2,
                    texttemplate="%{z:.2f}" if annotate else None, textfont=dict(size=10),
                    customdata=np.dstack(np.meshgrid(xv, yv)),
                    hovertemplate=(f"{SURVEY_PARAMETERS[sv.x.parameter]}: %{{customdata[0]:.3g}}<br>"
                                   f"{SURVEY_PARAMETERS[sv.y.parameter]}: %{{customdata[1]:.3g}}<br>"
                                   f"{metric}: %{{z:.3g}} {unit}<extra>{PARAM_TITLES[p]} · {FIT_LABELS[f]}</extra>"),
                ), row=ir + 1, col=ic + 1,
            )
    step_x = max(1, len(xv) // 8)
    step_y = max(1, len(yv) // 10)
    fig.update_xaxes(tickmode="array", tickvals=list(range(0, len(xv), step_x)), ticktext=_tick_text(xv[::step_x]),
                     showgrid=False)
    fig.update_yaxes(tickmode="array", tickvals=list(range(0, len(yv), step_y)), ticktext=_tick_text(yv[::step_y]),
                     showgrid=False)
    for ic in range(n_c):
        fig.update_xaxes(title_text=SURVEY_PARAMETERS[sv.x.parameter], row=n_r, col=ic + 1)
    for ir in range(n_r):
        fig.update_yaxes(title_text=SURVEY_PARAMETERS[sv.y.parameter], row=ir + 1, col=1)
    fig = _style(fig, 120 + 300 * n_r, showlegend=False)
    fig.update_xaxes(gridcolor="rgba(0,0,0,0)")
    fig.update_layout(title=dict(text=METRICS[metric], font=dict(size=14)), margin=dict(t=90, r=90), **layout)
    return fig
