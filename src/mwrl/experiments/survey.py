"""Parameter surveys: where in parameter space does the fit recover the truth?

A survey scans two quantities (for example true Sigma0 and true amax) over a
grid.  For every cell it generates one or more synthetic data sets (noise and
calibration realizations), fits each of them, and summarizes the recovery with
several complementary metrics.  There is deliberately no single
"reliability score": a fit can be unbiased but wide, or narrow but wrong.
"""
from __future__ import annotations

import warnings
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional, Sequence, Tuple

import numpy as np
import yaml

from ..config import ExperimentConfig
from ..inference import posterior as post
from ..inference.grid import fit_grid, fit_grid_adaptive
from ..observation.fast import simulate_profiles
from ..physics.opacity import OpacityTable

if TYPE_CHECKING:  # imported where it is used: slow to load, and absent at first in the browser version
    import xarray as xr

SURVEY_PARAMETERS = {
    "sigma0_g_cm2": "True Σ₀ [g cm⁻²]",
    "amax_mm": "True a_max [mm]",
    "temperature_K": "True T [K]",
    "width_sigma_au": "Ring width σ [au]",
    "beam_fwhm_arcsec": "Beam FWHM, all bands [″]",
    "rms_scale": "Noise level (× configured RMS)",
    "calibration_fraction": "Flux calibration error, all bands",
}

METRICS = {
    "bias": "Bias (mean of posterior median − truth)",
    "abs_error": "Typical error (median |posterior median − truth|)",
    "width68": "Posterior width (mean 68 % interval width)",
    "coverage68": "Coverage of 68 % intervals (fraction containing the truth)",
    "coverage95": "Coverage of 95 % intervals (fraction containing the truth)",
    "multimodal_fraction": "Fraction of fits with more than one posterior mode",
    "prob_near_truth": "Posterior probability near the truth (±0.3 dex; ±20 % for T)",
    "failure_rate": "Failure rate (median off by > 0.3 dex; > 20 % for T)",
    "edge_fraction": "Fraction of fits running into a prior limit",
}

FITS = ("beam_aware", "beam_ignored")
FIT_LABELS = {"beam_aware": "Beam aware", "beam_ignored": "Beam ignored"}


@dataclass(frozen=True)
class SurveyAxis:
    parameter: str
    values: Tuple[float, ...]
    scale: str = "log"  # only used for display

    def __post_init__(self):
        if self.parameter not in SURVEY_PARAMETERS:
            raise ValueError(f"unknown survey parameter {self.parameter!r}; choose from {list(SURVEY_PARAMETERS)}")
        object.__setattr__(self, "values", tuple(float(v) for v in self.values))
        if len(self.values) < 1:
            raise ValueError("a survey axis needs at least one value")

    @classmethod
    def log(cls, parameter, minimum, maximum, n):
        return cls(parameter, tuple(np.geomspace(minimum, maximum, int(n))), "log")

    @classmethod
    def linear(cls, parameter, minimum, maximum, n):
        return cls(parameter, tuple(np.linspace(minimum, maximum, int(n))), "linear")

    def to_dict(self):
        return {"parameter": self.parameter, "values": list(self.values), "scale": self.scale}

    @classmethod
    def from_dict(cls, d):
        if "values" in d:
            return cls(d["parameter"], tuple(d["values"]), d.get("scale", "log"))
        make = cls.log if d.get("scale", "log") == "log" else cls.linear
        return make(d["parameter"], d["min"], d["max"], d["n"])


@dataclass(frozen=True)
class SurveyConfig:
    x: SurveyAxis
    y: SurveyAxis
    n_realizations: int = 1
    inject_noise: bool = False
    inject_calibration_error: bool = False
    fits: Tuple[str, ...] = FITS
    adaptive: bool = True  # zoom the grid onto narrow posteriors
    failure_dex: float = 0.3
    failure_fraction_T: float = 0.2

    def __post_init__(self):
        object.__setattr__(self, "fits", tuple(self.fits))
        if self.x.parameter == self.y.parameter:
            raise ValueError("the two survey axes must scan different quantities")
        if not set(self.fits) <= set(FITS) or not self.fits:
            raise ValueError(f"fits must be chosen from {FITS}")
        if self.n_realizations < 1:
            raise ValueError("n_realizations must be >= 1")

    @property
    def stochastic(self) -> bool:
        return self.inject_noise or self.inject_calibration_error

    @property
    def realizations(self) -> int:
        """Identical noise-free data sets are not repeated."""
        return int(self.n_realizations) if self.stochastic else 1

    def to_dict(self):
        return {
            "x": self.x.to_dict(), "y": self.y.to_dict(),
            "n_realizations": int(self.n_realizations),
            "inject_noise": self.inject_noise,
            "inject_calibration_error": self.inject_calibration_error,
            "fits": list(self.fits), "adaptive": self.adaptive,
            "failure_dex": self.failure_dex, "failure_fraction_T": self.failure_fraction_T,
        }

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        return cls(x=SurveyAxis.from_dict(d.pop("x")), y=SurveyAxis.from_dict(d.pop("y")), **d)


def apply_parameter(config: ExperimentConfig, parameter: str, value: float) -> ExperimentConfig:
    """Return ``config`` with one surveyed quantity set to ``value``."""
    if parameter in ("sigma0_g_cm2", "amax_mm", "temperature_K", "width_sigma_au"):
        return replace(config, source=replace(config.source, **{parameter: float(value)}))
    if parameter == "beam_fwhm_arcsec":
        return replace(config, bands=tuple(replace(b, beam_fwhm_arcsec=float(value)) for b in config.bands))
    if parameter == "rms_scale":
        return replace(config, bands=tuple(
            replace(b, rms_mJy_per_beam=b.rms_mJy_per_beam * float(value)) for b in config.bands))
    if parameter == "calibration_fraction":
        return replace(config, bands=tuple(replace(b, calibration_fraction=float(value)) for b in config.bands))
    raise ValueError(f"unknown survey parameter {parameter!r}")


_RAW = ("median", "p16", "p84", "p025", "p975", "n_modes", "prob_near_truth", "at_edge", "truth")


def _run_cell(base: ExperimentConfig, survey: SurveyConfig, ix: int, iy: int):
    """All realizations and fits of one survey cell.  Returns (raw, chi2, tau, error)."""
    n_fit, n_real = len(survey.fits), survey.realizations
    raw = np.full((len(_RAW), n_fit, 3, n_real), np.nan)
    chi2 = np.full((n_fit, n_real), np.nan)
    tau = np.full(len(base.bands), np.nan)
    try:
        cfg = apply_parameter(base, survey.x.parameter, survey.x.values[ix])
        cfg = apply_parameter(cfg, survey.y.parameter, survey.y.values[iy])
        cfg = replace(cfg, inject_noise=survey.inject_noise,
                      inject_calibration_error=survey.inject_calibration_error)
        opacity = OpacityTable.for_config(cfg.opacity)
        fit_opacity = OpacityTable.for_config(cfg.fit_opacity)
        fit = fit_grid_adaptive if survey.adaptive else fit_grid
        fixed_T = cfg.inference.fixed_temperature_K is not None
        for k in range(n_real):
            rng = np.random.default_rng([int(base.seed), iy, ix, k])
            data = simulate_profiles(cfg, opacity, rng)
            tau = data.peak_optical_depth
            for f, name in enumerate(survey.fits):
                res = fit(data, cfg, beam_aware=(name == "beam_aware"), opacity=fit_opacity)
                chi2[f, k] = res.reduced_chi2
                for ip, p in enumerate(post.PARAMS):
                    truth = res.truth[p]
                    raw[_RAW.index("truth"), f, ip, k] = truth
                    if p == "temperature_K" and fixed_T:
                        continue
                    ax, m = res.axes[p], res.marginal(p)
                    q = post.quantiles(ax, m, [0.025, 0.16, 0.5, 0.84, 0.975])
                    half = survey.failure_dex if p.startswith("log10") else survey.failure_fraction_T * truth
                    dens = m / post.cell_widths(ax)
                    raw[:8, f, ip, k] = (
                        q[2], q[1], q[3], q[0], q[4], len(post.find_modes(ax, m)),
                        post.mass_near(ax, m, truth, half),
                        float(max(dens[0], dens[-1]) > 0.1 * dens.max()),
                    )
        return raw, chi2, tau, ""
    except (ValueError, np.linalg.LinAlgError) as err:
        return raw, chi2, tau, str(err)


def _run_cell_star(args):
    return _run_cell(*args)


@dataclass
class SurveyResult:
    base: ExperimentConfig
    survey: SurveyConfig
    data: xr.Dataset  # metrics (fit, parameter, y, x) and raw per-realization values

    def metric(self, name: str, fit: str, parameter: str) -> np.ndarray:
        return self.data[name].sel(fit=fit, parameter=parameter).values

    @property
    def errors(self):
        e = self.data["error"].values
        return sorted({str(v) for v in e.ravel() if str(v)})

    def to_frame(self):
        """Long table: one row per (fit, parameter, y, x) with every metric."""
        return self.data[list(METRICS) + ["truth"]].to_dataframe().reset_index()

    def save(self, path) -> Path:
        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)
        (out / "survey.yaml").write_text(
            yaml.safe_dump({**self.base.to_dict(), "survey": self.survey.to_dict()}, sort_keys=False))
        self.data.to_netcdf(out / "survey.nc")
        self.to_frame().to_csv(out / "survey_metrics.csv", index=False)
        return out


def load_survey_config(path):
    """Read a YAML file holding an experiment configuration plus a ``survey:`` block."""
    d = yaml.safe_load(Path(path).read_text())
    survey = SurveyConfig.from_dict(d.pop("survey"))
    return ExperimentConfig.from_dict(d), survey


def run_survey(
    base: ExperimentConfig,
    survey: SurveyConfig,
    progress: Optional[Callable[[int, int], None]] = None,
    n_workers: int = 1,
) -> SurveyResult:
    """Run every cell of the survey and compute the reliability metrics.

    The true ring of each cell is ``base`` with the two surveyed quantities
    replaced; everything else (bands, priors, fitting assumptions) is fixed.
    Cells whose setup is invalid (for example an under-sampled beam) are NaN
    and their message is stored in ``data['error']``.
    """
    import xarray as xr  # before the long computation, so that a missing package fails at once

    nx, ny = len(survey.x.values), len(survey.y.values)
    cells = [(base, survey, ix, iy) for iy in range(ny) for ix in range(nx)]
    n_fit, n_real = len(survey.fits), survey.realizations
    raw = np.full((len(_RAW), n_fit, 3, ny, nx, n_real), np.nan)
    chi2 = np.full((n_fit, ny, nx, n_real), np.nan)
    tau = np.full((len(base.bands), ny, nx), np.nan)
    errors = np.full((ny, nx), "", dtype=object)

    def store(i, out):
        _, _, ix, iy = cells[i]
        raw[:, :, :, iy, ix, :], chi2[:, iy, ix, :], tau[:, iy, ix], errors[iy, ix] = out
        if progress:
            progress(i + 1, len(cells))

    done = 0
    if n_workers > 1:
        try:
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                for i, out in enumerate(pool.map(_run_cell_star, cells, chunksize=1)):
                    store(i, out)
                    done = i + 1
        except BrokenProcessPool:
            # worker processes cannot start in some hosts (e.g. inside a GUI server):
            # finish the remaining cells in this process; results are identical
            warnings.warn("parallel workers failed; continuing the survey in a single process")
    for i in range(done, len(cells)):
        store(i, _run_cell(*cells[i]))

    r = {name: raw[i] for i, name in enumerate(_RAW)}
    truth = r["truth"]
    err = r["median"] - truth
    scale = np.where(np.arange(3)[None, :, None, None, None] == 2,
                     survey.failure_fraction_T * truth, survey.failure_dex)
    valid = np.isfinite(r["median"])
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)

        def frac(cond):
            return np.where(valid.any(-1), np.nanmean(np.where(valid, cond, np.nan), axis=-1), np.nan)

        metrics = {
            "bias": np.nanmean(err, axis=-1),
            "abs_error": np.nanmedian(np.abs(err), axis=-1),
            "width68": np.nanmean(r["p84"] - r["p16"], axis=-1),
            "coverage68": frac((r["p16"] <= truth) & (truth <= r["p84"])),
            "coverage95": frac((r["p025"] <= truth) & (truth <= r["p975"])),
            "multimodal_fraction": frac(r["n_modes"] > 1),
            "prob_near_truth": np.nanmean(r["prob_near_truth"], axis=-1),
            "failure_rate": frac(np.abs(err) > scale),
            "edge_fraction": frac(r["at_edge"] > 0),
        }
        chi2_mean = np.nanmean(chi2, axis=-1)
    dims = ("fit", "parameter", "y", "x")
    ds = xr.Dataset(
        {
            **{k: (dims, v, {"long_name": METRICS[k]}) for k, v in metrics.items()},
            "truth": (dims, truth[..., 0]),
            "median": (dims + ("realization",), r["median"]),
            "p16": (dims + ("realization",), r["p16"]),
            "p84": (dims + ("realization",), r["p84"]),
            "n_modes": (dims + ("realization",), r["n_modes"]),
            "reduced_chi2": (("fit", "y", "x"), chi2_mean),
            "peak_optical_depth": (("band", "y", "x"), tau),
            "error": (("y", "x"), errors.astype(str)),
        },
        coords={
            "fit": list(survey.fits),
            "parameter": list(post.PARAMS),
            "x": ("x", list(survey.x.values), {"parameter": survey.x.parameter}),
            "y": ("y", list(survey.y.values), {"parameter": survey.y.parameter}),
            "band": [b.name for b in base.bands],
        },
        attrs={"n_realizations": n_real, "x_parameter": survey.x.parameter, "y_parameter": survey.y.parameter},
    )
    return SurveyResult(base=base, survey=survey, data=ds)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``mwrl-survey config.yaml -o results/name -j 4``: run a survey without the app."""
    import argparse
    import sys
    import time

    ap = argparse.ArgumentParser(description="Run an MWRL parameter survey from a YAML file.")
    ap.add_argument("config", help="experiment YAML with a 'survey:' block")
    ap.add_argument("-o", "--output", help="output directory (default: results/<experiment name>_survey)")
    ap.add_argument("-j", "--workers", type=int, default=1, help="parallel worker processes")
    args = ap.parse_args(argv)
    base, survey = load_survey_config(args.config)
    out = Path(args.output or Path("results") / f"{base.name}_survey")
    t0 = time.time()

    def progress(done, total):
        sys.stderr.write(f"\rcell {done}/{total}  ({time.time() - t0:.0f} s)")
        sys.stderr.flush()

    result = run_survey(base, survey, progress=progress, n_workers=args.workers)
    sys.stderr.write("\n")
    result.save(out)
    from ..diagnostics.plots import plot_reliability_map

    for metric in METRICS:
        plot_reliability_map(result, metric).write_html(out / f"map_{metric}.html")
    for e in result.errors:
        print("skipped cells:", e)
    print(f"saved survey to {out}")
    return 0
