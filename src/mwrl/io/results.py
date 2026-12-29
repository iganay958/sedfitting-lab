"""Self-contained, reproducible run directories.

    results/<name>/
        config.yaml            complete experiment configuration
        provenance.json        versions, hashes, seed
        synthetic_images.fits  INTRINSIC [Jy/sr], CONVOLVED and OBSERVED [Jy/beam] cubes
        profiles.nc            observed / noise-free / intrinsic profiles + covariance
        posterior_<k>.nc       one file per fit (probability mass + log-likelihood)
        summary.json           estimates, intervals, modes, recovery diagnostics
        figures/*.html         interactive figures
"""
from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import numpy as np
import yaml

from ..config import ExperimentConfig
from ..physics.opacity import OpacityTable

if TYPE_CHECKING:  # imported where they are used: slow to load, and absent at first in the browser version
    import xarray as xr
    from astropy.io import fits


def _provenance(config: ExperimentConfig) -> dict:
    import astropy
    import scipy
    import xarray as xr

    from .. import __version__

    table, fit_table = OpacityTable.for_config(config.opacity), OpacityTable.for_config(config.fit_opacity)
    return {
        "mwrl_version": __version__,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config_sha256": config.config_hash(),
        "opacity_table": table.path,
        "opacity_table_sha256": table.sha256,
        "opacity_metadata": {k: v for k, v in table.metadata.items()},
        "fit_opacity_table": fit_table.path,
        "fit_opacity_table_sha256": fit_table.sha256,
        "fit_opacity_metadata": {k: v for k, v in fit_table.metadata.items()},
        "seed": int(config.seed),
        "python": platform.python_version(),
        "dependencies": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "astropy": astropy.__version__,
            "xarray": xr.__version__,
        },
    }


def profiles_dataset(simulation) -> xr.Dataset:
    import xarray as xr

    names = simulation.band_names
    n_r = simulation.r_centers_arcsec.size
    cov = np.zeros((len(names) * n_r,) * 2)
    for i, c in enumerate(simulation.thermal_covariance):
        cov[i * n_r:(i + 1) * n_r, i * n_r:(i + 1) * n_r] = c
    return xr.Dataset(
        {
            "observed_profile": (("band", "radius"), simulation.observed_profile, {"units": "Jy/beam"}),
            "noisefree_profile": (("band", "radius"), simulation.noisefree_profile, {"units": "Jy/beam"}),
            "intrinsic_profile": (("band", "radius"), simulation.intrinsic_profile, {"units": "Jy/sr"}),
            "profile_covariance": (("sample", "sample_2"), cov, {
                "units": "(Jy/beam)^2", "ordering": "sample = band_index * n_radius + radius_index"}),
            "beam_solid_angle": (("band",), simulation.beam_solid_angle_sr, {"units": "sr"}),
            "frequency": (("band",), [b.frequency_GHz for b in simulation.config.bands], {"units": "GHz"}),
            "peak_optical_depth": (("band",), simulation.peak_optical_depth),
            "applied_gain": (("band",), simulation.applied_gain),
        },
        coords={"band": names, "radius": ("radius", simulation.r_centers_arcsec, {"units": "arcsec"})},
    )


def posterior_dataset(result) -> xr.Dataset:
    import xarray as xr

    dims = ("log10_sigma0", "log10_amax_mm", "temperature_K")
    return xr.Dataset(
        {
            "posterior": (dims, result.posterior, {"long_name": "posterior probability mass per grid node (sums to 1)"}),
            "log_likelihood": (dims, result.log_likelihood),
            "best_fit_profile": (("band", "radius"), result.best_fit_profile, {"units": "Jy/beam"}),
        },
        coords={**{d: result.axes[d] for d in dims}, "band": [b.name for b in result.config.bands]},
        attrs={
            "label": result.label,
            "beam_aware": int(result.beam_aware),
            "temperature_fixed": int(result.temperature_fixed),
            "chi2_best": result.chi2_best,
            "n_data": result.n_data,
            "log_evidence": result.log_evidence,
        },
    )


def _images_hdul(simulation) -> fits.HDUList:
    from astropy.io import fits

    cfg = simulation.config
    g = cfg.image
    hdus = [fits.PrimaryHDU()]
    for name, cube, unit in (
        ("INTRINSIC", simulation.intrinsic_images, "Jy/sr"),
        ("CONVOLVED", simulation.convolved_images, "Jy/beam"),
        ("OBSERVED", simulation.noisy_images, "Jy/beam"),
    ):
        h = fits.ImageHDU(cube.astype(np.float32), name=name)
        h.header["BUNIT"] = unit
        for ax in (1, 2):
            h.header[f"CTYPE{ax}"] = "OFFSET"
            h.header[f"CUNIT{ax}"] = "arcsec"
            h.header[f"CDELT{ax}"] = g.pixel_scale_arcsec
            h.header[f"CRPIX{ax}"] = g.npix // 2 + 1
            h.header[f"CRVAL{ax}"] = 0.0
        h.header["CTYPE3"] = "BAND"
        for i, b in enumerate(cfg.bands):
            h.header[f"BAND{i}"] = b.name
            h.header[f"FREQ{i}"] = (b.frequency_GHz, "GHz")
            h.header[f"BMAJ{i}"] = (b.beam_fwhm_arcsec, "arcsec, circular FWHM")
        hdus.append(h)
    return fits.HDUList(hdus)


def save_run(path, simulation, results=None, figures: bool = True) -> Path:
    """Write a complete run directory; returns its path."""
    results = [] if results is None else (list(results) if isinstance(results, (list, tuple)) else [results])
    out = Path(path)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    cfg = simulation.config
    (out / "config.yaml").write_text(cfg.to_yaml())
    (out / "provenance.json").write_text(json.dumps(_provenance(cfg), indent=2, default=str))
    _images_hdul(simulation).writeto(out / "synthetic_images.fits", overwrite=True)
    profiles_dataset(simulation).to_netcdf(out / "profiles.nc")
    summary = {"experiment": cfg.name, "fits": []}
    for k, res in enumerate(results):
        posterior_dataset(res).to_netcdf(out / f"posterior_{k}.nc")
        s = res.summary()
        s["posterior_file"] = f"posterior_{k}.nc"
        s["inference"] = res.config.to_dict()["inference"]
        summary["fits"].append(s)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    if figures:
        from ..diagnostics import plots

        plots.plot_observations(simulation).write_html(out / "figures" / "observation_comparison.html")
        plots.plot_radial_profiles(simulation, results).write_html(out / "figures" / "radial_profiles.html")
        for k, res in enumerate(results):
            plots.plot_corner(res).write_html(out / "figures" / f"posterior_corner_{k}.html")
        if len(results) > 1:
            plots.compare_posteriors(results).write_html(out / "figures" / "posterior_comparison.html")
    return out


def load_run(path) -> dict:
    """Load a run directory written by :func:`save_run`."""
    import xarray as xr

    p = Path(path)
    config = ExperimentConfig.from_dict(yaml.safe_load((p / "config.yaml").read_text()))
    return {
        "config": config,
        "provenance": json.loads((p / "provenance.json").read_text()),
        "summary": json.loads((p / "summary.json").read_text()),
        "profiles": xr.load_dataset(p / "profiles.nc"),
        "posteriors": [xr.load_dataset(f) for f in sorted(p.glob("posterior_*.nc"))],
    }
