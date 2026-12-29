"""Immutable experiment configuration objects and YAML round-tripping.

All quantities carry their unit in the attribute name.  A complete
:class:`ExperimentConfig` fully describes one experiment (true source,
observation setup, radial extraction and inference assumptions).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import yaml

from .physics.opacity import dust_model

# Representative ALMA band centre frequencies [GHz] offered as defaults.
ALMA_BANDS_GHZ = {
    "B1": 40.0,
    "B2": 80.0,
    "B3": 100.0,
    "B4": 145.0,
    "B5": 200.0,
    "B6": 230.0,
    "B7": 345.0,
    "B8": 460.0,
    "B9": 690.0,
}


def _positive(name: str, value: float) -> None:
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite, got {value!r}")


@dataclass(frozen=True)
class RingModel:
    """True source: one face-on Gaussian dust ring with uniform amax and T."""

    sigma0_g_cm2: float
    amax_mm: float
    temperature_K: float
    radius_au: float = 40.0
    width_sigma_au: float = 5.0  # Gaussian standard deviation, not FWHM
    distance_pc: float = 140.0

    def __post_init__(self):
        for name in (
            "sigma0_g_cm2",
            "amax_mm",
            "temperature_K",
            "radius_au",
            "width_sigma_au",
            "distance_pc",
        ):
            _positive(name, getattr(self, name))

    @property
    def radius_arcsec(self) -> float:
        return self.radius_au / self.distance_pc

    @property
    def width_sigma_arcsec(self) -> float:
        return self.width_sigma_au / self.distance_pc


@dataclass(frozen=True)
class ObservationBand:
    name: str
    frequency_GHz: float
    beam_fwhm_arcsec: float
    rms_mJy_per_beam: float
    calibration_fraction: float = 0.0  # 1-sigma fractional flux-scale error

    def __post_init__(self):
        _positive("frequency_GHz", self.frequency_GHz)
        _positive("beam_fwhm_arcsec", self.beam_fwhm_arcsec)
        _positive("rms_mJy_per_beam", self.rms_mJy_per_beam)
        if not (0.0 <= self.calibration_fraction < 1.0):
            raise ValueError("calibration_fraction must lie in [0, 1)")

    @property
    def rms_Jy_per_beam(self) -> float:
        return self.rms_mJy_per_beam * 1e-3


@dataclass(frozen=True)
class ImageGrid:
    npix: int = 512
    pixel_scale_arcsec: float = 0.002

    def __post_init__(self):
        if int(self.npix) != self.npix or self.npix < 16:
            raise ValueError("npix must be an integer >= 16")
        _positive("pixel_scale_arcsec", self.pixel_scale_arcsec)

    @property
    def half_width_arcsec(self) -> float:
        return 0.5 * self.npix * self.pixel_scale_arcsec


@dataclass(frozen=True)
class OpacityConfig:
    model_name: str = "dsharp"  # name or ID in mwrl.DUST_MODELS; a free label if table_path is set
    table_path: Optional[str] = None  # None -> table bundled for model_name
    size_distribution_index: float = 3.5
    scattering: bool = False

    def __post_init__(self):
        if self.table_path is None:
            object.__setattr__(self, "model_name", dust_model(self.model_name).name)


@dataclass(frozen=True)
class Extraction:
    """Azimuthally averaged annuli shared by all bands."""

    r_min_arcsec: float = 0.16
    r_max_arcsec: float = 0.42
    dr_arcsec: float = 0.02

    def __post_init__(self):
        _positive("dr_arcsec", self.dr_arcsec)
        if self.r_min_arcsec < 0 or self.r_max_arcsec <= self.r_min_arcsec:
            raise ValueError("need 0 <= r_min_arcsec < r_max_arcsec")
        if self.n_bins < 1:
            raise ValueError("extraction range is narrower than one radial bin")

    @property
    def n_bins(self) -> int:
        return int(np.floor((self.r_max_arcsec - self.r_min_arcsec) / self.dr_arcsec + 1e-9))

    @property
    def edges_arcsec(self) -> np.ndarray:
        return self.r_min_arcsec + self.dr_arcsec * np.arange(self.n_bins + 1)

    @property
    def centers_arcsec(self) -> np.ndarray:
        e = self.edges_arcsec
        return 0.5 * (e[:-1] + e[1:])


@dataclass(frozen=True)
class GridAxis:
    minimum: float
    maximum: float
    n: int

    def __post_init__(self):
        if int(self.n) != self.n or self.n < 2:
            raise ValueError("a grid axis needs at least two points")
        if not self.maximum > self.minimum:
            raise ValueError("grid axis must be increasing (maximum > minimum)")

    @property
    def values(self) -> np.ndarray:
        return np.linspace(self.minimum, self.maximum, int(self.n))


@dataclass(frozen=True)
class InferenceConfig:
    log10_sigma0: GridAxis = GridAxis(-3.0, 1.0, 81)
    log10_amax_mm: GridAxis = GridAxis(-2.0, 1.0, 91)
    temperature_K: GridAxis = GridAxis(5.0, 80.0, 76)
    beam_aware: bool = True
    # If set, T is not fitted: the model uses this value (which may be wrong
    # on purpose, to study the bias from a mis-assumed temperature).
    fixed_temperature_K: Optional[float] = None
    # "gaussian_covariance": beam-correlated annuli; "independent": diagonal only.
    likelihood: str = "gaussian_covariance"
    include_calibration: bool = True
    # Dust assumed in the fit; None -> the same as the true source.
    opacity_model: Optional[str] = None
    opacity_table: Optional[str] = None
    scattering: Optional[bool] = None

    def __post_init__(self):
        if self.opacity_model is not None and self.opacity_table is None:
            object.__setattr__(self, "opacity_model", dust_model(self.opacity_model).name)
        if self.likelihood not in ("gaussian_covariance", "independent"):
            raise ValueError("likelihood must be 'gaussian_covariance' or 'independent'")
        if self.fixed_temperature_K is not None:
            _positive("fixed_temperature_K", self.fixed_temperature_K)
        if self.temperature_K.minimum <= 0:
            raise ValueError("temperature grid must be strictly positive")


@dataclass(frozen=True)
class ExperimentConfig:
    source: RingModel
    bands: Tuple[ObservationBand, ...]
    name: str = "experiment"
    seed: int = 20261112
    opacity: OpacityConfig = OpacityConfig()
    image: ImageGrid = ImageGrid()
    inject_noise: bool = False
    inject_calibration_error: bool = False
    extraction: Extraction = Extraction()
    inference: InferenceConfig = InferenceConfig()

    def __post_init__(self):
        object.__setattr__(self, "bands", tuple(self.bands))
        if len(self.bands) == 0:
            raise ValueError("at least one observing band is required")
        names = [b.name for b in self.bands]
        if len(set(names)) != len(names):
            raise ValueError("band names must be unique")
        self.validate()

    # ------------------------------------------------------------------
    def validate(self) -> None:
        """Cross-checks between source, image, beams and extraction."""
        pix = self.image.pixel_scale_arcsec
        half = self.image.half_width_arcsec
        w = self.source.width_sigma_arcsec
        r0 = self.source.radius_arcsec
        fwhm_max = max(b.beam_fwhm_arcsec for b in self.bands)
        fwhm_min = min(b.beam_fwhm_arcsec for b in self.bands)
        if fwhm_min / pix < 3.0:
            raise ValueError(
                f"beam FWHM {fwhm_min:g}\" is sampled by fewer than 3 pixels "
                f"({pix:g}\"/pixel); use a finer pixel scale"
            )
        if w / pix < 2.0:
            raise ValueError(
                f"ring width sigma {w:g}\" is sampled by fewer than 2 pixels; "
                "use a finer pixel scale"
            )
        needed = r0 + 4.0 * w + 1.5 * fwhm_max
        if needed > half:
            raise ValueError(
                f"field of view too small: ring + beam tails need {needed:.3f}\" "
                f"but the image half-width is {half:.3f}\""
            )
        if self.extraction.edges_arcsec[-1] > half:
            raise ValueError("radial extraction extends beyond the image")

    @property
    def fit_opacity(self) -> OpacityConfig:
        """Dust model and scattering used by the fit (see the last fields of InferenceConfig)."""
        inf, op = self.inference, self.opacity
        if inf.opacity_table is not None:
            op = replace(op, model_name=inf.opacity_model or "custom", table_path=inf.opacity_table)
        elif inf.opacity_model is not None:
            op = replace(op, model_name=inf.opacity_model, table_path=None)
        return op if inf.scattering is None else replace(op, scattering=bool(inf.scattering))

    def with_inference(self, **changes) -> "ExperimentConfig":
        return replace(self, inference=replace(self.inference, **changes))

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        s, inf = self.source, self.inference
        return {
            "experiment": {"name": self.name, "seed": int(self.seed)},
            "source": {
                "model": "gaussian_ring",
                "sigma0_g_cm2": s.sigma0_g_cm2,
                "amax_mm": s.amax_mm,
                "temperature_K": s.temperature_K,
                "radius_au": s.radius_au,
                "width_sigma_au": s.width_sigma_au,
                "distance_pc": s.distance_pc,
                "inclination_deg": 0.0,
            },
            "opacity": {
                "model": self.opacity.model_name,
                "table": self.opacity.table_path,
                "size_distribution_index": self.opacity.size_distribution_index,
                "scattering": self.opacity.scattering,
            },
            "image": asdict(self.image),
            "observations": {
                "inject_noise": self.inject_noise,
                "inject_calibration_error": self.inject_calibration_error,
                "bands": [asdict(b) for b in self.bands],
            },
            "extraction": {"type": "azimuthal_average", **asdict(self.extraction)},
            "inference": {
                "method": "grid",
                "beam_aware": inf.beam_aware,
                "likelihood": inf.likelihood,
                "include_calibration": inf.include_calibration,
                "fixed_temperature_K": inf.fixed_temperature_K,
                "opacity_model": inf.opacity_model,
                "opacity_table": inf.opacity_table,
                "scattering": inf.scattering,
                "parameters": {
                    "log10_sigma0": _axis_to_dict(inf.log10_sigma0),
                    "log10_amax_mm": _axis_to_dict(inf.log10_amax_mm),
                    "temperature_K": _axis_to_dict(inf.temperature_K),
                },
                "priors": {
                    "log10_sigma0": "uniform",
                    "log10_amax_mm": "uniform",
                    "temperature_K": "uniform",
                },
            },
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ExperimentConfig":
        exp = d.get("experiment", {})
        src = dict(d["source"])
        if src.pop("model", "gaussian_ring") != "gaussian_ring":
            raise ValueError("only source.model = gaussian_ring is supported in v0.1")
        if float(src.pop("inclination_deg", 0.0)) != 0.0:
            raise ValueError("only face-on rings (inclination_deg = 0) are supported in v0.1")
        op = d.get("opacity", {})
        obs = d["observations"]
        ext = dict(d.get("extraction", {}))
        if ext.pop("type", "azimuthal_average") != "azimuthal_average":
            raise ValueError("only azimuthal_average extraction is supported")
        inf = d.get("inference", {})
        if inf.get("method", "grid") != "grid":
            raise ValueError("only inference.method = grid is supported in v0.1")
        for p, prior in inf.get("priors", {}).items():
            if prior != "uniform":
                raise ValueError(f"only uniform priors are supported in v0.1 (got {prior} for {p})")
        params = inf.get("parameters", {})
        defaults = InferenceConfig()
        inference = InferenceConfig(
            log10_sigma0=_axis_from_dict(params.get("log10_sigma0"), defaults.log10_sigma0),
            log10_amax_mm=_axis_from_dict(params.get("log10_amax_mm"), defaults.log10_amax_mm),
            temperature_K=_axis_from_dict(params.get("temperature_K"), defaults.temperature_K),
            beam_aware=bool(inf.get("beam_aware", True)),
            fixed_temperature_K=inf.get("fixed_temperature_K"),
            likelihood=inf.get("likelihood", "gaussian_covariance"),
            include_calibration=bool(inf.get("include_calibration", True)),
            opacity_model=inf.get("opacity_model"),
            opacity_table=inf.get("opacity_table"),
            scattering=None if inf.get("scattering") is None else bool(inf["scattering"]),
        )
        return cls(
            name=exp.get("name", "experiment"),
            seed=int(exp.get("seed", 0)),
            source=RingModel(**src),
            opacity=OpacityConfig(
                model_name=op.get("model", "dsharp"),
                table_path=op.get("table"),
                size_distribution_index=float(op.get("size_distribution_index", 3.5)),
                scattering=bool(op.get("scattering", False)),
            ),
            image=ImageGrid(**d.get("image", {})),
            bands=tuple(ObservationBand(**b) for b in obs["bands"]),
            inject_noise=bool(obs.get("inject_noise", False)),
            inject_calibration_error=bool(obs.get("inject_calibration_error", False)),
            extraction=Extraction(**ext),
            inference=inference,
        )

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False)

    def config_hash(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()


def _axis_to_dict(a: GridAxis) -> dict:
    return {"min": a.minimum, "max": a.maximum, "n": int(a.n)}


def _axis_from_dict(d, default: GridAxis) -> GridAxis:
    if d is None:
        return default
    return GridAxis(float(d["min"]), float(d["max"]), int(d["n"]))


def load_config(path) -> ExperimentConfig:
    with open(path) as fh:
        return ExperimentConfig.from_dict(yaml.safe_load(fh))


def save_config(config: ExperimentConfig, path) -> None:
    Path(path).write_text(config.to_yaml())
