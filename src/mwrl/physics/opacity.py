"""Tabulated dust opacities kappa(amax, frequency) for several dust models.

The tables are precomputed (``scripts/build_opacity_table.py`` for DSHARP,
``scripts/build_dust_models.py`` for the others) and size-averaged over
n(a) ~ a^-3.5 between a fixed a_min and a_max.  They hold the absorption
opacity and the effective scattering opacity (1 - g) kappa_sca.  Interpolation
is bilinear in (log amax, log nu) of log kappa, and extrapolation outside the
table raises instead of silently continuing.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"


@dataclass(frozen=True)
class DustModel:
    """A dust model shipped with MWRL."""

    name: str
    id: str
    label: str
    composition: str  # of the solids
    porosity: float  # vacuum volume fraction
    method: str
    file: str


_DSHARP = "water ice 36 %, silicates 17 %, troilite 3 %, refractory organics 44 % by volume (Birnstiel et al. 2018)"
_ZUBKO = "DSHARP with the refractory organics replaced by amorphous carbon (Zubko et al. 1996, sample BE)"

DUST_MODELS = {
    m.name: m
    for m in (
        DustModel("dsharp", "M1", "DSHARP", _DSHARP, 0.0, "Mie", "dsharp_absorption.npz"),
        DustModel("dsharp-zubko", "M2", "DSHARP-Zubko", _ZUBKO, 0.0, "Mie", "dsharp-zubko.npz"),
        DustModel("ricci", "M3", "Ricci",
                  "water ice 60 %, amorphous carbon 30 %, silicates 10 % by volume (Ricci et al. 2010, compact)",
                  0.0, "Mie", "ricci.npz"),
        DustModel("diana", "M4", "Standard DIANA",
                  "pyroxene 87 %, amorphous carbon 13 % by mass (Woitke et al. 2016)", 0.25, "DHS", "diana.npz"),
        DustModel("dsharp-p90", "M5", "DSHARP, 90 % porous", _DSHARP, 0.9, "EMT + Mie", "dsharp-p90.npz"),
        DustModel("dsharp-zubko-p90", "M6", "DSHARP-Zubko, 90 % porous", _ZUBKO, 0.9, "EMT + Mie",
                  "dsharp-zubko-p90.npz"),
    )
}


def dust_model(name: str) -> DustModel:
    """The shipped dust model called ``name`` (for example "ricci" or its ID "M3")."""
    key = str(name).strip().lower()
    for m in DUST_MODELS.values():
        if key in (m.name, m.id.lower()):
            return m
    known = ", ".join(f"{m.name} ({m.id})" for m in DUST_MODELS.values())
    raise ValueError(f"unknown dust model {name!r}; choose one of: {known}")


class OpacityTable:
    """``kappa_sca_eff`` is (1 - g) kappa_sca; without it the table cannot be used with scattering."""

    def __init__(self, amax_cm, frequency_GHz, kappa_abs, metadata=None, path=None, sha256=None,
                 kappa_sca_eff=None):
        self.amax_mm = np.asarray(amax_cm, dtype=float) * 10.0
        self.frequency_GHz = np.asarray(frequency_GHz, dtype=float)
        self.kappa_abs = np.asarray(kappa_abs, dtype=float)  # (amax, frequency)
        self.kappa_sca_eff = None if kappa_sca_eff is None else np.asarray(kappa_sca_eff, dtype=float)
        for k in (self.kappa_abs, self.kappa_sca_eff):
            if k is not None and k.shape != (self.amax_mm.size, self.frequency_GHz.size):
                raise ValueError("opacities must have shape (amax, frequency)")
        if np.any(np.diff(self.amax_mm) <= 0) or np.any(np.diff(self.frequency_GHz) <= 0):
            raise ValueError("opacity table axes must be strictly increasing")
        if np.any(self.kappa_abs <= 0) or (self.kappa_sca_eff is not None and np.any(self.kappa_sca_eff <= 0)):
            raise ValueError("opacities must be strictly positive for log interpolation")
        self._loga = np.log10(self.amax_mm)
        self._lognu = np.log10(self.frequency_GHz)
        self._logk = np.log10(self.kappa_abs)
        self._logs = None if self.kappa_sca_eff is None else np.log10(self.kappa_sca_eff)
        self.metadata = dict(metadata or {})
        self.path = str(path) if path is not None else None
        self.sha256 = sha256

    # ------------------------------------------------------------------
    @classmethod
    def load(cls, path=None, model: str = "dsharp") -> "OpacityTable":
        """The table at ``path``, or else the one shipped for the dust model ``model``."""
        path = Path(path) if path is not None else DATA / dust_model(model).file
        return _load_cached(str(path.resolve()))

    @classmethod
    def for_config(cls, opacity_config) -> "OpacityTable":
        """The table an :class:`~mwrl.config.OpacityConfig` asks for."""
        return cls.load(opacity_config.table_path, opacity_config.model_name)

    @property
    def amax_range_mm(self):
        return float(self.amax_mm[0]), float(self.amax_mm[-1])

    @property
    def frequency_range_GHz(self):
        return float(self.frequency_GHz[0]), float(self.frequency_GHz[-1])

    # ------------------------------------------------------------------
    def kappa_grid(self, frequency_GHz, amax_mm) -> np.ndarray:
        """kappa_abs [cm^2 g^-1] on the outer product grid, shape (n_amax, n_freq)."""
        return self._interpolate(self._logk, frequency_GHz, amax_mm)

    def albedo_grid(self, frequency_GHz, amax_mm) -> np.ndarray:
        """Effective albedo k_sca(1-g) / [k_abs + k_sca(1-g)], shape (n_amax, n_freq)."""
        if self._logs is None:
            raise ValueError("this opacity table has no scattering opacity (kappa_sca_eff)")
        ks = self._interpolate(self._logs, frequency_GHz, amax_mm)
        return ks / (ks + self.kappa_grid(frequency_GHz, amax_mm))

    def _interpolate(self, logk, frequency_GHz, amax_mm) -> np.ndarray:
        nu = np.atleast_1d(np.asarray(frequency_GHz, dtype=float))
        am = np.atleast_1d(np.asarray(amax_mm, dtype=float))
        tol = 1e-9
        lo, hi = self.frequency_range_GHz
        if np.any(~np.isfinite(nu)) or np.any(nu < lo * (1 - tol)) or np.any(nu > hi * (1 + tol)):
            raise ValueError(
                f"frequency outside the opacity table ({lo:g}-{hi:g} GHz): {nu}"
            )
        lo, hi = self.amax_range_mm
        if np.any(~np.isfinite(am)) or np.any(am < lo * (1 - tol)) or np.any(am > hi * (1 + tol)):
            raise ValueError(
                f"amax outside the opacity table ({lo:g}-{hi:g} mm)"
            )
        la = np.clip(np.log10(am), self._loga[0], self._loga[-1])
        ln = np.clip(np.log10(nu), self._lognu[0], self._lognu[-1])
        ia = np.clip(np.searchsorted(self._loga, la) - 1, 0, self._loga.size - 2)
        inu = np.clip(np.searchsorted(self._lognu, ln) - 1, 0, self._lognu.size - 2)
        ta = ((la - self._loga[ia]) / (self._loga[ia + 1] - self._loga[ia]))[:, None]
        tn = ((ln - self._lognu[inu]) / (self._lognu[inu + 1] - self._lognu[inu]))[None, :]
        A, N = ia[:, None], inu[None, :]
        return 10.0 ** (
            (1 - ta) * (1 - tn) * logk[A, N]
            + ta * (1 - tn) * logk[A + 1, N]
            + (1 - ta) * tn * logk[A, N + 1]
            + ta * tn * logk[A + 1, N + 1]
        )

    def kappa_abs_at(self, frequency_GHz: float, amax_mm):
        """kappa_abs at one frequency; scalar or array following ``amax_mm``."""
        out = self.kappa_grid([frequency_GHz], amax_mm)[:, 0]
        return float(out[0]) if np.ndim(amax_mm) == 0 else out

    def albedo_at(self, frequency_GHz: float, amax_mm):
        """Effective albedo at one frequency; scalar or array following ``amax_mm``."""
        out = self.albedo_grid([frequency_GHz], amax_mm)[:, 0]
        return float(out[0]) if np.ndim(amax_mm) == 0 else out


@lru_cache(maxsize=16)
def _load_cached(path: str) -> OpacityTable:
    raw = Path(path).read_bytes()
    with np.load(path, allow_pickle=False) as d:
        meta = {
            k: (d[k].item() if d[k].ndim == 0 else d[k].tolist())
            for k in d.files
            if k not in ("amax_cm", "frequency_GHz", "kappa_abs", "kappa_sca_eff")
        }
        return OpacityTable(
            d["amax_cm"],
            d["frequency_GHz"],
            d["kappa_abs"],
            metadata=meta,
            path=path,
            sha256=hashlib.sha256(raw).hexdigest(),
            kappa_sca_eff=d["kappa_sca_eff"] if "kappa_sca_eff" in d.files else None,
        )
