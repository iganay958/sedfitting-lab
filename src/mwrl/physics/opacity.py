"""Tabulated dust absorption opacity kappa_abs(amax, frequency).

The table is precomputed (see ``scripts/build_opacity_table.py``) from the
DSHARP opacities, size-averaged over n(a) ~ a^-3.5 between a fixed a_min and
a_max.  Interpolation is bilinear in (log amax, log nu) of log kappa, and
extrapolation outside the table raises instead of silently continuing.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np

DEFAULT_TABLE = Path(__file__).resolve().parents[1] / "data" / "dsharp_absorption.npz"


class OpacityTable:
    def __init__(self, amax_cm, frequency_GHz, kappa_abs, metadata=None, path=None, sha256=None):
        self.amax_mm = np.asarray(amax_cm, dtype=float) * 10.0
        self.frequency_GHz = np.asarray(frequency_GHz, dtype=float)
        self.kappa_abs = np.asarray(kappa_abs, dtype=float)  # (amax, frequency)
        if self.kappa_abs.shape != (self.amax_mm.size, self.frequency_GHz.size):
            raise ValueError("kappa_abs must have shape (amax, frequency)")
        if np.any(np.diff(self.amax_mm) <= 0) or np.any(np.diff(self.frequency_GHz) <= 0):
            raise ValueError("opacity table axes must be strictly increasing")
        if np.any(self.kappa_abs <= 0):
            raise ValueError("opacities must be strictly positive for log interpolation")
        self._loga = np.log10(self.amax_mm)
        self._lognu = np.log10(self.frequency_GHz)
        self._logk = np.log10(self.kappa_abs)
        self.metadata = dict(metadata or {})
        self.path = str(path) if path is not None else None
        self.sha256 = sha256

    # ------------------------------------------------------------------
    @classmethod
    def load(cls, path=None) -> "OpacityTable":
        path = Path(path) if path is not None else DEFAULT_TABLE
        return _load_cached(str(path.resolve()))

    @property
    def amax_range_mm(self):
        return float(self.amax_mm[0]), float(self.amax_mm[-1])

    @property
    def frequency_range_GHz(self):
        return float(self.frequency_GHz[0]), float(self.frequency_GHz[-1])

    # ------------------------------------------------------------------
    def kappa_grid(self, frequency_GHz, amax_mm) -> np.ndarray:
        """kappa_abs [cm^2 g^-1] on the outer product grid, shape (n_amax, n_freq)."""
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
        logk = (
            (1 - ta) * (1 - tn) * self._logk[A, N]
            + ta * (1 - tn) * self._logk[A + 1, N]
            + (1 - ta) * tn * self._logk[A, N + 1]
            + ta * tn * self._logk[A + 1, N + 1]
        )
        return 10.0**logk

    def kappa_abs_at(self, frequency_GHz: float, amax_mm):
        """kappa_abs at one frequency; scalar or array following ``amax_mm``."""
        out = self.kappa_grid([frequency_GHz], amax_mm)[:, 0]
        return float(out[0]) if np.ndim(amax_mm) == 0 else out


@lru_cache(maxsize=8)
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
        )
