"""Rebuild the DSHARP table from the opacities published with dsharp_opac.

MWRL used this table as its DSHARP model before computing its own with
``build_dust_models.py``.  It is only needed to compare with older results.
Run with an environment that has ``dsharp_opac`` installed:

    python scripts/build_opacity_table.py [dsharp_published.npz]

and set ``opacity.table`` in the configuration to the output file, which holds
kappa_abs(amax, frequency) and kappa_sca_eff for an n(a) ~ a^-q size distribution.
"""
import hashlib
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
import dsharp_opac as opacity  # noqa: E402

C_CM_S = 2.99792458e10
Q = 3.5
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "dsharp_published.npz")


def main():
    src = opacity.get_datafile("default_opacities_smooth.npz")
    data = np.load(src)
    a_cm, lam, k_abs, k_sca, g = (data[k] for k in ("a", "lam", "k_abs", "k_sca", "g"))

    freq_GHz = np.geomspace(20.0, 1000.0, 480)
    lam_cm = C_CM_S / (freq_GHz * 1e9)
    order = np.argsort(lam_cm)  # dsharp_opac wants increasing wavelength
    res = opacity.size_average_opacity(
        list(lam_cm[order]), a_cm, lam, k_abs, k_sca * (1.0 - g), q=Q, plot=False
    )
    ka = np.empty((len(a_cm), len(freq_GHz)))
    ks = np.empty_like(ka)
    ka[:, order] = np.asarray(res["ka"]).T
    ks[:, order] = np.asarray(res["ks"]).T

    np.savez_compressed(
        OUT,
        amax_cm=a_cm,
        frequency_GHz=freq_GHz,
        kappa_abs=ka,
        kappa_sca_eff=ks,
        q=Q,
        amin_cm=a_cm[0],
        rho_s=float(data["rho_s"]),
        source="dsharp_opac %s default_opacities_smooth.npz (Birnstiel et al. 2018)"
        % getattr(opacity, "__version__", "?"),
        source_sha256=hashlib.sha256(Path(src).read_bytes()).hexdigest(),
    )
    print("wrote", OUT, ka.shape, "kappa_abs range", ka.min(), ka.max())


if __name__ == "__main__":
    sys.exit(main())
