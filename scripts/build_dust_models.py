"""Compute the alternative dust opacity tables of MWRL with optool.

    git clone https://github.com/cdominik/optool && make -C optool multi=true
    python scripts/build_dust_models.py path/to/optool [output directory] [model ...]

Writes one ``src/mwrl/data/<model>.npz`` per entry of ``MODELS`` with
kappa_abs(amax, frequency) and kappa_sca_eff = (1 - g) kappa_sca, averaged over
n(a) ~ a^-3.5 from 0.1 micron to amax.  The default DSHARP table comes from
``build_opacity_table.py`` instead; ``dsharp`` can still be built here as a check.

Refractive indices are read from optool's own ``lnk_data`` and mixed below;
optool then does the Mie or DHS scattering calculation.
"""
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

C_UM_GHZ = 2.99792458e5  # speed of light [micron GHz]
Q = 3.5
AMIN_UM = 0.1
# amax nodes: 60 per decade, dense enough for the sharp opacity peak near amax = lambda / 2 pi
AMAX_UM = np.geomspace(1.0, 1e5, 301)
PER_DEX, SUB = 60, 6  # SUB grain sizes between two nodes
FREQ_GHZ = np.geomspace(20.0, 1000.0, 160)
OUT = Path(__file__).resolve().parents[1] / "src" / "mwrl" / "data"

# material: (file in optool/lnk_data, density [g/cm^3])
ICE = ("h2o-w-Warren2008.lnk", 0.92)
SILICATE = ("astrosil-Draine2003.lnk", 3.30)
TROILITE = ("fes-Henning1996.lnk", 4.83)
ORGANICS = ("c-org-Henning1996.lnk", 1.50)
CARBON = ("c-z-Zubko1996.lnk", 1.80)  # Zubko et al. (1996), sample BE
PYROXENE = ("pyr-mg70-Dorschner1995.lnk", 3.01)

DSHARP = [(ICE, 0.3642), (SILICATE, 0.1670), (TROILITE, 0.0258), (ORGANICS, 0.4430)]
DSHARP_ZUBKO = [(ICE, 0.3642), (SILICATE, 0.1670), (TROILITE, 0.0258), (CARBON, 0.4430)]
# Ricci et al. (2010) with the corrected fractions (ice : carbon : silicate = 6 : 3 : 1) and their densities
RICCI = [((ICE[0], 1.00), 0.60), ((SILICATE[0], 3.50), 0.10), ((CARBON[0], 2.50), 0.30)]
# Woitke et al. (2016): 87 % pyroxene and 13 % carbon by mass
_DIANA = [(PYROXENE, 0.87 / 3.01), (CARBON, 0.1301 / 1.80)]

# name: (solids with volume fractions, porosity, mixing rule for the vacuum, DHS f_max; 0 = Mie)
MODELS = {
    "dsharp": (DSHARP, 0.0, None, 0.0),
    "dsharp-zubko": (DSHARP_ZUBKO, 0.0, None, 0.0),
    "ricci": (RICCI, 0.0, None, 0.0),
    "diana": (_DIANA, 0.25, "bruggeman", 0.8),
    "dsharp-p90": (DSHARP, 0.90, "maxwell-garnett", 0.0),
    "dsharp-zubko-p90": (DSHARP_ZUBKO, 0.90, "maxwell-garnett", 0.0),
}


def refractive_index(path, lam_um):
    """Complex refractive index at ``lam_um``: n linear and k logarithmic in log(lambda).

    Beyond the last tabulated wavelength n is constant and k ~ 1/lambda, as in optool.
    """
    rows = [ln.split() for ln in Path(path).read_text().splitlines() if ln.strip() and ln.strip()[0] not in "#!*"]
    lam, n, k = np.array([[float(x) for x in r[:3]] for r in rows[1:]]).T
    order = np.argsort(lam)
    lam, n, k = lam[order], n[order], k[order]
    x = np.log(lam_um)
    kk = np.exp(np.interp(x, np.log(lam), np.log(k))) * np.minimum(1.0, lam[-1] / lam_um)
    return np.interp(x, np.log(lam), n) + 1j * kk


def bruggeman(eps, fractions):
    """Effective permittivity from sum_i f_i (eps_i - e) / (eps_i + 2 e) = 0 (axis 0: materials)."""
    eps, f = np.asarray(eps, complex), np.asarray(fractions, float)[:, None]
    e = np.exp((f * np.log(eps)).sum(0))
    for _ in range(500):
        t = f * eps / (eps + 2 * e)
        new = t.sum(0) / (f / (eps + 2 * e)).sum(0)
        done = np.abs(new - e).max() < 1e-13 * np.abs(new).max()
        e = new
        if done:
            break
    else:
        raise RuntimeError("the Bruggeman mixture did not converge")
    assert np.abs((f * (eps - e) / (eps + 2 * e)).sum(0)).max() < 1e-9
    return e


def mixture(solids, porosity, rule, lnk_dir, lam_um):
    """(refractive index, density) of the grain material."""
    f = np.array([v for _, v in solids])
    f = f / f.sum()
    eps = np.array([refractive_index(lnk_dir / file, lam_um) ** 2 for (file, _), _ in solids])
    rho = float(sum(fi * density for fi, ((_, density), _) in zip(f, solids)))
    if porosity == 0:
        return np.sqrt(bruggeman(eps, f)), rho
    if rule == "bruggeman":  # vacuum is one more component
        e = bruggeman(np.vstack([eps, np.ones_like(lam_um)]), [*(f * (1 - porosity)), porosity])
    else:  # Maxwell-Garnett: solid inclusions in a vacuum matrix
        s = bruggeman(eps, f)
        beta = (1 - porosity) * (s - 1) / (s + 2)
        e = (1 + 2 * beta) / (1 - beta)
    return np.sqrt(e), rho * (1 - porosity)


def grain_opacities(optool, m, rho, lam_um, fmax, a_um):
    """kappa_abs and (1 - g) kappa_sca of single grain sizes, shape (size, wavelength)."""
    n = a_um.size
    if n > 999:  # optool numbers its output files with three digits
        parts = [grain_opacities(optool, m, rho, lam_um, fmax, a) for a in np.array_split(a_um, n // 900 + 1)]
        return np.concatenate(parts, axis=1)
    step = a_um[1] / a_um[0]
    with tempfile.TemporaryDirectory() as tmp:
        lnk = Path(tmp) / "mix.lnk"
        lines = [f"{x:.8e} {z.real:.8e} {z.imag:.8e}" for x, z in zip(lam_um, m)]
        lnk.write_text(f"{lam_um.size} {rho:.6f}\n" + "\n".join(lines) + "\n")
        # one output file per size, at the centres of n logarithmic bins
        subprocess.run(
            [optool, "-c", str(lnk), "1.0", str(rho), *(["-dhs", str(fmax)] if fmax else ["-mie"]),
             "-a", f"{a_um[0] / step**0.5:.10e}", f"{a_um[-1] * step**0.5:.10e}", str(Q), str(n), "-d", "1",
             "-l", str(lnk), "-o", tmp],
            check=True, stdout=subprocess.DEVNULL,
        )
        out = np.full((2, n, lam_um.size), np.nan)
        for i, path in enumerate(sorted(Path(tmp).glob("dustkappa_*.dat"))):
            text = path.read_text().splitlines()
            size = float(next(ln for ln in text if "amin [um]" in ln).split("=")[1].split()[0])
            assert abs(size - a_um[i]) < 1e-3 * (1 + a_um[i]), (size, a_um[i])  # printed with 3 decimals
            rows = np.array([ln.split() for ln in text if ln[0] != "#"][2:], float)
            assert np.allclose(rows[:, 0], lam_um, rtol=1e-5)
            out[:, i] = rows[:, 1], rows[:, 2] * (1.0 - rows[:, 3])
    if not np.all(np.isfinite(out)):
        raise RuntimeError("optool did not return every grain size")
    return out


def size_average(kappa, a_um):
    """Mass-weighted mean over n(a) ~ a^-Q from AMIN_UM to every amax node, shape (amax, wavelength)."""
    w = (a_um ** (4.0 - Q))[:, None]  # n(a) a^3 da on a logarithmic grid
    mean = np.cumsum(w * kappa, axis=0) / np.cumsum(w, axis=0)
    return mean[SUB - 1::SUB][-AMAX_UM.size:]


def compact(x):
    """float32 rounded to 1e-4 relative precision, which halves the compressed size."""
    mantissa, exponent = np.frexp(x)
    return np.ldexp(np.round(mantissa * 8192) / 8192, exponent).astype("f4")


def main(argv):
    root = Path(argv[1]).resolve()
    out = Path(argv[2]) if len(argv) > 2 else OUT
    names = argv[3:] or [m for m in MODELS if m != "dsharp"]
    lam = C_UM_GHZ / FREQ_GHZ[::-1]
    n = round(np.log10(AMAX_UM[-1] / AMIN_UM) * PER_DEX) * SUB
    sizes = AMIN_UM * 10 ** ((np.arange(n) + 0.5) / (PER_DEX * SUB))
    version = subprocess.run([str(root / "optool"), "-h"], capture_output=True, text=True).stdout
    version = version.split("version")[1].split()[0]
    for name in names:
        solids, porosity, rule, fmax = MODELS[name]
        m, rho = mixture(solids, porosity, rule, root / "lnk_data", lam)
        ka, ks = grain_opacities(str(root / "optool"), m, rho, lam, fmax, sizes)
        ka, ks = size_average(ka, sizes)[:, ::-1], size_average(ks, sizes)[:, ::-1]
        path = out / f"{name}.npz"
        np.savez_compressed(
            path,
            amax_cm=AMAX_UM * 1e-4, frequency_GHz=FREQ_GHZ,
            kappa_abs=compact(ka), kappa_sca_eff=compact(ks),
            q=Q, amin_cm=AMIN_UM * 1e-4, rho_s=rho, porosity=porosity, dhs_fmax=fmax,
            composition=", ".join(f"{file.rsplit('.', 1)[0]} {v / sum(x for _, x in solids):.4f}"
                                  for (file, _), v in solids) + " (volume fractions of the solids)",
            source=f"optool {version} (Dominik et al. 2021), scripts/build_dust_models.py",
        )
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        print(f"{name}: rho_s {rho:.3f} g/cm3, {path.stat().st_size / 1e3:.0f} kB, sha256 {digest}")


if __name__ == "__main__":
    main(sys.argv)
