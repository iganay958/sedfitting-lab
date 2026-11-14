"""Tabular comparison of fits against the known input."""
from __future__ import annotations

from typing import List, Sequence

NAMES = {
    "log10_sigma0": "log10 Σ0 [g cm⁻²]",
    "log10_amax_mm": "log10 amax [mm]",
    "temperature_K": "T [K]",
}


def verdict(entry: dict) -> str:
    """Plain-language status of one parameter.  Not a score: several can apply."""
    if "fixed" in entry:
        if "truth" in entry and abs(entry["fixed"] - entry["truth"]) > 1e-9:
            return "fixed (≠ truth)"
        return "fixed"
    flags = []
    if entry.get("n_modes", 1) > 1:
        flags.append(f"{entry['n_modes']} modes")
    if entry.get("at_grid_edge"):
        flags.append("hits prior edge")
    if entry.get("grid_limited"):
        flags.append("narrower than grid")
    if "truth" in entry:
        q = entry["truth_quantile"]
        if q < 0.025 or q > 0.975:
            flags.append("truth outside 95%")
        elif not entry["truth_in_68"]:
            flags.append("truth outside 68%")
        else:
            flags.insert(0, "truth within 68%")
    return ", ".join(flags) if flags else "ok"


def comparison_rows(results: Sequence) -> List[dict]:
    """One row per (fit, parameter) with estimate, interval, bias and status."""
    rows = []
    for res in results:
        s = res.summary()
        for p, e in s["parameters"].items():
            row = {"Fit": res.label, "Parameter": NAMES[p], "Truth": e.get("truth")}
            if "fixed" in e:
                row.update({"Median": e["fixed"], "68% low": None, "68% high": None, "Bias": (
                    e["fixed"] - e["truth"] if "truth" in e else None), "Modes": None})
            else:
                row.update({
                    "Median": e["median"], "68% low": e["p16"], "68% high": e["p84"],
                    "Bias": e.get("bias_median"), "Modes": e["n_modes"],
                })
            row["Status"] = verdict(e)
            rows.append(row)
    return rows


def fit_quality_rows(results: Sequence) -> List[dict]:
    return [
        {
            "Fit": r.label,
            "χ² (best)": r.chi2_best,
            "N data": r.n_data,
            "Free parameters": r.n_free,
            "Reduced χ²": r.reduced_chi2,
            "ln evidence": r.log_evidence,
        }
        for r in results
    ]
