"""MWRL interactive lab (Streamlit).  Run with:  mwrl-app   or   streamlit run app.py

Single-experiment workflow: define a true ring, choose bands/beams/noise,
choose fitting assumptions, and see at once how well (Sigma0, amax, T) are
recovered, with and without beam modelling.  Runs can be pinned to compare
different setups side by side.
"""
from __future__ import annotations

import asyncio
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import mwrl
from mwrl.diagnostics import plots
from mwrl.diagnostics.comparison import comparison_rows, fit_quality_rows

st.set_page_config(page_title="MWRL · Multiwavelength Reliability Lab", layout="wide")

# The GitHub Pages version runs inside the visitor's browser, where files written to "disk" are
# lost with the tab: offer them as a ZIP download instead.
IN_BROWSER = sys.platform == "emscripten"


def install_extras(retry=False):
    """Browser version: fetch the packages that only surveys and exports need, in the background."""
    if retry or "extras_task" not in st.session_state:
        import micropip

        st.session_state["extras_task"] = asyncio.ensure_future(micropip.install(["astropy", "xarray"]))
    return st.session_state["extras_task"]


def extras_ready() -> bool:
    """True once surveys and exports can run; otherwise tells the user why not."""
    if not IN_BROWSER:
        return True
    task = install_extras()
    if not task.done():
        st.info("Still loading the packages this needs. Please click again in a few seconds.")
        return False
    try:  # micropip only logs failed downloads, so the task alone does not tell
        import astropy.io.fits  # noqa: F401
        import xarray  # noqa: F401
    except ImportError:
        install_extras(retry=True)
        st.warning("The packages this needs could not be downloaded. Trying again now: check your "
                   "connection and click again in a few seconds.")
        return False
    return True


# Benchmark assumptions, not ALMA sensitivity predictions.
DEFAULT_RMS_MJY = {"B1": 0.01, "B2": 0.015, "B3": 0.02, "B4": 0.025, "B5": 0.035,
                   "B6": 0.04, "B7": 0.08, "B8": 0.2, "B9": 0.5}


def _bands(names, beam, cal=None, rms_scale=1.0):
    cal = cal or {}
    return pd.DataFrame(
        [
            {"Band": n, "Frequency [GHz]": mwrl.ALMA_BANDS_GHZ[n], "Beam FWHM [″]": beam,
             "RMS [mJy/beam]": DEFAULT_RMS_MJY[n] * rms_scale, "Flux cal. error [%]": cal.get(n, 0.0)}
            for n in names
        ]
    )


PRESETS = {
    "Narrow ring from the SED-fitting notebooks": dict(
        sigma0=2.5, amax=0.1, temp=19.2, radius=42.0, width=1.274,
        bands=_bands(["B3", "B6", "B7"], 0.04, {"B3": 5.0, "B6": 10.0, "B7": 10.0}),
        note="Σ = 2.5 g cm⁻², amax = 0.1 mm, ring FWHM 3 au at 42 au, 0.04″ beam, "
             "5–10 % flux-calibration errors: the unresolved, high-optical-depth case.",
    ),
    "Marginally resolved, optically thick (benchmark C)": dict(
        sigma0=2.5, amax=0.1, temp=20.0, radius=40.0, width=5.0,
        bands=_bands(["B3", "B6", "B7"], 0.04),
        note="Ring width comparable to the beam; τ > 1 in Bands 6 and 7. Thermal noise only.",
    ),
    "Optically thin, well resolved (benchmark A)": dict(
        sigma0=0.1, amax=1.0, temp=20.0, radius=40.0, width=6.0,
        bands=_bands(["B3", "B6", "B7"], 0.03, rms_scale=0.25),
        note="τ < 1 in every band, a beam several times narrower than the ring, and a deep integration.",
    ),
    "Very optically thick (benchmark B)": dict(
        sigma0=5.0, amax=1.0, temp=20.0, radius=40.0, width=5.0,
        bands=_bands(["B3", "B6", "B7"], 0.04, {"B3": 5.0, "B6": 10.0, "B7": 10.0}),
        note="Optically thick in every band: Σ and amax should become weakly constrained.",
    ),
}


def apply_preset():
    p = PRESETS[st.session_state["preset"]]
    for k in ("sigma0", "amax", "temp", "radius", "width"):
        st.session_state[k] = p[k]
    st.session_state["band_table"] = p["bands"].copy()
    st.session_state["band_editor_version"] = st.session_state.get("band_editor_version", 0) + 1


def apply_common_beam():
    if st.session_state["beam_all"] is None:
        return
    table = st.session_state["band_table_edited"].reset_index(drop=True)
    table["Beam FWHM [″]"] = st.session_state["beam_all"]
    st.session_state["band_table"] = table
    st.session_state["band_editor_version"] += 1


if "band_table" not in st.session_state:
    st.session_state["preset"] = next(iter(PRESETS))
    apply_preset()
    st.session_state.setdefault("pinned", [])


@st.cache_resource(max_entries=6, show_spinner="Simulating observation…")
def run_simulation(sim_yaml: str):
    cfg = mwrl.ExperimentConfig.from_dict(__import__("yaml").safe_load(sim_yaml))
    return mwrl.simulate(cfg)


@st.cache_resource(max_entries=12, show_spinner="Evaluating posterior grid…")
def run_fit(sim_yaml: str, fit_yaml: str, beam_aware: bool, zoom: bool):
    cfg = mwrl.ExperimentConfig.from_dict(__import__("yaml").safe_load(fit_yaml))
    fit = mwrl.fit_grid_adaptive if zoom else mwrl.fit_grid
    return fit(run_simulation(sim_yaml), cfg, beam_aware=beam_aware)


def dust_label(name):
    m = mwrl.DUST_MODELS[name]
    return f"{m.id} · {m.label}"


def dust_details(name):
    m = mwrl.DUST_MODELS[name]
    return f"{m.composition[0].upper()}{m.composition[1:]}. Porosity {100 * m.porosity:.0f} %, {m.method}."


def dust_text(op):
    return f"{dust_label(op.model_name)}, {'with' if op.scattering else 'no'} scattering"


# ----------------------------------------------------------------------
# sidebar: the three layers
# ----------------------------------------------------------------------
sb = st.sidebar
sb.title("MWRL")
sb.caption("Multiwavelength Reliability Lab · v%s" % mwrl.__version__)
sb.selectbox("Starting point", list(PRESETS), key="preset", on_change=apply_preset)
sb.caption(PRESETS[st.session_state["preset"]]["note"])

sb.header("1 · True source")
c1, c2 = sb.columns(2)
c1.number_input("Σ₀ [g cm⁻²]", min_value=1e-4, max_value=100.0, key="sigma0", format="%.4g",
                help="Peak dust surface density of the Gaussian ring.")
c2.number_input("a_max [mm]", min_value=1e-3, max_value=100.0, key="amax", format="%.4g",
                help="Maximum grain size of an n(a) ∝ a^-3.5 distribution.")
c1.number_input("T [K]", min_value=3.0, max_value=300.0, key="temp", format="%.4g",
                help="Uniform dust temperature.")
c2.number_input("Distance [pc]", min_value=10.0, max_value=1000.0, value=140.0, key="distance")
c1.number_input("Ring radius r₀ [au]", min_value=1.0, max_value=500.0, key="radius", format="%.4g")
c2.number_input("Ring width σ [au]", min_value=0.1, max_value=100.0, key="width", format="%.4g",
                help="Gaussian standard deviation (FWHM = 2.355 σ).")
true_dust = sb.selectbox("Dust model", list(mwrl.DUST_MODELS), format_func=dust_label, key="dust",
                         help="Opacities κ(a_max, ν). EMT: the porous grain is one homogeneous material with "
                              "an effective refractive index.")
sb.caption(dust_details(true_dust))
true_scattering = sb.toggle(
    "Include scattering", key="scattering",
    help="Isothermal slab with scattering (Sierra et al. 2021), using the effective scattering opacity "
         "(1 − g) κ_sca. Off: absorption only, I = B(T) [1 − exp(−τ)].")

sb.header("2 · Observations")
beam_slot = sb.container()  # filled below: the beam field shows what the table holds
sb.caption("Edit cells, or add/remove rows. Any frequency within 20–1000 GHz works. "
           "Scroll the table sideways to set the beam, RMS and calibration error of each band.")
edited = sb.data_editor(
    st.session_state["band_table"],
    key=f"band_editor_{st.session_state.get('band_editor_version', 0)}",
    num_rows="dynamic",
    hide_index=True,
    column_config={
        "Band": st.column_config.TextColumn(required=True),
        "Frequency [GHz]": st.column_config.NumberColumn(min_value=20.0, max_value=1000.0, required=True),
        "Beam FWHM [″]": st.column_config.NumberColumn(min_value=0.005, max_value=1.0, format="%.3f", required=True),
        "RMS [mJy/beam]": st.column_config.NumberColumn(min_value=1e-5, format="%.4f", required=True),
        "Flux cal. error [%]": st.column_config.NumberColumn(min_value=0.0, max_value=50.0, default=0.0),
    },
)
st.session_state["band_table_edited"] = edited
beams = edited["Beam FWHM [″]"].dropna().unique()
st.session_state["beam_all"] = float(beams[0]) if len(beams) == 1 else None
beam_slot.number_input("Beam size, all bands [″]", min_value=0.005, max_value=1.0, value=None, step=0.005,
                       format="%.4g", key="beam_all", on_change=apply_common_beam,
                       placeholder="Differs between bands",
                       help="FWHM of the circular Gaussian beam. Sets every band at once; for different "
                            "beams, edit the Beam FWHM column of the table.")
quick = sb.multiselect("Quick add ALMA band", [b for b in mwrl.ALMA_BANDS_GHZ], default=[],
                       placeholder="Add a band…", key="quick_add")
if quick:
    current = edited.dropna(subset=["Band"])
    beam = float(current["Beam FWHM [″]"].median()) if len(current) else 0.04
    new = _bands([b for b in quick if b not in set(current["Band"])], beam)
    st.session_state["band_table"] = pd.concat([current, new], ignore_index=True).sort_values(
        "Frequency [GHz]", ignore_index=True)
    st.session_state["band_editor_version"] += 1
    del st.session_state["quick_add"]
    st.rerun()

inject_noise = sb.toggle("Add thermal noise to the images", value=False,
                         help="Off: noise-free data, but the RMS still sets the error bars in the "
                              "likelihood. This isolates intrinsic degeneracy from noise scatter.")
inject_cal = sb.toggle("Apply a random flux-scale error per band", value=False,
                       help="Draws one multiplicative gain per band from the stated calibration error.")
seed = sb.number_input("Random seed", min_value=0, value=20261112, step=1)

sb.header("3 · Fitting assumptions")
temp_mode = sb.radio("Temperature", ["Fit T", "Fix T"], horizontal=True)
fixed_T = None
if temp_mode == "Fix T":
    fixed_T = sb.number_input("Assumed T [K]", min_value=3.0, max_value=300.0, value=20.0,
                              help="May differ from the true T to test the bias from a wrong assumption.")
SAME = "Same as the true ring"
fit_dust = sb.selectbox("Dust model in the fit", [SAME, *mwrl.DUST_MODELS], key="fit_dust",
                        format_func=lambda k: k if k == SAME else dust_label(k),
                        help="Choose another model to test the bias from assuming the wrong dust.")
fit_scattering = sb.selectbox("Scattering in the fit", [SAME, "Included", "Neglected"], key="fit_scattering",
                              help="Neglect it for a scattering ring to test the bias of an absorption-only fit.")
include_cal = sb.toggle("Marginalize over flux-calibration errors", value=True)
independent = sb.toggle("Treat radial bins as independent", value=False,
                        help="Ignore the beam-induced correlation between neighbouring annuli "
                             "(over-counts the information in the profile).")
with sb.expander("Parameter grid and priors"):
    st.caption("Uniform priors in log Σ₀, log a_max and T inside these limits.")
    s_lo, s_hi = st.slider("log₁₀ Σ₀ [g cm⁻²]", -4.0, 2.0, (-3.0, 1.5), 0.25)
    a_lo, a_hi = st.slider("log₁₀ a_max [mm]", -3.0, 2.0, (-2.0, 1.5), 0.25)
    t_lo, t_hi = st.slider("T [K]", 3.0, 150.0, (5.0, 80.0), 1.0)
    res = st.select_slider("Grid resolution", ["Coarse", "Standard", "Fine"], "Standard")
    zoom = st.checkbox("Zoom the grid onto narrow posteriors", value=True,
                       help="If a posterior is narrower than a few grid cells, re-grid over the range "
                            "where it is non-zero. Priors stay uniform over the limits above.")
with sb.expander("Image and radial extraction"):
    npix = st.select_slider("Image size [pixels]", [256, 512, 1024], 512)
    pix = st.number_input("Pixel scale [″]", min_value=0.0005, max_value=0.02, value=0.002, format="%.4f")
    auto_ext = st.checkbox("Choose radial bins automatically", value=True,
                           help="r₀ ± (3σ + largest beam), bin width = half the smallest beam.")
    r_min = st.number_input("r_min [″]", min_value=0.0, value=0.16, format="%.3f", disabled=auto_ext)
    r_max = st.number_input("r_max [″]", min_value=0.01, value=0.42, format="%.3f", disabled=auto_ext)
    dr = st.number_input("Bin width [″]", min_value=0.002, value=0.02, format="%.3f", disabled=auto_ext)

# ----------------------------------------------------------------------
# build the configuration
# ----------------------------------------------------------------------
per_dex = {"Coarse": 12, "Standard": 24, "Fine": 40}[res]
n_T = {"Coarse": 40, "Standard": 76, "Fine": 121}[res]
try:
    table = edited.dropna(subset=["Band", "Frequency [GHz]", "Beam FWHM [″]", "RMS [mJy/beam]"])
    if table.empty:
        raise ValueError("Add at least one observing band.")
    bands = tuple(
        mwrl.ObservationBand(
            str(row["Band"]), float(row["Frequency [GHz]"]), float(row["Beam FWHM [″]"]),
            float(row["RMS [mJy/beam]"]),
            float(0.0 if pd.isna(row["Flux cal. error [%]"]) else row["Flux cal. error [%]"]) / 100.0,
        )
        for _, row in table.sort_values("Frequency [GHz]").iterrows()
    )
    source = mwrl.RingModel(st.session_state["sigma0"], st.session_state["amax"], st.session_state["temp"],
                            st.session_state["radius"], st.session_state["width"], st.session_state["distance"])
    if auto_ext:
        fw_max = max(b.beam_fwhm_arcsec for b in bands)
        fw_min = min(b.beam_fwhm_arcsec for b in bands)
        dr = max(0.5 * fw_min, 3 * pix)
        half_span = 3 * source.width_sigma_arcsec + fw_max
        n_half = max(2, int(np.ceil(half_span / dr)))
        r_min = max(0.0, source.radius_arcsec - n_half * dr)
        r_max = r_min + (2 * n_half if r_min > 0 else n_half + int(source.radius_arcsec / dr)) * dr
    opacity = mwrl.OpacityConfig(true_dust, scattering=true_scattering)
    fit_model = None if fit_dust == SAME else fit_dust
    a_lim = np.log10(mwrl.OpacityTable.load(model=fit_model or true_dust).amax_range_mm)
    a_lo, a_hi = max(a_lo, a_lim[0]), min(a_hi, a_lim[1])
    inference = mwrl.InferenceConfig(
        log10_sigma0=mwrl.GridAxis(s_lo, s_hi, int(round((s_hi - s_lo) * per_dex)) + 1),
        log10_amax_mm=mwrl.GridAxis(a_lo, a_hi, int(round((a_hi - a_lo) * per_dex)) + 1),
        temperature_K=mwrl.GridAxis(t_lo, t_hi, n_T),
        fixed_temperature_K=fixed_T,
        likelihood="independent" if independent else "gaussian_covariance",
        include_calibration=include_cal,
        opacity_model=fit_model,
        scattering={SAME: None, "Included": True, "Neglected": False}[fit_scattering],
    )
    config = mwrl.ExperimentConfig(
        name="interactive", seed=int(seed), source=source, bands=bands, opacity=opacity,
        image=mwrl.ImageGrid(int(npix), float(pix)),
        inject_noise=inject_noise, inject_calibration_error=inject_cal,
        extraction=mwrl.Extraction(float(r_min), float(r_max), float(dr)),
        inference=inference,
    )
except (ValueError, KeyError) as err:
    st.error(f"This setup cannot be simulated: {err}")
    if "field of view" in str(err):
        st.info("Increase *Image size* or *Pixel scale* under *Image and radial extraction* in the sidebar, "
                "or choose a smaller beam.")
    elif "pixel scale" in str(err):
        st.info("Lower *Pixel scale* under *Image and radial extraction* in the sidebar (and increase "
                "*Image size* if the field of view becomes too small).")
    st.stop()

# the simulation does not depend on the inference block: keep its cache key separate
sim_yaml = replace(config, inference=mwrl.InferenceConfig()).to_yaml()
fit_yaml = config.to_yaml()
sim = run_simulation(sim_yaml)
fit_aware = run_fit(sim_yaml, fit_yaml, True, zoom)
fit_ignored = run_fit(sim_yaml, fit_yaml, False, zoom)
current = [fit_aware, fit_ignored]

# ----------------------------------------------------------------------
# header
# ----------------------------------------------------------------------
st.title("Multiwavelength Reliability Lab")
st.caption(
    "Given this ring, these observations and these fitting assumptions — how reliably are "
    "Σ₀, a_max and T recovered?"
)
band_txt = " + ".join(b.name for b in bands)
fw_min = min(b.beam_fwhm_arcsec for b in bands)
ring_fwhm = 2.3548 * source.width_sigma_arcsec
m = st.columns(4)
m[0].metric("Bands", band_txt)
m[1].metric("Peak optical depth", " / ".join(f"{t:.2g}" for t in sim.peak_optical_depth),
            help="Absorption τ at the ring centre, in band order.")
m[2].metric("Ring FWHM / beam", f"{ring_fwhm / fw_min:.2f}",
            help=f"Ring FWHM {ring_fwhm:.3f}″ over the smallest beam {fw_min:.3f}″. Below ~1 the ring is unresolved.")
m[3].metric("Peak S/N per bin", " / ".join(
    f"{s:.0f}" for s in (sim.noisefree_profile / sim.profile_sigma()).max(axis=1)),
    help="Azimuthally averaged, thermal noise only, in band order.")
same_dust = config.fit_opacity == config.opacity
st.caption(f"True dust: {dust_text(config.opacity)}  →  fitted with: "
           + ("the same" if same_dust else dust_text(config.fit_opacity)))

tab_rec, tab_obs, tab_post, tab_fit, tab_cmp, tab_srv, tab_exp = st.tabs(
    ["Recovery", "Observations", "Posterior", "Fit quality", "Compare runs", "Reliability survey", "Export"]
)


def show_table(rows, fmt="%.3f"):
    df = pd.DataFrame(rows)
    num = {c: st.column_config.NumberColumn(format=fmt) for c in df.columns
           if df[c].dtype.kind == "f"}
    st.dataframe(df, hide_index=True, width="stretch", column_config=num)


def offer_zip(directory, label):
    archive = Path(shutil.make_archive(str(directory), "zip", directory))
    st.download_button(label, archive.read_bytes(), file_name=archive.name, mime="application/zip",
                       on_click="ignore")


# ---- recovery ---------------------------------------------------------
with tab_rec:
    st.subheader("Recovered parameters against the input")
    st.caption("Point: posterior median · thick bar: 68 % · thin bar: 95 % credible interval · "
               "dashed line: true value.")
    st.plotly_chart(plots.plot_recovery(current), width="stretch")
    show_table(comparison_rows(current))
    notes = []
    for r in current:
        s = r.summary()["parameters"]
        for p, e in s.items():
            if e.get("n_modes", 1) > 1:
                parts = ", ".join(f"{mo['peak']:.2f} ({mo['mass']:.0%})" for mo in e["modes"])
                notes.append(f"**{r.label}** — {plots.SHORT[p]} has {e['n_modes']} separate solutions: {parts}. "
                             "A single interval does not describe this posterior.")
            if e.get("at_grid_edge"):
                notes.append(f"**{r.label}** — {plots.SHORT[p]} runs into the prior limit; "
                             "the constraint is set by the prior range, not the data.")
            if e.get("grid_limited"):
                notes.append(f"**{r.label}** — the {plots.SHORT[p]} posterior is narrower than two grid "
                             "cells; use a finer grid or a narrower range before trusting its width.")
    if fit_ignored.reduced_chi2 > 3 * max(fit_aware.reduced_chi2, 1.0):
        notes.append(f"**Beam ignored** fits poorly (reduced χ² = {fit_ignored.reduced_chi2:.1f} versus "
                     f"{fit_aware.reduced_chi2:.2f} beam-aware): the mismatch is detectable from the residuals.")
    if not same_dust:
        notes.append(f"The fit assumes different dust physics ({dust_text(config.fit_opacity)}) from the true ring "
                     f"({dust_text(config.opacity)}): the bias includes this mismatch.")
    if any(r.refinements for r in current):
        notes.append("The parameter grid was zoomed onto the posterior to resolve it "
                     "(option under *Parameter grid and priors*).")
    if not inject_noise:
        notes.append("Data are noise-free: what you see is the intrinsic degeneracy of this setup, "
                     "not scatter from one noise realization.")
    for n in notes:
        st.markdown("- " + n)
    st.subheader("Marginal posteriors")
    st.plotly_chart(plots.compare_posteriors(current), width="stretch")

# ---- observations -----------------------------------------------------
with tab_obs:
    kind = st.radio("Show", ["Observed", "Beam-convolved (noise-free)", "Intrinsic"], horizontal=True)
    key = {"Observed": "observed", "Beam-convolved (noise-free)": "convolved", "Intrinsic": "intrinsic"}[kind]
    st.plotly_chart(plots.plot_observations(sim, key), width="stretch")
    st.caption("Circle: synthesized beam FWHM. Each panel has its own colour scale "
               "(white = 0, dark = that band's peak)." if key != "intrinsic" else
               "Intrinsic specific intensity in Jy/sr; each panel has its own colour scale.")
    st.subheader("Radial profiles")
    st.plotly_chart(plots.plot_radial_profiles(sim), width="stretch")
    left, right = st.columns(2)
    with left:
        st.subheader("Optical depth")
        st.plotly_chart(plots.plot_optical_depth(sim), width="stretch")
        if config.opacity.scattering:
            st.caption("Solid: absorption. Dashed: absorption plus effective scattering.")
    with right:
        st.subheader("Spectral index")
        if len(bands) > 1:
            st.plotly_chart(plots.plot_spectral_index(sim), width="stretch")
        else:
            st.info("Needs at least two bands.")

# ---- posterior --------------------------------------------------------
with tab_post:
    which = st.radio("Posterior", ["Beam aware", "Beam ignored", "Both (68 % and 95 % contours)"],
                     horizontal=True)
    chosen = {"Beam aware": fit_aware, "Beam ignored": fit_ignored}.get(which, current)
    st.plotly_chart(plots.plot_corner(chosen), width="stretch")
    st.caption("Dashed lines: true values. Joint panels are marginalized over the remaining parameter.")

# ---- fit quality ------------------------------------------------------
with tab_fit:
    st.subheader("Best-fit models against the observed profiles")
    st.plotly_chart(plots.plot_radial_profiles(sim, current), width="stretch")
    st.plotly_chart(plots.plot_residuals(sim, current), width="stretch")
    show_table(fit_quality_rows(current), "%.2f")
    st.caption("χ² uses the thermal covariance only. A good χ² does not imply the parameters are "
               "right: degenerate solutions fit equally well.")

# ---- compare ----------------------------------------------------------
with tab_cmp:
    st.subheader("Pin runs to compare setups")
    st.caption("Pin the current result, change a band, beam, noise level or assumption in the "
               "sidebar, and the pinned runs stay here for comparison.")
    c1, c2, c3 = st.columns([3, 1, 1])
    default_label = f"{band_txt} · beam {fw_min:g}″" + (f" · T fixed {fixed_T:g} K" if fixed_T else "")
    if not same_dust or config.opacity != mwrl.OpacityConfig():
        default_label += f" · {dust_text(config.opacity)}"
    if not same_dust:
        default_label += f" → fit {dust_text(config.fit_opacity)}"
    pin_label = c1.text_input("Label for this run", value=default_label)
    if c2.button("Pin beam-aware fit", width="stretch"):
        st.session_state["pinned"].append(replace(fit_aware, label=pin_label))
    if c3.button("Clear pinned", width="stretch"):
        st.session_state["pinned"] = []
    pinned = st.session_state["pinned"][-6:]
    if pinned:
        shown = pinned + [replace(fit_aware, label="Current · beam aware")]
        same_truth = all(r.truth == fit_aware.truth for r in pinned)
        if not same_truth:
            st.warning("Some pinned runs used a different true source; the dashed truth lines are those "
                       "of the oldest pinned run.")
        st.plotly_chart(plots.plot_recovery(shown), width="stretch")
        st.plotly_chart(plots.compare_posteriors(shown), width="stretch")
        show_table(comparison_rows(shown))
    else:
        st.info("Nothing pinned yet.")

# ---- reliability survey -------------------------------------------------
SURVEY_DEFAULTS = {  # (min, max, n, log)
    "sigma0_g_cm2": (0.01, 10.0, 7, True),
    "amax_mm": (0.02, 10.0, 8, True),
    "temperature_K": (10.0, 60.0, 6, False),
    "width_sigma_au": (1.0, 8.0, 6, False),
    "beam_fwhm_arcsec": (0.01, 0.08, 6, True),
    "rms_scale": (0.1, 10.0, 5, True),
    "calibration_fraction": (0.0, 0.2, 5, False),
}


def axis_inputs(col, label, default, exclude=None):
    names = [k for k in mwrl.SURVEY_PARAMETERS if k != exclude]
    par = col.selectbox(label, names, index=names.index(default),
                        format_func=lambda k: mwrl.SURVEY_PARAMETERS[k], key=f"sv_{label}")
    lo0, hi0, n0, log = SURVEY_DEFAULTS[par]
    c = col.columns(3)
    lo = c[0].number_input("from", value=lo0, format="%.4g", key=f"sv_{label}_{par}_lo")
    hi = c[1].number_input("to", value=hi0, format="%.4g", key=f"sv_{label}_{par}_hi")
    n = c[2].number_input("steps", min_value=1, max_value=25, value=n0, key=f"sv_{label}_{par}_n")
    make = mwrl.SurveyAxis.log if (log and lo > 0) else mwrl.SurveyAxis.linear
    return make(par, lo, hi, n)


with tab_srv:
    st.subheader("Where does the fit recover the truth?")
    st.caption("Scans two quantities over a grid. Everything else — bands, noise levels, priors and "
               "fitting assumptions — is taken from the sidebar. Each cell is simulated and fitted, "
               "optionally for many noise realizations.")
    left, right = st.columns(2)
    x_axis = axis_inputs(left, "Horizontal axis", "amax_mm")
    y_axis = axis_inputs(right, "Vertical axis", "sigma0_g_cm2", exclude=x_axis.parameter)
    o1, o2, o3 = st.columns(3)
    sv_noise = o1.toggle("Thermal noise realizations", value=True, key="sv_noise")
    sv_cal = o2.toggle("Random flux-scale errors", value=any(b.calibration_fraction > 0 for b in bands),
                       key="sv_cal")
    sv_n = o3.number_input("Realizations per cell", min_value=1, max_value=200, value=5, key="sv_n",
                           help="Only used when noise or flux-scale errors are switched on. "
                                "Coverage needs roughly 20 or more to be meaningful.")
    try:
        survey_cfg = mwrl.SurveyConfig(x=x_axis, y=y_axis, n_realizations=int(sv_n), inject_noise=sv_noise,
                                       inject_calibration_error=sv_cal, adaptive=zoom)
    except ValueError as err:
        st.error(str(err))
        survey_cfg = None
    if survey_cfg is not None:
        n_cells = len(x_axis.values) * len(y_axis.values)
        n_fits = n_cells * survey_cfg.realizations * 2
        st.caption(f"{n_cells} cells × {survey_cfg.realizations} realization(s) × 2 fits = {n_fits} fits · "
                   f"roughly {max(1, round(n_fits * 0.1))} s. For large surveys use the command line "
                   "(`mwrl-survey config.yaml -j 4`), which runs in parallel.")
        if not survey_cfg.stochastic:
            st.caption("Noise-free survey: maps show the intrinsic degeneracy of each setup; "
                       "coverage is then just 0 or 1.")
        if st.button("Run survey", type="primary") and extras_ready():
            bar = st.progress(0.0, text="Running survey…")
            st.session_state["survey"] = mwrl.run_survey(
                config, survey_cfg,
                progress=lambda done, total: bar.progress(done / total, text=f"Cell {done} of {total}"))
            st.session_state["survey_bands"] = band_txt
            bar.empty()
    result = st.session_state.get("survey")
    if result is not None:
        st.divider()
        st.caption(f"Showing the last survey ({st.session_state.get('survey_bands', '')}, "
                   f"{result.survey.realizations} realization(s) per cell). It is not updated when the "
                   "sidebar changes; run it again to refresh.")
        for e in result.errors:
            st.warning(f"Some cells could not be simulated and are blank: {e}")
        prior_lo = {"sigma0_g_cm2": 10 ** s_lo, "amax_mm": 10 ** a_lo, "temperature_K": t_lo}
        prior_hi = {"sigma0_g_cm2": 10 ** s_hi, "amax_mm": 10 ** a_hi, "temperature_K": t_hi}
        for ax in (result.survey.x, result.survey.y):
            if ax.parameter in prior_lo and (min(ax.values) < prior_lo[ax.parameter]
                                             or max(ax.values) > prior_hi[ax.parameter]):
                st.warning(f"{mwrl.SURVEY_PARAMETERS[ax.parameter]} is scanned beyond the current prior "
                           "range; those cells cannot recover the truth by construction.")
        metric = st.selectbox("Metric", list(mwrl.METRICS), format_func=lambda k: mwrl.METRICS[k])
        st.plotly_chart(plots.plot_reliability_map(result, metric), width="stretch")
        st.caption({
            "bias": "Blue: the fit underestimates; red: it overestimates. Units: dex for Σ₀ and a_max, K for T.",
            "coverage68": "Gray = 68 % as claimed. Red: intervals too narrow (over-confident). Blue: too wide. "
                          "Each cell repeats one true model, so scatter around 68 % is expected.",
            "coverage95": "Gray = 95 % as claimed. Red: intervals too narrow (over-confident).",
        }.get(metric, "Each row has its own colour scale, shared between the two fits."))
        d1, d2 = st.columns(2)
        d1.download_button("Download metrics (CSV)", result.to_frame().to_csv(index=False),
                           file_name="survey_metrics.csv")
        sv_name = d2.text_input("Survey name", value="survey_001", label_visibility="collapsed")
        if d2.button("Prepare survey files (ZIP)" if IN_BROWSER else "Save survey to disk"):
            path = result.save(Path.cwd() / "results" / sv_name)
            if IN_BROWSER:
                offer_zip(path, "Download survey (ZIP)")
            else:
                st.success(f"Saved to {path}")

# ---- export -----------------------------------------------------------
with tab_exp:
    st.subheader("Reproduce this experiment")
    name = st.text_input("Experiment name", value="ring_experiment_001")
    named = replace(config, name=name)
    st.download_button("Download configuration (YAML)", named.to_yaml(), file_name=f"{name}.yaml")
    out_dir = Path.cwd() / "results" / name
    if st.button("Prepare full run (ZIP)" if IN_BROWSER else "Save full run to disk") and extras_ready():
        named_sim = replace(sim, config=named)
        path = mwrl.save_run(out_dir, named_sim, [replace(r, config=named) for r in current])
        if IN_BROWSER:
            offer_zip(path, "Download full run (ZIP)")
        else:
            st.success(f"Saved images (FITS), profiles and posteriors (NetCDF), summary and figures to {path}")
    if IN_BROWSER:
        st.caption("The ZIP holds images (FITS), profiles and posteriors (NetCDF), summary and figures.")
    else:
        st.caption(f"Run directory: {out_dir}")
    st.code(named.to_yaml(), language="yaml")

if IN_BROWSER:
    install_extras()  # starts once this script has finished, so it does not delay the first page
