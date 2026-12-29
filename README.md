# MWRL — Multiwavelength Reliability Lab (v0.2)

Given a true dust ring, a set of multi-band observations and a fitting model,
how reliably are Σ₀, a_max and T recovered?

MWRL simulates a face-on Gaussian dust ring at several wavelengths (six dust
opacity models, with or without scattering, full Planck function, per-band
Gaussian beams, optional beam-correlated noise and flux-calibration errors),
fits it on a 3D posterior grid, and compares the result with the known input — with and without beam
modelling. Design documents: `Bigplan.md` (long-term plan) and `v1.md` (v0.1
specification).

## Try it in the browser

<https://iganay958.github.io/sedfitting-lab/> runs the lab without installing
anything. Python runs inside the page (via [stlite](https://github.com/whitphx/stlite)),
so the first load takes up to half a minute and large surveys are better run
locally. The packages for surveys and exports arrive a few seconds after the
page appears. Every push to `main` rebuilds the page
(`.github/workflows/pages.yml`, `scripts/build_site.py`).

## Run the interactive lab

```bash
cd sedfitting-lab
.venv/bin/mwrl-app          # opens http://localhost:8501
```

The sidebar follows the three layers of the design: **1 · true source** (ring,
dust model, scattering),
**2 · observations** (beam size for all bands, and an editable band table:
frequency, beam, RMS, calibration error), **3 · fitting assumptions** (fit or fix T, dust model and scattering
if they should differ from the true ring, calibration marginalization,
correlated or independent bins, prior ranges). Every change re-runs the
experiment (about a second).

| Tab | What it shows |
| --- | --- |
| Recovery | Medians and 68/95 % intervals against the truth, bias table, detected posterior modes, prior-edge warnings |
| Observations | Intrinsic / convolved / noisy images, radial profiles, optical depth, spectral index |
| Posterior | Corner plot of P(log Σ₀, log a_max, T); beam-aware and beam-ignored contours overlaid |
| Fit quality | Best-fit profiles, residuals in σ, χ² |
| Compare runs | Pin a result, change the setup (e.g. add Band 1), compare side by side |
| Reliability survey | Scan two quantities (e.g. true Σ₀ × true a_max, or beam × noise) and map bias, width, coverage, multimodality and failure rate |
| Export | YAML configuration; full run directory (FITS, NetCDF, JSON, figures) |

## Use from Python or a notebook

```python
import mwrl

config = mwrl.load_config("configs/ring_benchmark_001.yaml")
sim = mwrl.simulate(config)                           # full 2D images + profiles
aware = mwrl.fit_grid_adaptive(sim, beam_aware=True)  # fast radial forward model
ignored = mwrl.fit_grid_adaptive(sim, beam_aware=False)

aware.summary()                                       # medians, intervals, modes, bias
mwrl.plot_corner(aware).show()
mwrl.compare_posteriors([aware, ignored]).show()
mwrl.save_run("results/ring_benchmark_001", sim, [aware, ignored])
```

`fit_grid` evaluates exactly the configured grid; `fit_grid_adaptive` also
zooms onto posteriors that are narrower than a few grid cells.

## Dust models and scattering

| ID | `model` | Composition | Porosity | Method |
| --- | --- | --- | --- | --- |
| M1 | `dsharp` (default) | DSHARP: 36 % water ice, 17 % silicates, 3 % troilite, 44 % refractory organics by volume (Birnstiel et al. 2018) | 0 % | Mie |
| M2 | `dsharp-zubko` | DSHARP with the organics replaced by amorphous carbon (Zubko et al. 1996, sample BE, 1.8 g cm⁻³) | 0 % | Mie |
| M3 | `ricci` | 60 % water ice, 30 % amorphous carbon (BE), 10 % silicates by volume, 1.7 g cm⁻³ (Ricci et al. 2010 without vacuum) | 0 % | Mie |
| M4 | `diana` | 87 % pyroxene, 13 % amorphous carbon by mass (Woitke et al. 2016) | 25 % | DHS, f_max = 0.8 |
| M5 | `dsharp-p90` | as M1 | 90 % | EMT + Mie |
| M6 | `dsharp-zubko-p90` | as M2 | 90 % | EMT + Mie |

All models use n(a) ∝ a^-3.5 from 0.1 μm to a_max and cover 20–1000 GHz.
The solids are mixed with the Bruggeman rule; in M5 and M6 the vacuum is then
added with the Maxwell-Garnett rule (vacuum as the matrix).

```yaml
opacity:
  model: dsharp-zubko-p90   # or M6
  scattering: true
inference:
  opacity_model: dsharp     # dust assumed in the fit; leave out for the same as the true ring
  scattering: false         # likewise
```

With scattering on, the ring emits as an isothermal slab,
I = B(T) [1 − exp(−τ) + ω F(τ, ω)] (Sierra et al. 2019; 2021, ApJS 257, 14,
Eqs. 2–3), where τ is the absorption plus effective scattering optical depth and
ω = κ_sca(1−g) / [κ_abs + κ_sca(1−g)] the effective albedo. Optically thin
emission does not change; optically thick emission drops below B(T).

To add a table of your own, set `opacity.table` to an `.npz` file with
`amax_cm`, `frequency_GHz`, `kappa_abs` and `kappa_sca_eff` (see
`scripts/build_dust_models.py`).

## Reliability surveys

A survey scans two quantities over a grid; each cell is simulated and fitted
(beam-aware and beam-ignored), optionally for many noise realizations.
Scannable quantities: true Σ₀, a_max, T, ring width, beam size, noise level,
calibration error. Metrics are kept separate on purpose — there is no single
reliability score.

```bash
.venv/bin/mwrl-survey configs/survey_sigma_amax.yaml -j 4   # writes results/<name>_survey/
```

```python
base, survey = mwrl.load_survey_config("configs/survey_sigma_amax.yaml")
result = mwrl.run_survey(base, survey, n_workers=4)   # call from a script with an `if __name__ == "__main__":` guard
mwrl.plot_reliability_map(result, "coverage68").show()
result.data            # xarray Dataset: metrics (fit, parameter, y, x) + per-realization medians and intervals
result.save("results/my_survey")
```

Surveys use a profile-space simulator (`mwrl.simulate_profiles`) that gives the
same profiles and noise statistics as the 2D simulator without making images.
The app runs surveys in one process; use the command line for large ones.

Reading the maps:

- **Coverage** in a single cell repeats one true model, so it need not equal
  the nominal value exactly. `scripts/check_calibration.py` does the rigorous
  check (truths drawn from the prior): 68 % → 0.69–0.72, 95 % → 0.94–0.96.
- **Grid resolution matters for a_max.** With about 20 nodes per dex in a_max the
  same check gives 0.59 instead of 0.68; use the Fine grid for coverage studies.
- Scanning a true value beyond the prior range makes recovery impossible by
  construction.

## Layout

```
src/mwrl/
  config.py                 immutable experiment configuration, YAML I/O, validation
  physics/                  dust opacity tables, Planck function, isothermal slab with scattering, Gaussian ring
  observation/              2D images, beam convolution, noise + covariance, radial extraction,
                            fast profile-space simulator
  inference/                radial beam operator, grid posterior, posterior summaries
  experiments/survey.py     parameter surveys and reliability metrics
  diagnostics/              Plotly figures, comparison tables
  io/results.py             reproducible run directories
  interface/app.py          Streamlit lab
  data/*.npz                κ_abs and (1−g) κ_sca of every dust model: (a_max, ν), 20–1000 GHz, n(a) ∝ a^-3.5
scripts/build_dust_models.py     regenerate the dust tables (needs optool)
scripts/build_opacity_table.py   rebuild the published DSHARP table, for comparison (needs dsharp_opac)
scripts/check_calibration.py     prior-drawn coverage check (a few minutes)
configs/ring_benchmark_001.yaml  benchmark C of the specification
configs/survey_sigma_amax.yaml   example survey
tests/                      validation suite
```

## Validation

```bash
.venv/bin/python -m pytest
```

The suite covers the checks listed in `v1.md` §8: optically thin/thick limits,
flux conservation, 2D-versus-radial-operator agreement (better than 10⁻³),
narrow-beam limit, noise covariance against Monte Carlo, posterior
normalization, noise-free truth recovery, grid convergence, and that optically
thick data do not produce spurious constraints. With the published DSHARP table,
opacities and slab intensities agree with `../sedfitting-analysis/sed_fitting.py`
to better than 10⁻⁴ (see the note on DSHARP opacities below).

The scattering solution is checked against a direct integration of the source
function of Miyake & Nakagawa (1993), and the opacity tables against an
independent Mie code (κ_abs within 0.1 %: M1 at ten points, 100–345 GHz and
a_max = 0.1–10 mm; M2, M3, M5 and M6 at 230 GHz and 1 mm) and optool's built-in
DIANA model (κ_abs within 1 %).

## Modelling choices to be aware of

- **Global ring model.** Σ₀, a_max and T describe the whole ring; r₀ and the
  width are assumed known in the fit. The optically thin wings of a Gaussian
  ring therefore constrain Σ₀ even when the centre is optically thick. This is
  different from fitting each radial bin independently, as the earlier
  notebooks did.
- **Scattering is approximate.** The solution above uses the two-stream
  (Eddington) source function. Against an exact calculation for isotropic
  scattering, face-on emission comes out up to about 15 % too faint near τ ~ 1
  (absorption plus scattering) when the albedo is 0.9, and about 5 % when optically
  thick.
- **DSHARP opacities (M1) are recomputed**, not taken from the table published
  with dsharp_opac (`default_opacities_smooth.npz`, averaged over sizes with its
  `size_average_opacity`), which MWRL used before. At 100–345 GHz the published
  κ_abs is up to 10 % too high for a_max between about 0.1 and 1 mm, on the steep
  rise near a_max ~ λ/2π, because its size average reaches half a grid cell beyond
  a_max. It is too low for large grains, by 12–17 % at 10 mm and 17–25 % at 30 mm,
  because the single-size opacities in the file are too low there. Results from
  studies that used the published table differ accordingly. To use it here, run
  `scripts/build_opacity_table.py` and set `opacity.table`.
- **Ricci (M3) carbon.** M3 uses the BE carbon sample, as M2 does. The Ricci table
  of dsharp_opac uses the ACH2 sample, measured only to 0.9 mm; for a_max up to
  about 0.1 mm its κ_abs at 100 GHz is lower by nearly a factor of 2.
- **DIANA (M4)** relies on extrapolated pyroxene constants beyond 0.5 mm.
- **Beam-ignored fit** compares the annulus-averaged *intrinsic* model directly
  with the beam-convolved data (a deliberately wrong model).
- **Noise** is white noise smoothed to a beam-sized correlation length, not
  CLEAN-image noise. With noise injection off, the RMS still sets the error
  bars in the likelihood.
- **Calibration errors** are one multiplicative factor per band, marginalized
  analytically (C = C_thermal + f² m mᵀ); bands are independent.
- **Default RMS values** are benchmark assumptions, not ALMA sensitivity
  predictions.

Not yet implemented: inclination, elliptical beams, free ring geometry, radial
a_max or T profiles, visibilities, per-radial-bin fitting, and
automatic comparison of band combinations.
