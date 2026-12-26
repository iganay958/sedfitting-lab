# MWRL — Multiwavelength Reliability Lab (v0.2)

Given a true dust ring, a set of multi-band observations and a fitting model,
how reliably are Σ₀, a_max and T recovered?

MWRL simulates a face-on Gaussian dust ring at several wavelengths (DSHARP
absorption opacities, full Planck function, per-band Gaussian beams, optional
beam-correlated noise and flux-calibration errors), fits it on a 3D posterior
grid, and compares the result with the known input — with and without beam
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

The sidebar follows the three layers of the design: **1 · true source**,
**2 · observations** (beam size for all bands, and an editable band table:
frequency, beam, RMS, calibration error), **3 · fitting assumptions** (fit or fix T, calibration marginalization,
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
  physics/                  opacity table, Planck function, Gaussian ring
  observation/              2D images, beam convolution, noise + covariance, radial extraction,
                            fast profile-space simulator
  inference/                radial beam operator, grid posterior, posterior summaries
  experiments/survey.py     parameter surveys and reliability metrics
  diagnostics/              Plotly figures, comparison tables
  io/results.py             reproducible run directories
  interface/app.py          Streamlit lab
  data/dsharp_absorption.npz  κ_abs(a_max, ν), 20–1000 GHz, n(a) ∝ a^-3.5
scripts/build_opacity_table.py   regenerate the table (needs dsharp_opac)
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
thick data do not produce spurious constraints. Opacities and slab intensities
agree with `../sedfitting-analysis/sed_fitting.py` to better than 10⁻⁴.

## Modelling choices to be aware of

- **Global ring model.** Σ₀, a_max and T describe the whole ring; r₀ and the
  width are assumed known in the fit. The optically thin wings of a Gaussian
  ring therefore constrain Σ₀ even when the centre is optically thick. This is
  different from fitting each radial bin independently, as the earlier
  notebooks did.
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
a_max or T profiles, scattering, visibilities, per-radial-bin fitting, and
automatic comparison of band combinations.
