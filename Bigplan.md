I think this could become a genuinely useful research software project, especially if we build on your existing SED-fitting experiments rather than starting from scratch.

My suggestion is to develop the Multiwavelength Reliability Lab (MWRL) as an interactive experimental platform for answering one central question:

> Given the physical properties of an astronomical source, a particular set of observations, and an inference method, how reliably can we recover the original physical parameters?

For the first version, I would focus on protoplanetary disk dust continuum observations, particularly the recovery of \\(\Sigma_d\\), \\(a\_{\max}\\), and \\(T_d\\) from multiple ALMA bands.

Eventually, it could become more general, but that should not be the initial priority.

## 1. Overall software concept

I propose separating the software into three independent layers:

LAYER 1 — PHYSICAL MODEL

Define the true astronomical source

Dust surface density · Grain sizes · Temperature · Geometry

LAYER 2 — OBSERVATION SIMULATOR

Generate synthetic observations

Wavelengths · Beams · Noise · Calibration · uv coverage

LAYER 3 — INFERENCE ENGINE

Recover the physical properties

SED fitting · Posterior distributions · Model assumptions

SCIENTIFIC DIAGNOSTICS

Quantify how well the recovery worked

Bias · Degeneracy · Uncertainty · Reliability maps

The separation matters. For example, you could simulate a disk with a radial temperature gradient but fit it assuming constant temperature. That would let you quantify model-dependent bias, rather than only uncertainty under an idealized model.

I would also distinguish three operating modes:

| Mode                     | What the user does                                                          | Purpose                                           |
| ------------------------ | --------------------------------------------------------------------------- | ------------------------------------------------- |
| Single Experiment        | Specify one true model and observation setup                                | Understand an individual case                     |
| Parameter Survey         | Scan ranges of \\(\Sigma_d\\), \\(a\_{\max}\\), \\(T_d\\), beam sizes, etc. | Identify where fitting fails                      |
| Observation Optimization | Compare different band combinations and resolutions                         | Determine which observations are most informative |

I suggest implementing these in that order.

## 2. What should the user input?

I would divide the inputs into four groups, with advanced settings hidden by default.

### A. Physical model

These describe the true source, independently of how it will be observed.

| Parameter                           | Example initial value | Options                     |
| ----------------------------------- | --------------------- | --------------------------- |
| Dust surface density \\(\Sigma_d\\) | 0.1 g cm⁻²            | Constant, radial profile    |
| Maximum grain size \\(a\_{\max}\\)  | 1 mm                  | Constant, radial profile    |
| Dust temperature \\(T_d\\)          | 20 K                  | Constant, power-law profile |
| Ring radius \\(r_0\\)               | 40 au                 | Optional for spatial model  |
| Ring width \\(\sigma_r\\)           | 5 au                  | Gaussian width              |
| Disk inclination                    | 0°                    | 0–90°                       |
| Distance                            | 140 pc                | User-defined                |
| Dust opacity model                  | DSHARP                | Selectable opacity tables   |

The numbers are illustrative defaults, not recommended universal values.

The initial forward model could use the familiar absorption-only equation:

\\[ I\_\nu(r)=B\_\nu[T_d(r)] \left[1-\exp\left(-\tau\_\nu(r)\right)\right] \\]

where

\\[ \tau\_\nu(r)= \frac{\kappa\_\nu^{\rm abs}[a\_{\max}(r)]\Sigma_d(r)} {\cos i}. \\]

This assumes a vertically isothermal, geometrically thin emitting layer with no scattering.

For radial structure, we could start with a Gaussian ring:

\\[ \Sigma_d(r)=\Sigma_0 \exp\left[-\frac{(r-r_0)^2}{2\sigma_r^2}\right] \\]

and a power-law temperature profile:

\\[ T_d(r)=T_0\left(\frac{r}{r_0}\right)^{-q_T}. \\]

Grain size could initially be constant, with a radial profile added later.

One important design principle: the software should not treat optical depth and surface density as independent physical parameters when the opacity is already specified. Optical depth should be calculated from \\(\Sigma_d\\) and the opacity model, although an interface could optionally accept a reference optical depth and convert it into surface density.

For grain opacity, we can integrate the existing [dsharp_opac library](https://github.com/birnstiel/dsharp_opac?utm_source=chatgpt.com) or accept precomputed opacity tables. This would also make it possible to test different size distributions, compositions and porosities in later versions.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

birnstiel/dsharp_opac · GitHub



### B. Synthetic observation settings

These determine what an astronomer would actually measure.

| Parameter        | Initial choices                                      |
| ---------------- | ---------------------------------------------------- |
| Wavelengths      | ALMA Bands 1, 2, 3, 4, 6, 7, 9 or custom frequencies |
| Beam size        | 0.01″–0.10″, or any positive value                   |
| Beam shape       | Circular Gaussian, elliptical Gaussian               |
| RMS noise        | Per-band, in µJy/beam                                |
| Flux calibration | Per-band percentage uncertainties                    |
| Pixel size       | User-defined, with sampling checks                   |
| uv coverage      | Idealized initially; actual sampling later           |

We need to support different beam sizes for different bands. Otherwise we would exclude precisely the observational problems you have been studying.

For noise, I suggest at least three levels:

1. Noise-free: useful for testing intrinsic degeneracies.
2. Gaussian thermal noise, accounting for spatial correlations at the beam scale.
3. Thermal noise plus multiplicative flux-calibration errors, with a configurable correlation model between bands.

The noise-free option is particularly important because it distinguishes intrinsic non-identifiability from uncertainty caused by observational noise.

In the first version, I would simulate the image-plane beam with a normalized Gaussian PSF. Later, we could simulate incomplete uv sampling, ideally using actual visibility sampling patterns.

### C. Fitting assumptions

This is an especially important part of the design.

The user should be able to choose different assumptions for generating and fitting the data.

For example:

| Setting         | Possible choices                                       |
| --------------- | ------------------------------------------------------ |
| Free parameters | \\(\Sigma_d\\), \\(a\_{\max}\\), \\(T_d\\), any subset |
| Temperature     | Fixed, fitted, or radial profile                       |
| Beam treatment  | Included or ignored                                    |
| Dust opacity    | Same as input or alternative model                     |
| Scattering      | Included or neglected, once supported                  |
| Spatial fitting | Independent radial bins or global ring model           |
| Prior           | Uniform, log-uniform, custom                           |
| Inference       | Grid search, posterior sampling                        |

This would let us answer questions such as:

- What happens if \\(T_d\\) is incorrectly fixed at 20 K when the true temperature is 30 K?
- Does beam-aware fitting recover \\(\Sigma_d\\) more accurately even when \\(a\_{\max}\\) remains ambiguous?
- How much bias is introduced when the actual grains are porous but the fitting assumes compact grains?
- Can an additional long-wavelength observation resolve the posterior bimodality?

Notice that the last two examples are not simply observational uncertainty. They involve model choice and model mismatch, which are critical for evaluating the scientific reliability of SED fitting.

### D. Experiment controls

We should also include settings for repeatable experiments:

- Number of noise realizations
- Random seed
- Parameter-grid resolution
- Inference algorithm and convergence settings
- Number of parallel workers
- Output directory and experiment identifier

These controls would allow someone to reproduce exactly the same experiment and figures later.

## 3. What should the software output?

This is where I think MWRL could become substantially more useful than an ordinary SED-fitting script.

I would divide the outputs into four categories.

### Output A: Synthetic observations

Display the intrinsic model alongside the observations at different wavelengths.

[Earth isn’t ‘super’ because the sun had rings before planets | Rice News | News and Media Relations | Rice University](https://images.openai.com/static-rsc-4/BJNw-0s-voLOEbfuSFtsZv0mAnKZ7y6JnshWksl5SZc4hgHSa-KuIB7OihXpiI1aIpWqYIe2nP6rI4rUhrJIoO-GVkG5scA6Hxl4EkztX6pvLyqSADjJjhZkBQ7C901D9xphhcjhIueDN36YM7aIWczAraUdrveIoUh7QW8upuM?purpose=inline)

Intrinsic structure

[Radware Captcha Page](https://images.openai.com/static-rsc-4/SfM_4f4_U3ifJAoKIZxj1GY8O13SuytvwakXrPyBkc1IK52o5MueYVXn_-uDL56YJrxnsj0jH0PJYB9dyGQa77BX-dNH7Ka4RIaJT1Y4z_7Va_x4N7z6KvWt4pt5SPEQJP6DF_EcxFUwvcC39qmXJpKGcZM-zTrJIPSqYO12hWo?purpose=inline)

Synthetic Band 6

[SIMIO-continuum 1.2 documentation](https://images.openai.com/static-rsc-4/zxp709fVJeT_kAQEt7dfS57KxQDKs5Us3An7GvUBwLRdySQDtR4JmeQfEKz6vfNV1GkJUejPTUi6epU_3_feJqbbISXGxm8CtlZO6GCd0Wt73-JOzqTV4DBwRzloBRG4MkMWtgbpSkJxzt0QvkyjrYKNr6slyxNaQ_KM3l991fQ?purpose=inline)

Synthetic Band 3

Illustrative astronomical images, not outputs from the proposed model.

In the actual software these would be generated from the same physical model, with physical scaling and identical sky coordinates.

Alongside the maps, I would show radial intensity profiles, band-to-band spectral indices, optical depth profiles and beam information. A useful feature would be a toggle between intrinsic and observed brightness.

### Output B: Parameter recovery and degeneracy

This should be the main scientific output.

For every fitting experiment, display the recovered parameter distributions compared with the known input values.

| Parameter              | Output                                                 |
| ---------------------- | ------------------------------------------------------ |
| \\(\Sigma_d\\)         | Marginalized posterior, MAP/median, credible intervals |
| \\(a\_{\max}\\)        | Marginalized posterior and competing modes             |
| \\(T_d\\)              | Marginalized posterior                                 |
| Parameter correlations | Two-dimensional joint posterior plots                  |
| Fit quality            | Model-versus-observation plots and residuals           |
| Model dependence       | Differences between alternative fitting assumptions    |

Crucially, I would not rely on best-fit values alone.

Your existing experiments already show why: two significantly different grain sizes can produce competing posterior maxima.

The software should explicitly identify multimodal posterior distributions and report how much posterior probability is associated with each mode, without assuming every posterior is adequately summarized by one interval.

### Output C: Reliability maps

This would be my highest-priority feature after basic model recovery.

Rather than testing only one set of input parameters, users could request a grid of experiments.

For instance:

- \\(\Sigma_d\\): 0.01–10 g cm⁻²
- \\(a\_{\max}\\): 0.01–10 mm
- \\(T_d\\): fixed at 20 K initially
- Beam: 0.02″, 0.04″, 0.08″

For each combination, run a specified inference method and calculate the recovery performance.

Concept: interactive reliability heatmap

Illustrative results only — not calculated from dust emission simulations

Recovery biasCoverage

Mock heatmap showing the kind of parameter-space diagnostic the software could generate. Real results would be based on repeated recovery experiments.

For a reliability survey, I would calculate several complementary metrics:

| Metric                     | Scientific meaning                                                  |
| -------------------------- | ------------------------------------------------------------------- |
| Recovery bias              | How far the inferred parameter is from its true value               |
| Posterior width            | How precisely the parameter appears to be measured                  |
| Credible interval coverage | Whether reported uncertainties have correct statistical coverage    |
| Multimodality              | Whether distinct physical solutions remain possible                 |
| Prior sensitivity          | How much the inference depends on assumed priors                    |
| Failure rate               | Fraction of experiments that fail a user-defined accuracy criterion |

For example, credible interval coverage is especially useful: if nominal 68% posterior intervals contain the true parameter in substantially fewer than 68% of repeated simulated experiments, the inference may be overconfident. This interpretation should be evaluated under a clearly defined ensemble of true parameters and noise realizations, with matched-model and mismatched-model cases distinguished.

We should avoid compressing all these results into one arbitrary "reliability score." A model can be unbiased but very imprecise, or highly precise but systematically wrong.

### Output D: Which observation should I add?

This could eventually be the most useful feature for proposal preparation.

Suppose a user has Bands 3, 6 and 7 and finds a bimodal posterior for \\(a\_{\max}\\). The software could simulate adding Band 1, Band 2 or Band 9 under specified sensitivity and resolution assumptions.

It could then compare expected parameter uncertainty, bias, posterior multimodality, and the ability to distinguish competing models.

A future version could also estimate observing time using facility sensitivity information, with explicit assumptions about weather and configurations.

This needs to be done carefully: reducing posterior width does not necessarily mean reducing physical bias, especially if the inference model is incorrect.

## 4. Two distinct experimental workflows

I think we should design the software around two common workflows from the beginning.

## Workflow 1 — Explore a single physical model

Intended for understanding degeneracies and debugging the fitting procedure.

1. Enter the true values of \\(\Sigma_d\\), \\(a\_{\max}\\), and \\(T_d\\).
2. Select ALMA bands, beams and noise.
3. Generate synthetic images and their intensity profiles.
4. Specify fitting assumptions, parameter ranges and priors.
5. Run inference and inspect the posterior.
6. Change one setting and compare results side by side.

## Workflow 2 — Survey the recoverability of parameters

Intended for systematic experiments and eventually publications.

1. Select ranges of true parameters instead of single values.
2. Specify one or several observing configurations.
3. Run many experiments, optionally using multiple noise realizations.
4. Calculate posterior properties and recovery statistics.
5. Generate reliability maps and compare observing configurations.
6. Export reproducible results, figures and experiment metadata.

One useful addition would be an experiment comparison function. For example, you could open a previous beam-omitted result beside a beam-aware result and directly compare the posterior distributions, recovery bias and credible intervals.

## 5. What should we actually implement first?

I would avoid trying to build a complete 2D/3D radiative transfer and interferometry simulator in the first release.

There is a natural development sequence.

| Version                      | Main capability                                                               | Scientific purpose                            |
| ---------------------------- | ----------------------------------------------------------------------------- | --------------------------------------------- |
| 0.1 — Core physics           | Uniform slab, absorption-only emission, opacity tables, multi-band SED        | Reproduce intrinsic degeneracies              |
| 0.2 — Spatial effects        | Gaussian ring, 2D emission images, Gaussian beams, radial SED extraction      | Study beam dilution and mismatched resolution |
| 0.3 — Reliability survey     | Automated parameter grids, repeated noise experiments, bias and coverage maps | Quantify recovery reliability                 |
| 0.4 — Realistic observations | uv sampling, interferometric noise, calibration correlations                  | Evaluate ALMA-like observational effects      |
| 0.5 — Extended physics       | Scattering, temperature gradients, alternative opacities and model mismatch   | Test astrophysical assumptions                |
| 1.0 — Observation planning   | Band comparison, observing tradeoffs, validated recommendations               | Support scientific observing strategies       |

For the extended physics module, a package such as RADMC-3D could provide a higher-fidelity reference for dust scattering and radiative transfer.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.ita.uni-heidelberg.de\&sz=32)

radmc3d 2.0 documentation

&#x20;For the visibility module, GALARIO already provides Fourier-plane sampling of model images at specified uv coordinates, including an optional GPU implementation.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://galario.readthedocs.io\&sz=32)

galario latest documentation



I would use these as components or validation references, not attempt to rewrite their functionality.

## 6. A concrete first experiment

Because your current SED-fitting work has already uncovered useful degeneracy cases, we have an excellent starting point for testing the software.

I would begin with a particularly challenging parameter combination from your experiments:

Benchmark: High optical depth and unresolved structure

Proposed test

True surface density

# 2.5 g cm⁻²

True maximum grain size

# 0.1 mm

Synthesized beam

# 0.04″

Initial observations

# B3 + B6 + B7

Experiments to compare

- Absorption-only, intrinsic SED fitting with free temperature.
- Spatially convolved observations fitted without beam modelling.
- The same observations fitted with beam-aware modelling.
- Additional Band 1 or Band 9 observations.

We already have experience with this sort of situation, including cases in which beam-aware modelling improves \\(\Sigma_d\\) and \\(T_d\\) recovery without resolving the intrinsic \\(a\_{\max}\\) degeneracy.

That gives us a useful benchmark: the new software should reproduce the existing results under matched assumptions before adding anything more complicated.

I would then add an optically thinner case and one case with deliberately mismatched temperature or opacity assumptions.

## 7. Software architecture

My preferred design is to separate the scientific code entirely from the graphical interface.

```
mwrl/
├── physics/
│   ├── opacity.py
│   ├── dust_emission.py
│   └── disk_models.py
│
├── observation/
│   ├── beam.py
│   ├── noise.py
│   └── visibilities.py
│
├── inference/
│   ├── likelihood.py
│   ├── priors.py
│   └── fitting.py
│
├── experiments/
│   ├── single_run.py
│   ├── parameter_survey.py
│   └── benchmark.py
│
├── diagnostics/
│   ├── posterior.py
│   ├── reliability.py
│   └── visualization.py
│
├── interface/
│   └── dashboard.py
│
└── tests/
```

The scientific engine should be importable into Jupyter notebooks or ordinary Python scripts, independently of the dashboard.

For the interface, I would initially use Streamlit or Panel. For parameter surveys, we should also allow saving experiment configurations in YAML so that experiments can run on a server or workstation without the graphical interface.

There are several technical decisions worth emphasizing:

- Precompute and cache opacities. Interpolating opacity tables will generally be more efficient than calculating them at every likelihood evaluation.

- Preserve physical units. FITS images may use Jy/beam while the radiative transfer model calculates specific intensity; unit conversions need to be explicit. Astropy provides beam-area equivalencies for this purpose.&#x20;

  [image](https://www.google.com/s2/favicons?domain=https://docs.astropy.org\&sz=32)

  Astropy v8.0.1

- Separate images from likelihoods. A forward model may produce an image, but the likelihood might compare radial profiles, pixels with correlated noise, or complex visibilities.

- Support exact reproducibility. Record configurations, seeds, code versions, opacity tables and output files.

- Do not confuse numerical convergence with identifiability. An optimizer can converge successfully even when the inferred physical solution is wrong or non-unique.

## 8. The scientific feature I would prioritize most

Beyond being useful software, I see a potentially interesting research contribution in comparing two types of failure:

Intrinsic degeneracy

Two or more sets of physical parameters produce nearly indistinguishable emission even with ideal observations.

Improving angular resolution alone may not solve this.

Observation- or model-induced failure

Parameters become biased or poorly constrained because of beam convolution, incomplete uv sampling, noise, calibration errors or incorrect physical assumptions.

Better observations or more appropriate inference methods may reduce these errors.

MWRL could quantify how much of the recovery problem comes from each source, and whether proposed improvements actually help.

That seems particularly relevant to the conclusions emerging from your current beam-aware SED-fitting experiments.

## 9. Decisions I recommend for our first prototype

Before coding, these are the choices I would make.

Initial physical model

Uniform slab only — simplest validation

Gaussian ring plus uniform-slab benchmark — recommended

Flexible radial profiles from the beginning

First inference method

Grid-based posterior — recommended

MCMC from the beginning

Implement both initially

First observation simulator

Intrinsic intensity only

Gaussian beams and optional noise — recommended

Realistic uv sampling from the beginning

First user interface

Python API and Jupyter notebook — recommended

Interactive web dashboard first

Both from the beginning

Use these choices for the technical specification&#x20;

I particularly recommend a Gaussian ring with a grid-based posterior engine and Gaussian-beam simulation, while retaining a uniform-slab limit for validation.

This is complex enough to reproduce meaningful scientific results, including your current resolution-dependent degeneracies, but simple enough to test systematically. Once the engine works correctly, adding a GUI, uv-coverage experiments and more sophisticated physics becomes considerably easier.

The goal of v0.1 should not be an impressive-looking interface. It should be a scientifically validated engine that can generate a synthetic observation, recover its parameters, and explain why recovery succeeds or fails.