"""Multiwavelength Reliability Lab (MWRL).

Given a true dust ring, a set of multi-band observations and an inference
model, how reliably are (Sigma_d, a_max, T) recovered?
"""
from .config import (
    ALMA_BANDS_GHZ,
    ExperimentConfig,
    Extraction,
    GridAxis,
    ImageGrid,
    InferenceConfig,
    ObservationBand,
    OpacityConfig,
    RingModel,
    load_config,
    save_config,
)
from .diagnostics.comparison import comparison_rows, fit_quality_rows
from .diagnostics.plots import (
    compare_posteriors,
    plot_corner,
    plot_observations,
    plot_optical_depth,
    plot_radial_profiles,
    plot_recovery,
    plot_reliability_map,
    plot_residuals,
    plot_spectral_index,
)
from .experiments.survey import (
    METRICS,
    SURVEY_PARAMETERS,
    SurveyAxis,
    SurveyConfig,
    SurveyResult,
    load_survey_config,
    run_survey,
)
from .inference.grid import FitResult, fit_grid, fit_grid_adaptive
from .io.results import load_run, save_run
from .observation.fast import ProfileData, simulate_profiles
from .observation.simulate import Simulation, simulate
from .physics.opacity import DUST_MODELS, DustModel, OpacityTable

__version__ = "0.2.0"

__all__ = [
    "ALMA_BANDS_GHZ",
    "DUST_MODELS",
    "DustModel",
    "ExperimentConfig",
    "Extraction",
    "FitResult",
    "GridAxis",
    "ImageGrid",
    "InferenceConfig",
    "ObservationBand",
    "OpacityConfig",
    "OpacityTable",
    "RingModel",
    "Simulation",
    "fit_grid",
    "METRICS",
    "SURVEY_PARAMETERS",
    "SurveyAxis",
    "SurveyConfig",
    "SurveyResult",
    "load_survey_config",
    "run_survey",
    "ProfileData",
    "simulate_profiles",
    "plot_reliability_map",
    "fit_grid_adaptive",
    "comparison_rows",
    "fit_quality_rows",
    "compare_posteriors",
    "plot_corner",
    "plot_observations",
    "plot_optical_depth",
    "plot_radial_profiles",
    "plot_recovery",
    "plot_residuals",
    "plot_spectral_index",
    "load_run",
    "save_run",
    "load_config",
    "save_config",
    "simulate",
]
