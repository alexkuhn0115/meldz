"""MELDz: Bayesian multiple emission-line detection and redshift estimation."""

__version__ = "0.2.0"

# Numerical inference
from meldz.model import (
    Hyperparams,
    DEFAULT_MVN_CDF_OPTIONS,
    STRICT_MVN_CDF_OPTIONS,
    THREE_SIGMA_CRED_MASS,
    active_line_intensities,
    compute_alt_loge_point,
    compute_background_posterior,
    compute_null_model,
    estimate_delta_at_zeta,
    estimate_eta_at_zeta,
    estimate_null_sigma2,
    estimate_sigma2,
    evaluate_param_grid_rows,
    fit_linedet_grid,
    hpd_grid_multimodal,
    make_alt_context,
    sample_posterior_parameters,
    sample_posterior_predictive,
    summarize_param_grid,
    truncated_mvn_mean,
)
# Input preparation
from meldz.io import (
    PASSAGE_PAR028_FILTER_INTERVALS_UM,
    load_prepared_spectrum,
    object_id_from_jwst_dat,
    observed_intervals_from_filters,
    prepare_grizli_spec1d_batch,
    prepare_jwst_dat_batch,
    read_grizli_spec1d,
    read_jwst_dat,
    read_redshift_table,
)
# Predictive checks
from meldz.diagnostics import (
    fit_and_check,
    sample_four_model_predictive,
    posterior_predictive_check,
    residual_discrepancies,
    summarize_posterior_predictive,
)
# Four-model comparison
from meldz.model_comparison import fit_four_models
# Quadrature rules
from meldz.quadrature import uniform_gauss_legendre_rule, uniform_midpoint_rule
# Plotting
from meldz.plotting import (
    plot_fitted_spectrum,
    plot_eta_activation,
    plot_mode_corners,
    plot_posterior_corner,
    plot_posterior_predictive,
    plot_posterior_predictive_diagnostics,
    plot_predictive_spectrum,
    plot_redshift_summary,
    plot_residual_diagnostics,
    plot_redshift_posterior,
    plot_redshift_eta_summary,
    plot_spectrum,
    use_plot_style,
)
# Model setup
from meldz.presets import (
    JWSTSetup,
    build_jwst_setup,
)

fit = fit_four_models

__all__ = [
    # Main workflow
    "fit",
    "fit_four_models",
    "build_jwst_setup",
    "JWSTSetup",
    "Hyperparams",
    # Input preparation
    "read_grizli_spec1d",
    "prepare_grizli_spec1d_batch",
    "observed_intervals_from_filters",
    "load_prepared_spectrum",
    "PASSAGE_PAR028_FILTER_INTERVALS_UM",
    # Predictive checks
    "fit_and_check",
    "sample_four_model_predictive",
    "posterior_predictive_check",
    "residual_discrepancies",
    "summarize_posterior_predictive",
    # Plotting
    "use_plot_style",
    "plot_spectrum",
    "plot_fitted_spectrum",
    "plot_redshift_summary",
    "plot_redshift_posterior",
    "plot_predictive_spectrum",
    "plot_residual_diagnostics",
    "plot_posterior_predictive",
    "plot_posterior_predictive_diagnostics",
    "plot_eta_activation",
    "plot_redshift_eta_summary",
    "plot_posterior_corner",
    "plot_mode_corners",
    # Numerical inference
    "DEFAULT_MVN_CDF_OPTIONS",
    "STRICT_MVN_CDF_OPTIONS",
    "THREE_SIGMA_CRED_MASS",
    "fit_linedet_grid",
    "active_line_intensities",
    "compute_alt_loge_point",
    "compute_background_posterior",
    "compute_null_model",
    "estimate_delta_at_zeta",
    "estimate_eta_at_zeta",
    "estimate_null_sigma2",
    "estimate_sigma2",
    "evaluate_param_grid_rows",
    "hpd_grid_multimodal",
    "make_alt_context",
    "sample_posterior_parameters",
    "sample_posterior_predictive",
    "summarize_param_grid",
    "truncated_mvn_mean",
    "uniform_gauss_legendre_rule",
    "uniform_midpoint_rule",
    # Older text-format input
    "object_id_from_jwst_dat",
    "prepare_jwst_dat_batch",
    "read_jwst_dat",
    "read_redshift_table",
]
