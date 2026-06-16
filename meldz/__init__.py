"""MELD: Bayesian multiple emission-line detection and redshift estimation."""

from meldz.model import (
    Hyperparams,
    R_MVN_CDF_OPTIONS,
    STRICT_MVN_CDF_OPTIONS,
    compute_alt_loge_point,
    compute_background_posterior,
    compute_null_model,
    estimate_delta_at_zeta,
    estimate_eta_at_zeta,
    estimate_sigma2,
    evaluate_param_grid_rows,
    fit_linedet_grid,
    hpd_grid_multimodal,
    load_hyperparams_from_fixture,
    make_alt_context,
    posterior_predictive_summary,
    sample_posterior_predictive,
    summarize_param_grid,
    truncated_mvn_mean,
)
from meldz.plotting import (
    plot_fitted_spectrum,
    plot_posterior_predictive,
    plot_redshift_posterior,
    plot_spectrum,
)

fit = fit_linedet_grid

__all__ = [
    "Hyperparams",
    "R_MVN_CDF_OPTIONS",
    "STRICT_MVN_CDF_OPTIONS",
    "compute_alt_loge_point",
    "compute_background_posterior",
    "compute_null_model",
    "estimate_delta_at_zeta",
    "estimate_eta_at_zeta",
    "estimate_sigma2",
    "evaluate_param_grid_rows",
    "fit",
    "fit_linedet_grid",
    "hpd_grid_multimodal",
    "load_hyperparams_from_fixture",
    "make_alt_context",
    "plot_fitted_spectrum",
    "plot_posterior_predictive",
    "plot_redshift_posterior",
    "plot_spectrum",
    "posterior_predictive_summary",
    "sample_posterior_predictive",
    "summarize_param_grid",
    "truncated_mvn_mean",
]
