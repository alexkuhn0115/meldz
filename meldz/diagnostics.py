"""Posterior predictive goodness-of-fit diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def residual_discrepancies(residuals):
    """Compute the manuscript discrepancy statistics for residual draws."""
    residuals = np.asarray(residuals, dtype=float)
    if residuals.ndim != 2 or residuals.shape[1] == 0:
        raise ValueError("residuals must be a nonempty draws-by-cells matrix")
    if not np.isfinite(residuals).all():
        raise ValueError("residuals must be finite")
    return {
        "mse": np.mean(residuals**2, axis=1),
        "max": np.max(np.abs(residuals), axis=1),
        "mad": np.median(np.abs(residuals), axis=1),
    }


def _longest_true_run(values):
    longest = 0
    current = 0
    for value in np.asarray(values, dtype=bool):
        current = current + 1 if value else 0
        longest = max(longest, current)
    return int(longest)


def summarize_posterior_predictive(
    y,
    m,
    y_tilde,
    predictive_sd,
    *,
    wavelengths=None,
    segment_labels=None,
    local_threshold=0.05,
    required_run_length=5,
    interval=(0.025, 0.975),
):
    """Summarize global and wavelength-local posterior predictive checks."""
    y = np.asarray(y, dtype=float)
    m = np.asarray(m, dtype=float)
    y_tilde = np.asarray(y_tilde, dtype=float)
    predictive_sd = np.asarray(predictive_sd, dtype=float)
    if y.ndim != 1 or y.size == 0:
        raise ValueError("y must be a nonempty vector")
    if m.ndim != 2 or y_tilde.shape != m.shape or m.shape[1] != y.size:
        raise ValueError("m and y_tilde must be draws-by-cells matrices matching y")
    if m.shape[0] == 0:
        raise ValueError("at least one posterior predictive draw is required")
    if predictive_sd.shape != y.shape or np.any(predictive_sd <= 0.0):
        raise ValueError("predictive_sd must be positive and match y")
    arrays = (y, m, y_tilde, predictive_sd)
    if any(not np.isfinite(value).all() for value in arrays):
        raise ValueError("posterior predictive inputs must be finite")
    if not 0.0 <= float(local_threshold) <= 1.0:
        raise ValueError("local_threshold must lie in [0, 1]")
    if int(required_run_length) < 1:
        raise ValueError("required_run_length must be positive")
    lower, upper = (float(value) for value in interval)
    if not 0.0 <= lower < upper <= 1.0:
        raise ValueError("interval must contain two increasing probabilities")

    n_draws, n_cells = m.shape
    wavelengths = (
        np.arange(n_cells, dtype=float)
        if wavelengths is None
        else np.asarray(wavelengths, dtype=float)
    )
    segment_labels = (
        np.zeros(n_cells, dtype=int)
        if segment_labels is None
        else np.asarray(segment_labels)
    )
    if wavelengths.shape != y.shape or segment_labels.shape != y.shape:
        raise ValueError("wavelengths and segment_labels must match y")
    if not np.isfinite(wavelengths).all():
        raise ValueError("wavelengths must be finite")

    observed = (y[None, :] - m) / predictive_sd[None, :]
    replicated = (y_tilde - m) / predictive_sd[None, :]
    observed_stats = residual_discrepancies(observed)
    replicated_stats = residual_discrepancies(replicated)
    global_ppp = {
        name: float(np.mean(replicated_stats[name] >= observed_stats[name]))
        for name in ("mse", "max", "mad")
    }
    local_ppp = np.mean(np.abs(replicated) >= np.abs(observed), axis=0)
    low = local_ppp <= float(local_threshold)
    longest = 0
    for segment in pd.unique(segment_labels):
        longest = max(longest, _longest_true_run(low[segment_labels == segment]))

    wavelength = pd.DataFrame(
        {
            "segment": segment_labels,
            "wavelength": wavelengths,
            "flux": y,
            "predictive_mean": np.mean(y_tilde, axis=0),
            "predictive_median": np.median(y_tilde, axis=0),
            "predictive_lower": np.quantile(y_tilde, lower, axis=0),
            "predictive_upper": np.quantile(y_tilde, upper, axis=0),
            "standardized_residual": (y - np.mean(m, axis=0)) / predictive_sd,
            "local_ppp": local_ppp,
        }
    )
    return {
        "summary": {
            "n_draws": int(n_draws),
            "ppp_mse": global_ppp["mse"],
            "ppp_max": global_ppp["max"],
            "ppp_mad": global_ppp["mad"],
            "min_local_ppp": float(np.min(local_ppp)),
            "n_low_local_ppp": int(np.sum(low)),
            "longest_low_ppp_run": int(longest),
            "poor_fit": bool(longest >= int(required_run_length)),
            "local_threshold": float(local_threshold),
            "required_run_length": int(required_run_length),
        },
        "wavelength": wavelength,
    }
