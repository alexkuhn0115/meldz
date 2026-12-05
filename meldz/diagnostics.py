"""Posterior predictive goodness-of-fit diagnostics."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import truncnorm

from meldz.model import (
    _require_total_effective_draws,
    _summarize_total_effective_draws,
    compute_alt_loge_point,
    compute_background_posterior,
    compute_null_model,
    covariance_diag,
    estimate_delta_at_zeta,
    make_alt_context,
    sample_posterior_predictive,
    sample_truncated_mvn_linear,
    truncated_eta_mean_from_alt_result,
)
from meldz.model_comparison import fit_four_models, make_nuisance_hyperparams


# Fitting and predictive checks


def fit_and_check(
    y,
    hyperparams,
    zeta_grid,
    delta_grid,
    *,
    n_ppc_draws=1000,
    ppc_seed=1,
    ppc_model="selected",
    ppc_require_full_eta_ess=True,
    segment_labels=None,
    **fit_kwargs,
):
    """Fit all four models and check the selected or specified component."""
    if int(fit_kwargs.get("cov_case", 1)) != 1:
        raise ValueError("posterior predictive diagnostics support only cov_case=1")
    fit_result = fit_four_models(
        y,
        hyperparams,
        zeta_grid,
        delta_grid,
        **fit_kwargs,
    )
    diagnostics = posterior_predictive_check(
        y,
        hyperparams,
        fit_result,
        model=ppc_model,
        n_draws=n_ppc_draws,
        seed=ppc_seed,
        delta_grid=delta_grid,
        delta_prior_weights=fit_kwargs.get("delta_prior_weights"),
        segment_labels=segment_labels,
        cov_case=fit_kwargs.get("cov_case", 1),
        require_full_eta_ess=ppc_require_full_eta_ess,
    )
    return {"fit": fit_result, "diagnostics": diagnostics}


def sample_four_model_predictive(
    y,
    hyperparams,
    fit_result,
    *,
    component="modal",
    delta_grid=None,
    delta_prior_weights=None,
    n_draws=5000,
    seed=1,
    minimum_effective_draws=1000,
    mvn_cdf_options=None,
):
    """Sample a specified component of a completed four-model fit.

    The modal component is selected by posterior model probability, independently
    of the reporting cutoff. The returned mean and replicated observations are
    on the original flux scale, including when sampling the negative feature.
    """
    y = np.asarray(y, float)
    if component == "modal":
        component = fit_result["selected_model"]
    if component not in {"MB", "MF", "MD", "MZ"}:
        raise ValueError("component must be modal, MB, MF, MD or MZ")
    if fit_result.get("cov_case", 1) != 1:
        raise ValueError("four-model predictive sampling currently supports cov_case=1 only")

    # Reflect dips so the positive-feature calculation can be reused.
    reflected = component == "MD"
    response = y
    hp = hyperparams
    if reflected:
        response = -y
        hp = replace(hyperparams, a0=-hyperparams.a0, a1=-hyperparams.a1)

    # Draw the background, including linked emission lines only under MZ.
    result = dict(fit_result)
    result["sigma2_null"] = result["sigma2_alt"] = result["sigma2"]
    base_model = "MZ" if component == "MZ" else "MB"
    sampled = sample_model_posterior_predictive(
        response,
        hp,
        result,
        model=base_model,
        delta_grid=delta_grid,
        delta_prior_weights=delta_prior_weights,
        n_draws=n_draws,
        seed=seed,
        require_full_eta_ess=False,
    )

    # Add the free feature for MF or the reflected MD calculation.
    if component in {"MF", "MD"}:
        feature_key = "dip_feature" if reflected else "positive_feature"
        _add_free_feature_draws(
            sampled,
            response,
            hp,
            result,
            feature=fit_result[feature_key],
            n_draws=n_draws,
            seed=seed,
            mvn_cdf_options=mvn_cdf_options,
        )

    effective = float(sampled.get("eta_effective_draws", n_draws))
    if effective < minimum_effective_draws:
        raise RuntimeError(
            f"posterior sampling effective draws {effective:.1f} "
            f"below requested {minimum_effective_draws}"
        )

    # Return dip draws on the observed flux scale.
    if reflected:
        for key in ("m", "y_tilde", "alpha", "beta"):
            if sampled.get(key) is not None:
                sampled[key] = -sampled[key]
    sampled["component"] = component
    sampled["eta_effective_draws"] = effective
    return sampled


def posterior_predictive_check(
    y,
    hyperparams,
    fit_result,
    *,
    model="selected",
    n_draws=1000,
    seed=1,
    delta_grid=None,
    delta_prior_weights=None,
    segment_labels=None,
    local_threshold=0.05,
    required_run_length=5,
    cov_case=1,
    require_full_eta_ess=True,
):
    """Run global and wavelength-local posterior predictive checks."""
    if model not in {"selected", "MB", "MF", "MD", "MZ"}:
        raise ValueError("model must be 'selected', 'MB', 'MF', 'MD', or 'MZ'")
    if int(cov_case) != 1:
        raise ValueError("posterior predictive diagnostics support only cov_case=1")
    selected_model = fit_result["selected_model"] if model == "selected" else model
    sampled = sample_four_model_predictive(
        y,
        hyperparams,
        fit_result,
        component=selected_model,
        n_draws=n_draws,
        seed=seed,
        delta_grid=delta_grid,
        delta_prior_weights=delta_prior_weights,
        minimum_effective_draws=n_draws if require_full_eta_ess else 0,
    )
    diagnostic = summarize_posterior_predictive(
        y,
        sampled["m"],
        sampled["y_tilde"],
        sampled["predictive_sd"],
        wavelengths=hyperparams.lambdas,
        segment_labels=segment_labels,
        local_threshold=local_threshold,
        required_run_length=required_run_length,
    )
    summary = dict(diagnostic["summary"])
    summary.update(
        {
            "selected_model": selected_model,
            "seed": int(seed),
            "n_draws": int(n_draws),
            "eta_effective_draws": float(
                sampled.get("eta_effective_draws", n_draws)
            ),
            "eta_raw_draws": int(sampled.get("eta_raw_draws", n_draws)),
            "eta_ess_requirement_met": bool(
                sampled.get("eta_ess_requirement_met", True)
            ),
        }
    )
    return {
        "summary": summary,
        "wavelength": diagnostic["wavelength"],
        "draws": sampled,
    }


# Predictive summaries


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
    labels_were_supplied = segment_labels is not None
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
    block_ids = _contiguous_block_ids(wavelengths, segment_labels)
    longest = 0
    for block in np.unique(block_ids):
        longest = max(longest, _longest_true_run(low[block_ids == block]))

    output_segments = segment_labels if labels_were_supplied else block_ids

    wavelength = pd.DataFrame(
        {
            "segment": output_segments,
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


# Conditional sampling helper


def _add_free_feature_draws(
    sampled,
    y,
    hyperparams,
    fit_result,
    *,
    feature,
    n_draws,
    seed,
    mvn_cdf_options,
):
    """Add sampled feature means to background draws and regenerate observations."""
    grid = feature["parameter_grid"]
    log_weights = grid.log_joint.to_numpy()
    weights = np.exp(log_weights - logsumexp(log_weights))
    rng = np.random.default_rng(seed + 1)
    chosen = rng.choice(len(grid), size=n_draws, p=weights)

    sigma2 = fit_result["sigma2"]
    background = compute_null_model(y, hyperparams, sigma2=sigma2, cov_case=1)
    context = make_alt_context(y, hyperparams, background, sigma2)
    for index in np.unique(chosen):
        rows = np.flatnonzero(chosen == index)
        point = grid.iloc[index]
        feature_hp = make_nuisance_hyperparams(
            hyperparams,
            location=float(point.mu),
            amplitude_location=fit_result.get("nuisance_amplitude_location", 0.1),
            amplitude_scale=fit_result.get("nuisance_amplitude_scale", 0.05),
        )
        posterior = compute_alt_loge_point(
            y,
            feature_hp,
            zeta=0.0,
            delta=float(point.delta),
            null_model=background,
            sigma2=sigma2,
            alt_context=context,
            mvn_cdf_options=mvn_cdf_options,
        )
        mean = float(np.asarray(posterior["mean_post"]).item())
        sd = float(np.sqrt(np.asarray(posterior["Sigma_post"]).item()))
        amplitude = truncnorm.rvs(
            -mean / sd,
            np.inf,
            loc=mean,
            scale=sd,
            size=len(rows),
            random_state=rng,
        )
        sampled["m"][rows] += amplitude[:, None] * posterior["W"][:, 0]

    sampled["y_tilde"] = sampled["m"] + rng.normal(
        scale=sampled["predictive_sd"], size=sampled["m"].shape,
    )


def sample_model_posterior_predictive(
    y,
    hyperparams,
    fit_result,
    *,
    model,
    n_draws=1000,
    seed=1,
    delta_grid=None,
    delta_prior_weights=None,
    cov_case=1,
    require_full_eta_ess=True,
):
    """Draw replicated spectra under one fitted MELDz model."""
    if model not in {"MB", "MZ"}:
        raise ValueError("model must be 'MB' or 'MZ'")
    if int(cov_case) != 1:
        raise ValueError("posterior predictive diagnostics support only cov_case=1")
    if int(n_draws) < 1:
        raise ValueError("n_draws must be positive")
    y = np.asarray(y, dtype=float)
    variance_key = "sigma2_null" if model == "MB" else "sigma2_alt"
    sigma2 = float(
        fit_result[variance_key]
        if variance_key in fit_result
        else fit_result["sigma2"]
    )
    predictive_sd = np.sqrt(covariance_diag(hyperparams, sigma2, cov_case))
    if model == "MZ" and "param_grid" in fit_result:
        sampled = sample_posterior_predictive(
            y,
            hyperparams,
            fit_result,
            n=int(n_draws),
            seed=seed,
            require_full_eta_ess=require_full_eta_ess,
        )
        return {
            "model": model,
            "predictive_sd": predictive_sd,
            **sampled,
        }

    rng = np.random.default_rng(seed)
    null_model = compute_null_model(
        y,
        hyperparams,
        sigma2=sigma2,
        cov_case=cov_case,
    )
    background = compute_background_posterior(hyperparams, null_model)
    alpha = rng.normal(
        loc=background["alpha_hat"],
        scale=np.sqrt(background["alpha_var"]),
        size=int(n_draws),
    )
    beta = rng.multivariate_normal(
        background["beta_hat"],
        background["beta_var"],
        size=int(n_draws),
    )
    means = alpha[:, None] + beta @ null_model["X_perp"].T
    if model == "MB":
        y_tilde = means + rng.normal(scale=predictive_sd, size=means.shape)
        return {
            "model": model,
            "y_tilde": y_tilde,
            "m": means,
            "predictive_sd": predictive_sd,
            "alpha": alpha,
            "beta": beta,
            "eta": None,
            "zeta": None,
            "delta": None,
        }

    if delta_grid is None:
        raise ValueError("delta_grid is required when param_grid is unavailable")
    delta_grid = np.asarray(delta_grid, dtype=float)
    if delta_grid.ndim != 1 or delta_grid.size == 0:
        raise ValueError("delta_grid must be a nonempty vector")
    posterior = fit_result.get("zeta_posterior")
    if not isinstance(posterior, pd.DataFrame):
        raise ValueError("fit_result must contain a zeta_posterior DataFrame")
    if not {"zeta", "post_weight"}.issubset(posterior.columns):
        raise ValueError("zeta_posterior must contain zeta and post_weight")
    zeta_values = posterior["zeta"].to_numpy(float)
    zeta_weights = posterior["post_weight"].to_numpy(float)
    if (
        not np.isfinite(zeta_values).all()
        or not np.isfinite(zeta_weights).all()
        or np.any(zeta_weights < 0.0)
        or np.sum(zeta_weights) <= 0.0
    ):
        raise ValueError("zeta posterior values and weights must be finite and valid")
    zeta_weights = zeta_weights / np.sum(zeta_weights)
    sampled_zeta = rng.choice(
        zeta_values,
        size=int(n_draws),
        replace=True,
        p=zeta_weights,
    )
    sampled_delta = np.empty(int(n_draws), dtype=float)
    for zeta in np.unique(sampled_zeta):
        indices = np.where(sampled_zeta == zeta)[0]
        delta_summary = estimate_delta_at_zeta(
            y,
            hyperparams,
            zeta=float(zeta),
            delta_grid=delta_grid,
            null_model=null_model,
            sigma2=sigma2,
            delta_prior_weights=delta_prior_weights,
        )
        sampled_delta[indices] = rng.choice(
            delta_grid,
            size=len(indices),
            replace=True,
            p=delta_summary["delta_weights"],
        )

    alt_context = make_alt_context(y, hyperparams, null_model, sigma2)
    eta = [None] * int(n_draws)
    eta_sampling = []
    signal_means = np.empty_like(means)
    sampled_grid = pd.DataFrame({"zeta": sampled_zeta, "delta": sampled_delta})
    grouped = sampled_grid.groupby(["zeta", "delta"], sort=False).indices
    for (zeta, delta), indices in grouped.items():
        alt = compute_alt_loge_point(
            y,
            hyperparams,
            zeta=float(zeta),
            delta=float(delta),
            null_model=null_model,
            sigma2=sigma2,
            alt_context=alt_context,
        )
        curr_eta, sampling_summary = sample_truncated_mvn_linear(
            rng,
            alt["mean_post"],
            alt["Sigma_post"],
            alt["D"],
            alt["d"],
            n=len(indices),
            fallback_initial=lambda alt=alt: truncated_eta_mean_from_alt_result(
                alt
            )[0],
            return_sampling_summary=True,
        )
        eta_sampling.append(
            {
                "zeta": float(zeta),
                "delta": float(delta),
                "n_requested": int(len(indices)),
                **sampling_summary,
            }
        )
        for local_index, draw_index in enumerate(indices):
            eta[draw_index] = curr_eta[local_index]
            signal_means[draw_index] = alt["W"] @ curr_eta[local_index]

    sampling_quality = _summarize_total_effective_draws(
        eta_sampling,
        n_draws,
    )
    if require_full_eta_ess:
        _require_total_effective_draws(eta_sampling, n_draws)
    means = means + signal_means
    y_tilde = means + rng.normal(scale=predictive_sd, size=means.shape)
    return {
        "model": model,
        "y_tilde": y_tilde,
        "m": means,
        "predictive_sd": predictive_sd,
        "alpha": alpha,
        "beta": beta,
        "eta": eta,
        "zeta": sampled_zeta,
        "delta": sampled_delta,
        "eta_sampling": eta_sampling,
        "eta_effective_draws": sampling_quality["effective_draws"],
        "eta_raw_draws": sampling_quality["raw_draws"],
        "eta_ess_requirement_met": sampling_quality["requirement_met"],
    }


# Wavelength and run-length helpers


def _longest_true_run(values):
    longest = 0
    current = 0
    for value in np.asarray(values, dtype=bool):
        current = current + 1 if value else 0
        longest = max(longest, current)
    return int(longest)


def _contiguous_block_ids(wavelengths, segment_labels, gap_factor=5.0):
    """Identify contiguous wavelength blocks without joining repeated labels."""
    wavelengths = np.asarray(wavelengths, dtype=float)
    segment_labels = np.asarray(segment_labels)
    n_cells = wavelengths.size
    block_ids = np.zeros(n_cells, dtype=int)
    if n_cells < 2:
        return block_ids

    spacing = np.diff(wavelengths)
    positive_spacing = spacing[np.isfinite(spacing) & (spacing > 0.0)]
    typical_spacing = (
        float(np.median(positive_spacing)) if positive_spacing.size else np.inf
    )
    block = 0
    for index in range(1, n_cells):
        label_changed = segment_labels[index] != segment_labels[index - 1]
        wavelength_gap = (
            not np.isfinite(spacing[index - 1])
            or spacing[index - 1] <= 0.0
            or spacing[index - 1] > float(gap_factor) * typical_spacing
        )
        if label_changed or wavelength_gap:
            block += 1
        block_ids[index] = block
    return block_ids
