from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from meldz.model import compute_phi_matrix, get_active


def _get_pyplot():
    import matplotlib.pyplot as plt

    return plt


def use_plot_style():
    """Use the paper's serif typography and uncluttered axes for subsequent plots.

    This explicitly updates Matplotlib's rcParams for the current session.
    Plotting functions still return figures and axes for further customization.
    """
    plt = _get_pyplot()
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIX Two Text", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "axes.grid": False,
        "pdf.fonttype": 42,
    })


def _as_frame(data):
    if isinstance(data, pd.DataFrame):
        return data.copy()
    return pd.DataFrame(data)


def _resolve_column(frame, candidates, explicit, label):
    if explicit is not None:
        if explicit not in frame.columns:
            raise ValueError(f"{label} column '{explicit}' is not present")
        return explicit
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate
    raise ValueError(f"could not find {label} column; tried {candidates}")


def _contiguous_segments(x, gap_factor):
    if x.size <= 1:
        return [np.arange(x.size)]
    dx = np.diff(x)
    positive_dx = dx[dx > 0.0]
    if positive_dx.size == 0:
        return [np.arange(x.size)]
    typical_dx = np.median(positive_dx)
    breaks = np.where(dx > gap_factor * typical_dx)[0] + 1
    return np.split(np.arange(x.size), breaks)


def _binned_step_xy(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size == 0:
        return x, y
    if x.size == 1:
        half_width = 0.5
        edges = np.array([x[0] - half_width, x[0] + half_width])
    else:
        mids = 0.5 * (x[:-1] + x[1:])
        left = x[0] - 0.5 * (x[1] - x[0])
        right = x[-1] + 0.5 * (x[-1] - x[-2])
        edges = np.concatenate(([left], mids, [right]))
    x_step = np.repeat(edges, 2)[1:-1]
    y_step = np.repeat(y, 2)
    return x_step, y_step


def plot_spectrum(
    data,
    wavelength_col="wavelength",
    flux_col="flux",
    error_col=None,
    error_scale=2.0,
    show_errors=True,
    gap_factor=5.0,
    ax=None,
):
    frame = _as_frame(data).sort_values(wavelength_col)
    err_col = None
    if show_errors:
        err_col = _resolve_column(frame, ("err", "error", "flux_error"), error_col, "error")

    plt = _get_pyplot()
    if ax is None:
        fig, ax = plt.subplots(figsize=(8.0, 4.0))
    else:
        fig = ax.figure

    x = frame[wavelength_col].to_numpy(float)
    y = frame[flux_col].to_numpy(float)
    if show_errors:
        err = frame[err_col].to_numpy(float)
        ax.errorbar(
            x, y, yerr=error_scale * err, fmt="none",
            ecolor="0.7", elinewidth=0.6, capsize=0, zorder=1,
        )

    segments = _contiguous_segments(x, gap_factor)

    for idx in segments:
        x_flux, y_flux = _binned_step_xy(x[idx], y[idx])
        ax.plot(x_flux, y_flux, color="0.45", linewidth=0.8, zorder=2)
    ax.set_xlabel(r"Observed wavelength ($\mu$m)")
    ax.set_ylabel("Extracted flux")
    fig.tight_layout()
    return fig, ax


def plot_redshift_posterior(posterior, zeta_col="zeta", weight_col="post_weight", ax=None):
    frame = _as_frame(posterior).sort_values(zeta_col)
    weights = frame[weight_col].to_numpy(float)
    total = np.sum(weights)
    if total <= 0.0:
        raise ValueError("posterior weights must sum to a positive value")
    weights = weights / total

    plt = _get_pyplot()
    if ax is None:
        fig, ax = plt.subplots(figsize=(7.8, 3.8))
    else:
        fig = ax.figure

    zeta = frame[zeta_col].to_numpy(float)
    ax.plot(zeta, weights, color="black", linewidth=1.0)
    ax.set_xlabel("Redshift")
    ax.set_ylabel("Posterior probability")
    ymax = float(np.max(weights))
    ax.set_ylim(bottom=-0.004 * max(1.0, ymax), top=max(0.01, ymax * 1.08))
    return fig, ax


def plot_redshift_summary(fit_result, zoom_half_width=0.03):
    """Show the full conditional redshift posterior and a view near its MAP.

    Gray bands mark the connected HPD intervals. Probabilities are grid-cell
    masses, conditional on the redshift-linked emission-line model.
    """
    plt = _get_pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax in axes:
        plot_redshift_posterior(fit_result["zeta_posterior"], ax=ax)
        ax.set_ylabel("Conditional posterior probability")
        for interval in fit_result["hpd_set"].itertuples():
            ax.axvspan(interval.lower, interval.upper, color="0.9", zorder=-1)
    axes[0].set_title("Full redshift range")
    z_map = fit_result["zeta_hat"]
    axes[1].set_xlim(z_map - zoom_half_width, z_map + zoom_half_width)
    axes[1].set_title("Near the MAP redshift")
    fig.tight_layout()
    return fig, axes


def plot_posterior_odds_sensitivity(
    sensitivity,
    prior_col="prior_prob_alt",
    log_bf_col="log_BF",
    log_odds_col="log_posterior_odds",
    default_prior_prob_alt=None,
    prior_min=0.0,
    prior_max=0.5,
    ax=None,
):
    frame = _as_frame(sensitivity).sort_values(prior_col)
    if frame.empty:
        raise ValueError("sensitivity table must contain at least one row")

    plt = _get_pyplot()
    if ax is None:
        fig, ax = plt.subplots(figsize=(8.4, 4.2))
    else:
        fig = ax.figure

    log_bf = float(frame[log_bf_col].iloc[0])
    visible = frame.loc[
        (frame[prior_col].astype(float) >= prior_min)
        & (frame[prior_col].astype(float) <= prior_max)
    ].copy()
    if visible.empty:
        raise ValueError("no sensitivity rows fall inside the requested prior range")

    prior = visible[prior_col].to_numpy(float)
    log_odds = visible[log_odds_col].to_numpy(float)
    detected = visible["detected"].to_numpy(bool)

    if log_bf >= 0.0:
        exp_neg_log_bf = np.exp(-log_bf)
        crossing_prior = exp_neg_log_bf / (1.0 + exp_neg_log_bf)
    else:
        crossing_prior = 1.0 / (1.0 + np.exp(log_bf))

    ax.plot(prior, log_odds, color="black", linewidth=1.7, label="log posterior odds")
    ax.axhline(0.0, color="0.25", linewidth=1.0, linestyle="--", label="decision boundary")
    if np.any(detected):
        ax.fill_between(
            prior,
            0.0,
            log_odds,
            where=detected,
            color="0.84",
            alpha=0.85,
            interpolate=True,
            label="detected",
        )
    if default_prior_prob_alt is not None:
        ax.axvline(
            float(default_prior_prob_alt),
            color="0.05",
            linestyle=":",
            linewidth=1.4,
            label="default prior",
        )
        default_summary = frame.iloc[
            np.argmin(np.abs(frame[prior_col].to_numpy(float) - float(default_prior_prob_alt)))
        ]
        ax.scatter(
            [float(default_prior_prob_alt)],
            [float(default_summary[log_odds_col])],
            color="black",
            s=28,
            zorder=3,
        )
    if prior_min <= crossing_prior <= prior_max:
        ax.axvline(
            crossing_prior,
            color="0.68",
            linestyle="-",
            linewidth=0.8,
            label="crossing prior",
        )

    tick_cross = prior_min if crossing_prior < prior_min else crossing_prior
    base_ticks = np.linspace(prior_min, prior_max, 6)
    if default_prior_prob_alt is not None:
        base_ticks = np.append(base_ticks, float(default_prior_prob_alt))
    tick_values = sorted({round(float(tick), 3) for tick in np.append(base_ticks, tick_cross)})
    tick_labels = []
    suppress_min_label = (
        prior_min <= crossing_prior <= prior_max
        and crossing_prior > prior_min
        and crossing_prior - prior_min < 0.015
    )
    for tick in tick_values:
        if abs(tick - tick_cross) < 5.0e-4 and not np.any(np.isclose(tick, base_ticks)):
            tick_labels.append(f"{tick:.3f}".rstrip("0").rstrip("."))
        elif suppress_min_label and abs(tick - prior_min) < 5.0e-4:
            tick_labels.append("")
        else:
            tick_labels.append(f"{tick:.1f}")
    ax.set_xticks(tick_values)
    ax.set_xticklabels(tick_labels)
    if default_prior_prob_alt is not None:
        for label, tick in zip(ax.get_xticklabels(), tick_values):
            if abs(tick - float(default_prior_prob_alt)) < 5.0e-4:
                label.set_fontweight("bold")

    ax.set_xlabel("Prior probability of signal")
    ax.set_ylabel("Log posterior odds")
    ax.set_xlim(prior_min, prior_max)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 0.96), borderaxespad=0)
    return fig, ax


def plot_posterior_predictive(
    summary,
    wavelength_col="wavelength",
    flux_col="flux",
    median_col="median",
    lower_col="lower",
    upper_col="upper",
    segment_col="segment",
    interval_color="0.70",
    median_color="0.15",
    point_color="0.45",
    point_alpha=0.7,
    point_edgecolor="none",
    observed_style="step",
    ax=None,
):
    if observed_style not in {"points", "step"}:
        raise ValueError("observed_style must be 'points' or 'step'")
    frame = _as_frame(summary).sort_values(wavelength_col)

    plt = _get_pyplot()
    if ax is None:
        fig, ax = plt.subplots(figsize=(8.0, 4.0))
    else:
        fig = ax.figure

    groups = frame.groupby(segment_col, sort=True) if segment_col in frame.columns else [(0, frame)]
    for _segment, group in groups:
        ax.fill_between(
            group[wavelength_col].to_numpy(float),
            group[lower_col].to_numpy(float),
            group[upper_col].to_numpy(float),
            color=interval_color,
            alpha=0.6,
            linewidth=0,
        )
        ax.plot(
            group[wavelength_col].to_numpy(float),
            group[median_col].to_numpy(float),
            color=median_color,
            linewidth=1.1,
        )
    if observed_style == "points":
        ax.scatter(
            frame[wavelength_col].to_numpy(float),
            frame[flux_col].to_numpy(float),
            color=point_color,
            edgecolors=point_edgecolor,
            alpha=point_alpha,
            s=18,
            zorder=3,
        )
    else:
        for _segment, group in groups:
            x_flux, y_flux = _binned_step_xy(
                group[wavelength_col].to_numpy(float),
                group[flux_col].to_numpy(float),
            )
            ax.plot(x_flux, y_flux, color=point_color, linewidth=0.7, zorder=3)
    ax.set_xlabel(r"Observed wavelength ($\mu$m)")
    ax.set_ylabel("Extracted flux")
    return fig, ax


def plot_predictive_spectrum(data, draws, ax=None):
    """Plot observed flux, predictive medians, and pointwise 95% predictive bands.

    ``draws`` is returned by sample_four_model_predictive. Filter labels keep
    the wavelength regions separate; otherwise gaps are inferred from spacing.
    """
    frame = _as_frame(data).reset_index(drop=True)
    replicated = np.asarray(draws["y_tilde"], dtype=float)
    summary = frame[["wavelength", "flux"]].copy()
    summary["median"] = np.median(replicated, axis=0)
    summary["lower"] = np.quantile(replicated, 0.025, axis=0)
    summary["upper"] = np.quantile(replicated, 0.975, axis=0)
    if "filter" in frame:
        summary["segment"] = frame["filter"]
    else:
        summary["segment"] = 0
        for segment, indices in enumerate(_contiguous_segments(frame.wavelength.to_numpy(), 5.0)):
            summary.loc[indices, "segment"] = segment
    fig, ax = plot_posterior_predictive(summary, ax=ax)
    component = draws.get("component")
    if component:
        ax.set_title(f"Posterior predictive check under {component}")
    fig.tight_layout()
    return fig, ax


def plot_residual_diagnostics(data, draws):
    """Show standardized residuals by wavelength and a standard-normal Q-Q plot.

    Residuals subtract the posterior mean spectrum and divide by the modeled
    observation standard deviation, as in the paper's residual assessment.
    """
    from scipy.stats import norm

    frame = _as_frame(data).reset_index(drop=True)
    mean_fit = np.mean(np.asarray(draws["m"], dtype=float), axis=0)
    residual = (frame.flux.to_numpy() - mean_fit) / np.asarray(draws["predictive_sd"])
    plt = _get_pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.1))
    if "filter" in frame:
        segments = frame.groupby("filter", sort=False).indices.values()
    else:
        segments = _contiguous_segments(frame.wavelength.to_numpy(), 5.0)
    for indices in segments:
        axes[0].plot(frame.wavelength.iloc[indices], residual[indices],
                     color="0.4", linewidth=0.7)
    axes[0].axhline(0, color="black", linewidth=0.7)
    for guide in (-2, 2):
        axes[0].axhline(guide, color="0.7", linestyle="--", linewidth=0.6)
    axes[0].set(xlabel=r"Observed wavelength ($\mu$m)", ylabel="Standardized residual")
    probabilities = (np.arange(len(residual)) + 0.5) / len(residual)
    theoretical = norm.ppf(probabilities)
    axes[1].plot(theoretical, np.sort(residual), ".", color="0.4", markersize=3)
    axes[1].plot(theoretical, theoretical, "--", color="0.6", linewidth=0.8)
    axes[1].set(xlabel="Standard normal quantile", ylabel="Residual quantile")
    fig.tight_layout()
    return fig, axes


def plot_posterior_predictive_diagnostics(
    summary,
    axes=None,
    local_threshold=0.05,
):
    """Plot predictive fit, standardized residuals, and local p-values."""
    if not 0.0 <= float(local_threshold) <= 1.0:
        raise ValueError("local_threshold must lie in [0, 1]")
    frame = _as_frame(summary)
    required = {
        "segment",
        "wavelength",
        "flux",
        "predictive_median",
        "predictive_lower",
        "predictive_upper",
        "standardized_residual",
        "local_ppp",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"diagnostic summary is missing columns: {sorted(missing)}")
    frame = frame.sort_values(["segment", "wavelength"], kind="stable")
    plt = _get_pyplot()
    if axes is None:
        fig, axes = plt.subplots(
            3,
            1,
            figsize=(8.0, 7.0),
            sharex=True,
            gridspec_kw={"height_ratios": (2.0, 1.0, 1.0)},
        )
    else:
        axes = np.asarray(axes, dtype=object).ravel()
        if axes.size != 3:
            raise ValueError("axes must contain exactly three matplotlib axes")
        fig = axes[0].figure

    for _segment, group in frame.groupby("segment", sort=False):
        wavelength = group["wavelength"].to_numpy(float)
        axes[0].fill_between(
            wavelength,
            group["predictive_lower"].to_numpy(float),
            group["predictive_upper"].to_numpy(float),
            color="0.72",
            alpha=0.35,
            linewidth=0.0,
        )
        axes[0].plot(
            wavelength,
            group["predictive_median"].to_numpy(float),
            color="tab:blue",
            linewidth=1.4,
            label="predictive median",
        )
        axes[0].scatter(
            wavelength,
            group["flux"].to_numpy(float),
            color="black",
            s=11,
            alpha=0.6,
            zorder=3,
        )
        axes[1].plot(
            wavelength,
            group["standardized_residual"].to_numpy(float),
            color="tab:green",
            linewidth=1.1,
        )
        axes[2].plot(
            wavelength,
            group["local_ppp"].to_numpy(float),
            color="tab:purple",
            linewidth=1.1,
        )

    axes[1].axhline(0.0, color="0.25", linewidth=0.8)
    axes[1].axhline(2.0, color="0.60", linestyle="--", linewidth=0.8)
    axes[1].axhline(-2.0, color="0.60", linestyle="--", linewidth=0.8)
    axes[2].axhline(
        float(local_threshold),
        color="tab:red",
        linestyle="--",
        linewidth=0.9,
    )
    axes[0].set_ylabel("Flux")
    axes[1].set_ylabel("Std. residual")
    axes[2].set_ylabel("Local PPP")
    axes[2].set_xlabel("Observed wavelength (um)")
    axes[2].set_ylim(-0.02, 1.02)
    for ax in axes:
        ax.grid(True, which="major", color="#e6e6e6", linewidth=0.8)
    fig.tight_layout()
    return fig, axes


def _top_zeta_modes(zeta_posterior, n_modes):
    frame = _as_frame(zeta_posterior).sort_values("zeta").reset_index(drop=True)
    zeta = frame["zeta"].to_numpy(float)
    weights = frame["post_weight"].to_numpy(float)
    weights = weights / np.sum(weights)
    peaks = []
    for i in range(len(frame)):
        left_ok = i == 0 or weights[i] >= weights[i - 1]
        right_ok = i == len(frame) - 1 or weights[i] >= weights[i + 1]
        if left_ok and right_ok:
            peaks.append((i, zeta[i], weights[i]))
    peaks = sorted(peaks, key=lambda item: item[2], reverse=True)
    return peaks[:n_modes], len(peaks)


def _mode_corner_variables(draws, max_eta, include_delta=True):
    eta_cols = [col for col in draws.columns if str(col).startswith("eta:")]
    eta_cols = [
        col for col in eta_cols
        if np.isfinite(draws[col].to_numpy(float)).any()
    ]
    eta_cols = sorted(
        eta_cols,
        key=lambda col: np.nanmean(np.abs(draws[col].to_numpy(float))),
        reverse=True,
    )[:max_eta]
    variables = ["zeta"]
    if include_delta:
        variables.append("delta")
    variables.extend(eta_cols)
    return variables


def _plot_corner_grid(draws, variables, title):
    plt = _get_pyplot()
    n_vars = len(variables)
    fig, axes = plt.subplots(
        n_vars,
        n_vars,
        figsize=(max(4.0, 1.8 * n_vars), max(4.0, 1.8 * n_vars)),
        squeeze=False,
    )
    labels = [var.replace("eta:", "") for var in variables]
    for row, yvar in enumerate(variables):
        for col, xvar in enumerate(variables):
            ax = axes[row, col]
            if row == col:
                values = draws[xvar].to_numpy(float)
                values = values[np.isfinite(values)]
                ax.hist(values, bins=min(24, max(6, values.size // 2)), color="0.75", edgecolor="black")
            elif row > col:
                pair = draws[[xvar, yvar]].dropna()
                ax.scatter(pair[xvar], pair[yvar], s=8, color="black", alpha=0.45, linewidths=0)
            else:
                ax.axis("off")

            if row == n_vars - 1:
                ax.set_xlabel(labels[col], fontsize=8)
            else:
                ax.set_xticklabels([])
            if col == 0 and row > 0:
                ax.set_ylabel(labels[row], fontsize=8)
            elif col != 0:
                ax.set_yticklabels([])
            ax.tick_params(labelsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig, axes


def _apply_peak_xticks(ax, peaks, min_separation=0.08, fontsize=10.0):
    """Add posterior peak redshifts to the x-axis ticks and prune collisions."""
    from matplotlib.transforms import ScaledTranslation

    peaks = np.asarray(peaks, dtype=float)
    peaks = peaks[np.isfinite(peaks)]
    if peaks.size == 0:
        return
    existing_ticks = ax.get_xticks()
    kept_ticks = [
        float(tick)
        for tick in existing_ticks
        if np.all(np.abs(float(tick) - peaks) >= min_separation)
    ]
    tick_items = [(tick, f"{tick:g}", False) for tick in kept_ticks]
    tick_items.extend((float(peak), f"{float(peak):.3f}", True) for peak in peaks)
    tick_items = sorted(tick_items, key=lambda item: item[0])
    ax.set_xticks([item[0] for item in tick_items])
    labels = ax.set_xticklabels(
        [item[1] for item in tick_items],
        rotation=55.0,
        ha="right",
        fontsize=fontsize,
    )

    peak_indices = [i for i, item in enumerate(tick_items) if item[2]]
    clusters = []
    current = []
    for idx in peak_indices:
        if current and tick_items[idx][0] - tick_items[current[-1]][0] >= min_separation:
            clusters.append(current)
            current = []
        current.append(idx)
    if current:
        clusters.append(current)

    for cluster in clusters:
        if len(cluster) <= 1:
            continue
        center = 0.5 * (len(cluster) - 1)
        for position, idx in enumerate(cluster):
            offset_points = 5.0 * (position - center)
            labels[idx].set_transform(
                labels[idx].get_transform()
                + ScaledTranslation(offset_points / 72.0, 0.0, ax.figure.dpi_scale_trans)
            )


def plot_posterior_corner(
    parameter_draws,
    variables=None,
    max_eta=6,
    include_delta=False,
    title="Posterior corner",
):
    """Plot a compact corner plot from posterior parameter draws.

    By default the automatic variable selection shows ``zeta`` and the largest
    eta coordinates, omitting grid-valued ``delta`` unless requested.
    """
    draws = _as_frame(parameter_draws)
    if variables is None:
        variables = _mode_corner_variables(
            draws,
            max_eta=max_eta,
            include_delta=include_delta,
        )
    missing = [var for var in variables if var not in draws.columns]
    if missing:
        raise ValueError(f"parameter_draws is missing columns: {missing}")
    return _plot_corner_grid(draws[variables], variables, title)


def plot_eta_activation(
    parameter_draws,
    fit_result=None,
    eta_cols=None,
    zeta_col="zeta",
    group_by="grid",
    inactive_at=0.0,
    active_tol=1.0e-12,
    max_draws=5000,
    seed=1,
    ax=None,
):
    """Plot which line intensities are active across posterior redshift draws."""
    if group_by not in {"grid", "hpd"}:
        raise ValueError("group_by must be 'grid' or 'hpd'")
    draws = _as_frame(parameter_draws)
    if zeta_col not in draws.columns:
        raise ValueError(f"parameter_draws is missing '{zeta_col}'")
    if eta_cols is None:
        eta_cols = [col for col in draws.columns if str(col).startswith("eta:")]
    missing = [col for col in eta_cols if col not in draws.columns]
    if missing:
        raise ValueError(f"parameter_draws is missing columns: {missing}")
    if not eta_cols:
        raise ValueError("no eta columns were provided")

    if len(draws) > max_draws:
        draws = draws.sample(n=max_draws, random_state=seed).reset_index(drop=True)

    n_draws = len(draws)
    long = draws[[zeta_col] + list(eta_cols)].melt(
        id_vars=zeta_col,
        var_name="line",
        value_name="eta",
    )
    long = long.dropna(subset=[zeta_col, "eta"]).reset_index(drop=True)
    long["line"] = long["line"].str.replace("eta:", "", regex=False)
    line_labels = [str(col).replace("eta:", "") for col in eta_cols]
    line_to_y = {line: i for i, line in enumerate(line_labels)}
    long["y"] = long["line"].map(line_to_y).astype(float)
    long["active"] = np.abs(long["eta"].to_numpy(float) - inactive_at) > active_tol

    x_col = zeta_col
    x_label = "Redshift"
    xticks = None
    xticklabels = None
    if group_by == "hpd":
        if fit_result is None or "hpd_set" not in fit_result:
            raise ValueError("group_by='hpd' requires fit_result with an 'hpd_set'")
        hpd = _as_frame(fit_result["hpd_set"]).sort_values("lower").reset_index(drop=True)
        long["hpd_region"] = np.nan
        for i, row in hpd.iterrows():
            in_region = (
                (long[zeta_col].to_numpy(float) >= float(row["lower"]))
                & (long[zeta_col].to_numpy(float) <= float(row["upper"]))
            )
            long.loc[in_region, "hpd_region"] = i + 1
        long = long.dropna(subset=["hpd_region"]).reset_index(drop=True)
        long["hpd_region"] = long["hpd_region"].astype(int)
        x_col = "hpd_region"
        x_label = "HPD redshift region"
        xticks = np.arange(1, len(hpd) + 1)
        xticklabels = [
            f"{i + 1}\n[{row.lower:.3f}, {row.upper:.3f}]"
            for i, row in hpd.iterrows()
        ]

    summary = (
        long.groupby([x_col, "line", "y"], sort=False)
        .agg(
            n=("eta", "size"),
            active_prob=("active", "mean"),
            eta_mean=("eta", "mean"),
        )
        .reset_index()
    )
    summary["post_mass"] = summary["n"] / float(n_draws)
    active = summary["active_prob"].to_numpy(float) > active_tol
    sizes = 10.0 + 420.0 * np.sqrt(summary["post_mass"].to_numpy(float))

    plt = _get_pyplot()
    if ax is None:
        fig, ax = plt.subplots(figsize=(8.0, max(3.0, 0.32 * len(line_labels) + 1.4)))
    else:
        fig = ax.figure

    inactive_points = summary.loc[~active]
    if len(inactive_points) > 0:
        ax.scatter(
            inactive_points[x_col],
            inactive_points["y"],
            s=sizes[~active],
            color="0.82",
            alpha=0.18,
            linewidths=0,
        )

    active_points = summary.loc[active]
    scatter = None
    if len(active_points) > 0:
        scatter = ax.scatter(
            active_points[x_col],
            active_points["y"],
            s=sizes[active],
            c=active_points["eta_mean"],
            cmap="viridis",
            alpha=0.65,
            linewidths=0,
        )
        cbar = fig.colorbar(scatter, ax=ax, pad=0.015)
        cbar.set_label("eta")

    ax.set_yticks(np.arange(len(line_labels)))
    ax.set_yticklabels(line_labels)
    if xticks is not None:
        ax.set_xticks(xticks)
        ax.set_xticklabels(xticklabels)
    ax.set_xlabel(x_label)
    ax.set_ylabel("Emission line")
    ax.grid(True, axis="x", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig, ax


def plot_redshift_eta_summary(
    parameter_draws,
    fit_result,
    eta_cols=None,
    zeta_col="zeta",
    weight_col="post_weight",
    inactive_at=0.0,
    active_tol=1.0e-12,
    max_draws=5000,
    seed=1,
    size_by="fixed",
    prob_scale="linear",
    cmap="viridis",
    eta_gamma=1.0,
    colorbar_location="right",
    label_hpd_peaks=True,
):
    """Stack the redshift marginal posterior over an HPD-grouped eta map."""
    if size_by not in {"eta", "fixed"}:
        raise ValueError("size_by must be 'eta' or 'fixed'")
    if prob_scale not in {"linear", "log"}:
        raise ValueError("prob_scale must be 'linear' or 'log'")
    if colorbar_location not in {"right", "bottom"}:
        raise ValueError("colorbar_location must be 'right' or 'bottom'")
    if eta_gamma <= 0.0:
        raise ValueError("eta_gamma must be positive")
    if "zeta_posterior" not in fit_result or "hpd_set" not in fit_result:
        raise ValueError("fit_result must contain 'zeta_posterior' and 'hpd_set'")

    draws = _as_frame(parameter_draws)
    posterior = _as_frame(fit_result["zeta_posterior"]).sort_values(zeta_col)
    hpd = _as_frame(fit_result["hpd_set"]).sort_values("lower").reset_index(drop=True)
    n_hpd = len(hpd)
    dense_hpd = n_hpd > 8
    if zeta_col not in draws.columns:
        raise ValueError(f"parameter_draws is missing '{zeta_col}'")
    if zeta_col not in posterior.columns or weight_col not in posterior.columns:
        raise ValueError("zeta_posterior must contain zeta and posterior weight columns")
    if eta_cols is None:
        eta_cols = [col for col in draws.columns if str(col).startswith("eta:")]
    missing = [col for col in eta_cols if col not in draws.columns]
    if missing:
        raise ValueError(f"parameter_draws is missing columns: {missing}")
    if not eta_cols:
        raise ValueError("no eta columns were provided")

    if len(draws) > max_draws:
        draws = draws.sample(n=max_draws, random_state=seed).reset_index(drop=True)

    long = draws[[zeta_col] + list(eta_cols)].melt(
        id_vars=zeta_col,
        var_name="line",
        value_name="eta",
    )
    long = long.dropna(subset=[zeta_col, "eta"]).reset_index(drop=True)
    long["line"] = long["line"].str.replace("eta:", "", regex=False)
    line_labels = [str(col).replace("eta:", "") for col in eta_cols]
    line_to_y = {line: i for i, line in enumerate(line_labels)}
    long["y"] = long["line"].map(line_to_y).astype(float)
    long["active"] = np.abs(long["eta"].to_numpy(float) - inactive_at) > active_tol
    long["hpd_region"] = np.nan
    long["hpd_center"] = np.nan
    for i, row in hpd.iterrows():
        in_region = (
            (long[zeta_col].to_numpy(float) >= float(row["lower"]))
            & (long[zeta_col].to_numpy(float) <= float(row["upper"]))
        )
        long.loc[in_region, "hpd_region"] = i + 1
        long.loc[in_region, "hpd_center"] = 0.5 * (float(row["lower"]) + float(row["upper"]))
    long = long.dropna(subset=["hpd_region", "hpd_center"]).reset_index(drop=True)

    summary = (
        long.groupby(["hpd_region", "hpd_center", "line", "y"], sort=False)
        .agg(
            active_prob=("active", "mean"),
            eta_mean=("eta", "mean"),
        )
        .reset_index()
    )
    active = summary["active_prob"].to_numpy(float) > active_tol
    eta_abs = np.abs(summary["eta_mean"].to_numpy(float))
    max_eta = float(np.nanmax(eta_abs[active])) if np.any(active) else 1.0
    if size_by == "eta":
        active_base = 11.0 if dense_hpd else 14.0
        active_scale = 125.0 if dense_hpd else 170.0
        inactive_size = 28.0 if dense_hpd else 36.0
        sizes = np.where(
            active,
            active_base + active_scale * np.clip(eta_abs / max_eta, 0.0, 1.0),
            inactive_size,
        )
    else:
        sizes = np.where(active, 44.0 if dense_hpd else 58.0, 24.0 if dense_hpd else 32.0)

    plt = _get_pyplot()
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(10.5, max(3.9, 0.24 * len(line_labels) + 1.75)),
        sharex=True,
        gridspec_kw={"height_ratios": [0.9, 2.45], "hspace": 0.05},
    )
    ax_post, ax_eta = axes

    zeta = posterior[zeta_col].to_numpy(float)
    weights = posterior[weight_col].to_numpy(float)
    weights = weights / np.sum(weights)
    positive_weights = weights[weights > 0.0]
    ymax = float(np.max(positive_weights)) if positive_weights.size else 1.0
    if prob_scale == "log":
        ymin = max(ymax * 1.0e-6, np.finfo(float).tiny)
        ax_post.set_yscale("log")
        ax_post.step(zeta, np.maximum(weights, ymin), where="mid", color="black", linewidth=0.9)
        ax_post.set_ylim(ymin, ymax * 1.35)
    else:
        ax_post.vlines(zeta, 0.0, weights, color="black", linewidth=0.9)
        ax_post.set_ylim(0.0, ymax * 1.08)
    for row in hpd.itertuples(index=False):
        ax_post.axvspan(float(row.lower), float(row.upper), color="#d9edf7", alpha=0.45, linewidth=0)
        ax_eta.axvspan(float(row.lower), float(row.upper), color="#d9edf7", alpha=0.22, linewidth=0)
    ax_post.set_ylabel("Posterior\ndensity")
    ax_post.tick_params(axis="x", labelbottom=False)

    inactive_points = summary.loc[~active]
    if len(inactive_points) > 0:
        ax_eta.scatter(
            inactive_points["hpd_center"],
            inactive_points["y"],
            s=sizes[~active],
            color="0.82",
            alpha=0.17,
            linewidths=0,
        )
    active_points = summary.loc[active]
    scatter = None
    if len(active_points) > 0:
        from matplotlib.colors import PowerNorm

        eta_values = active_points["eta_mean"].to_numpy(float)
        norm = PowerNorm(
            gamma=eta_gamma,
            vmin=float(np.min(eta_values)),
            vmax=float(np.max(eta_values)),
        )
        scatter = ax_eta.scatter(
            active_points["hpd_center"],
            active_points["y"],
            s=sizes[active],
            c=eta_values,
            cmap=cmap,
            norm=norm,
            alpha=0.9,
            edgecolors="black",
            linewidths=0.45,
        )

    sampled_regions = set(summary["hpd_region"].astype(int)) if len(summary) else set()
    missing_regions = [
        (i + 1, 0.5 * (float(row["lower"]) + float(row["upper"])))
        for i, row in hpd.iterrows()
        if i + 1 not in sampled_regions
    ]
    if missing_regions:
        warnings.warn(
            "Some HPD regions received no parameter draws; hollow markers show "
            "redshift regions whose eta summaries are unavailable. Increase the "
            "number of posterior parameter draws to resolve these regions.",
            RuntimeWarning,
            stacklevel=2,
        )
        x_missing = []
        y_missing = []
        for _region, center in missing_regions:
            x_missing.extend([center] * len(line_labels))
            y_missing.extend(np.arange(len(line_labels), dtype=float))
        missing = ax_eta.scatter(
            x_missing,
            y_missing,
            s=10.0 if dense_hpd else 13.0,
            facecolors="none",
            edgecolors="0.52",
            linewidths=0.60,
            alpha=0.50,
        )
        missing.set_gid("unsampled-hpd-region")

    ax_eta.set_yticks(np.arange(len(line_labels)))
    ax_eta.set_yticklabels(line_labels)
    ax_eta.set_xlabel("Redshift")
    ax_eta.set_ylabel("Emission line")
    ax_eta.set_xlim(float(np.min(zeta)), float(np.max(zeta)))
    ax_eta.grid(True, axis="x", color="#e6e6e6", linewidth=0.8)
    ax_eta.set_axisbelow(True)
    peak_zeta = []
    if label_hpd_peaks:
        for row in hpd.itertuples(index=False):
            in_region = (zeta >= float(row.lower)) & (zeta <= float(row.upper))
            if not np.any(in_region):
                continue
            local_indices = np.flatnonzero(in_region)
            peak_index = local_indices[int(np.argmax(weights[local_indices]))]
            peak_zeta.append(float(zeta[peak_index]))
        _apply_peak_xticks(ax_eta, peak_zeta, fontsize=8.0 if dense_hpd else 10.0)
    fig.align_ylabels(axes)
    if colorbar_location == "bottom":
        fig.subplots_adjust(left=0.13, right=0.98, bottom=0.22)
    else:
        fig.subplots_adjust(left=0.13, right=0.86, bottom=0.20)
    if scatter is not None:
        if colorbar_location == "bottom":
            cbar = fig.colorbar(scatter, ax=axes, orientation="horizontal", pad=0.11, fraction=0.08)
        else:
            post_box = ax_post.get_position()
            eta_box = ax_eta.get_position()
            cax = fig.add_axes([0.885, eta_box.y0, 0.018, post_box.y1 - eta_box.y0])
            cbar = fig.colorbar(scatter, cax=cax, orientation="vertical")
        cbar.set_label("eta")
    return fig, axes


def plot_mode_corners(
    parameter_draws,
    fit_result,
    n_modes=2,
    zeta_window=0.025,
    max_eta=4,
    min_draws=5,
    mode_source="hpd",
):
    """Plot separate corner plots for the largest redshift posterior regions."""
    draws = _as_frame(parameter_draws)
    regions = []
    if mode_source == "hpd" and "hpd_set" in fit_result:
        hpd = _as_frame(fit_result["hpd_set"]).sort_values("mass", ascending=False)
        for row in hpd.head(n_modes).itertuples(index=False):
            lower = float(row.lower)
            upper = float(row.upper)
            mass = float(row.mass)
            regions.append(
                {
                    "lower": lower,
                    "upper": upper,
                    "center": 0.5 * (lower + upper),
                    "mass": mass,
                }
            )
    else:
        modes, _n_available_modes = _top_zeta_modes(fit_result["zeta_posterior"], n_modes)
        for _idx, mode_zeta, _peak_weight in modes:
            lower = float(mode_zeta - zeta_window)
            upper = float(mode_zeta + zeta_window)
            zeta_posterior = fit_result["zeta_posterior"]
            mass = float(
                zeta_posterior.loc[
                    (zeta_posterior["zeta"].to_numpy(float) >= lower)
                    & (zeta_posterior["zeta"].to_numpy(float) <= upper),
                    "post_weight",
                ].sum()
            )
            regions.append(
                {
                    "lower": lower,
                    "upper": upper,
                    "center": float(mode_zeta),
                    "mass": mass,
                }
            )
    if not regions:
        raise ValueError("fit_result does not contain any redshift posterior regions")
    outside_selected_mass = max(0.0, 1.0 - float(np.sum([region["mass"] for region in regions])))

    out = []
    for rank, region in enumerate(regions, start=1):
        mode_mask = (
            (draws["zeta"].to_numpy(float) >= region["lower"])
            & (draws["zeta"].to_numpy(float) <= region["upper"])
        )
        mode_draws = draws.loc[mode_mask].reset_index(drop=True)
        if len(mode_draws) < min_draws:
            continue
        variables = _mode_corner_variables(mode_draws, max_eta=max_eta)
        omitted_text = f"; outside selected windows={outside_selected_mass:.3g}"
        title = (
            f"HPD region {rank}: z in [{region['lower']:.3f}, {region['upper']:.3f}], "
            f"mass={region['mass']:.3g}, "
            f"draws={len(mode_draws)}{omitted_text}"
        )
        fig, axes = _plot_corner_grid(mode_draws[variables], variables, title)
        out.append(
            {
                "fig": fig,
                "axes": axes,
                "mode_zeta": float(region["center"]),
                "zeta_lower": float(region["lower"]),
                "zeta_upper": float(region["upper"]),
                "mode_mass": float(region["mass"]),
                "n_draws": int(len(mode_draws)),
                "variables": variables,
            }
        )
    return out


def plot_fitted_spectrum(
    data,
    fit_result,
    hyperparams,
    wavelength_col="wavelength",
    flux_col="flux",
    error_col=None,
    show_errors=False,
    show_line_labels=True,
    group_line_labels=True,
    line_group_tol=0.02,
    line_marker_color="0.4",
    label_offset_points=0.25,
    ax=None,
    show_legend=True,
):
    fig, ax = plot_spectrum(
        data,
        wavelength_col=wavelength_col,
        flux_col=flux_col,
        error_col=error_col,
        show_errors=show_errors,
        ax=ax,
    )

    frame = _as_frame(data).sort_values(wavelength_col)
    x = frame[wavelength_col].to_numpy(float)
    zeta = float(fit_result["zeta_hat"])
    delta = float(fit_result["delta_hat"])
    eta = np.asarray(fit_result["eta_fit"], dtype=float)

    null_model = (
        fit_result["alt_model"]
        if "alt_model" in fit_result
        else fit_result["null_model"]
    )
    background = (
        float(fit_result["alpha_hat"])
        + null_model["X_perp"] @ np.asarray(fit_result["beta_hat"], dtype=float)
    )
    W = fit_result.get("W")
    if W is None:
        W = null_model["M_X_perp"] @ null_model["M_ones"] @ compute_phi_matrix(zeta, delta, hyperparams)
    W = np.asarray(W, dtype=float)
    total = background + W @ eta

    segments = _contiguous_segments(x, gap_factor=5.0)
    for idx in segments:
        ax.plot(x[idx], background[idx], color="0.6", linestyle="--",
                linewidth=0.8, label="_background")
        ax.plot(x[idx], total[idx], color="black", linewidth=1.1, label="_fit")

    active_obj = get_active(hyperparams.lambdas, np.array([zeta]), hyperparams)
    active_star = active_obj["active_star"].ravel().astype(bool)
    active = active_obj["active"].ravel().astype(bool)
    shifts = active_obj["shift"].ravel()
    display_names = {
        "OII": r"[O II]", "OIII": r"[O III]", "NII": r"[N II]",
        "SII": r"[S II]", "[SIII]": r"[S III]",
        "Halpha": r"H$\alpha$", "Hbeta": r"H$\beta$",
        "Hgamma": r"H$\gamma$", "PaAlpha": r"Pa$\alpha$",
        "PaBeta": r"Pa$\beta$",
    }
    labels = np.asarray(
        [display_names.get(str(line), str(line)) for line in hyperparams.lines],
        dtype=object,
    )
    marker_items = list(zip(shifts[active_star], labels[active_star], active[active_star]))
    for shift, _label, is_free_column in marker_items:
        linestyle = "--" if is_free_column else ":"
        ax.axvline(
            shift,
            color=line_marker_color,
            linestyle=linestyle,
            linewidth=0.8,
            alpha=0.7,
        )
    if show_line_labels:
        label_items = []
        for shift, label, _is_free_column in marker_items:
            label_items.append({"shifts": [float(shift)], "label": str(label)})
        if group_line_labels:
            label_items = []
            for shift, label, _is_free_column in marker_items:
                shift = float(shift)
                label = str(label)
                if (
                    label_items
                    and shift - label_items[-1]["shifts"][-1] <= line_group_tol
                ):
                    label_items[-1]["shifts"].append(shift)
                    if label not in label_items[-1]["labels"]:
                        label_items[-1]["labels"].append(label)
                    label_items[-1]["label"] = "/".join(label_items[-1]["labels"])
                else:
                    label_items.append({"shifts": [shift], "labels": [label], "label": label})
        for item in label_items:
            shift = float(np.min(item["shifts"]))
            ax.annotate(
                item["label"],
                xy=(shift, 0.98),
                xycoords=ax.get_xaxis_transform(),
                xytext=(-label_offset_points, 0),
                textcoords="offset points",
                rotation=90,
                ha="right",
                va="top",
                fontsize=7,
                color=line_marker_color,
            )

    if show_legend:
        from matplotlib.lines import Line2D

        handles = [
            Line2D([], [], color="0.45", linewidth=0.8, label="Observed spectrum"),
            Line2D([], [], color="black", linewidth=1.1, label="Conditional mean fit"),
            Line2D([], [], color="0.6", linewidth=0.8, linestyle="--", label="Background"),
        ]
        ax.legend(handles=handles, frameon=False, fontsize=8, loc="upper right")
    ax.set_title(f"Conditional fit at $z={zeta:.3f}$")
    fig.tight_layout()
    return fig, ax
