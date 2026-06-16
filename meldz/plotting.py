from __future__ import annotations

import numpy as np
import pandas as pd

from meldz.model import compute_phi_matrix, get_active


def _get_pyplot():
    import matplotlib.pyplot as plt

    return plt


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
    upper = None
    lower = None
    if show_errors:
        err = frame[err_col].to_numpy(float)
        upper = y + error_scale * err
        lower = y - error_scale * err

    segments = _contiguous_segments(x, gap_factor)

    for idx in segments:
        if show_errors:
            x_upper, y_upper = _binned_step_xy(x[idx], upper[idx])
            x_lower, y_lower = _binned_step_xy(x[idx], lower[idx])
            ax.plot(x_upper, y_upper, color="0.45", linestyle=(0, (1, 2)), linewidth=0.9)
            ax.plot(x_lower, y_lower, color="0.45", linestyle=(0, (1, 2)), linewidth=0.9)
        x_flux, y_flux = _binned_step_xy(x[idx], y[idx])
        ax.plot(x_flux, y_flux, color="black", linewidth=1.3)
    ax.set_xlabel("Observed wavelength (um)")
    ax.set_ylabel("Flux")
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
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.vlines(zeta, 0.0, weights, color="black", linewidth=1.2)
    ax.set_xlabel("Redshift")
    ax.set_ylabel("Marginal posterior density")
    ymax = float(np.max(weights))
    ax.set_ylim(bottom=-0.004 * max(1.0, ymax), top=max(0.01, ymax * 1.08))
    return fig, ax


def plot_posterior_predictive(
    summary,
    wavelength_col="wavelength",
    flux_col="flux",
    median_col="median",
    lower_col="lower",
    upper_col="upper",
    segment_col="segment",
    ax=None,
):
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
            color="skyblue",
            alpha=0.35,
            linewidth=0,
        )
        ax.plot(
            group[wavelength_col].to_numpy(float),
            group[median_col].to_numpy(float),
            color="blue",
            linewidth=1.5,
        )
    ax.scatter(
        frame[wavelength_col].to_numpy(float),
        frame[flux_col].to_numpy(float),
        color="black",
        s=18,
        zorder=3,
    )
    ax.set_xlabel("Observed wavelength (um)")
    ax.set_ylabel("Flux")
    ax.grid(True, which="major", color="#e6e6e6", linewidth=1.0)
    ax.grid(True, which="minor", color="#eeeeee", linewidth=0.7)
    ax.minorticks_on()
    return fig, ax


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
    line_marker_color="#8c4b3f",
    label_offset_points=0.25,
    ax=None,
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

    null_model = fit_result["null_model"]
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
        x_bg, y_bg = _binned_step_xy(x[idx], background[idx])
        x_total, y_total = _binned_step_xy(x[idx], total[idx])
        ax.plot(x_bg, y_bg, color="0.45", linewidth=1.2, label="_background")
        ax.plot(x_total, y_total, color="blue", linewidth=1.7, label="_fit")

    active_obj = get_active(hyperparams.lambdas, np.array([zeta]), hyperparams)
    active_star = active_obj["active_star"].ravel().astype(bool)
    active = active_obj["active"].ravel().astype(bool)
    shifts = active_obj["shift"].ravel()
    labels = np.asarray(hyperparams.lines, dtype=object)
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

    return fig, ax
