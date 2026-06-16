from __future__ import annotations

import numpy as np
import pandas as pd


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
    gap_factor=5.0,
    ax=None,
):
    frame = _as_frame(data).sort_values(wavelength_col)
    err_col = _resolve_column(frame, ("err", "error", "flux_error"), error_col, "error")

    plt = _get_pyplot()
    if ax is None:
        fig, ax = plt.subplots(figsize=(8.0, 4.0))
    else:
        fig = ax.figure

    x = frame[wavelength_col].to_numpy(float)
    y = frame[flux_col].to_numpy(float)
    err = frame[err_col].to_numpy(float)
    upper = y + error_scale * err
    lower = y - error_scale * err

    segments = _contiguous_segments(x, gap_factor)

    for idx in segments:
        x_upper, y_upper = _binned_step_xy(x[idx], upper[idx])
        x_lower, y_lower = _binned_step_xy(x[idx], lower[idx])
        x_flux, y_flux = _binned_step_xy(x[idx], y[idx])
        ax.plot(x_upper, y_upper, color="0.45", linestyle=(0, (1, 2)), linewidth=0.9)
        ax.plot(x_lower, y_lower, color="0.45", linestyle=(0, (1, 2)), linewidth=0.9)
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
