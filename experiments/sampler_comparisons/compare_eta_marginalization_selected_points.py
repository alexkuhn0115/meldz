#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logsumexp


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from meldz import R_MVN_CDF_OPTIONS, compute_alt_loge_point, compute_null_model, make_alt_context
from meldz.model import load_hyperparams_from_fixture


DEFAULT_POINTS = ["1.0,1.0", "2.999,1.0", "3.837,1.0", "2.0,1.0"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare analytic eta marginalization to explicit eta integration at selected points."
    )
    parser.add_argument("--spectrum", default="spec_00004")
    parser.add_argument(
        "--fixture-root",
        type=Path,
        default=ROOT / "validation" / "r_parity" / "fixtures",
    )
    parser.add_argument("--points", nargs="+", default=DEFAULT_POINTS)
    parser.add_argument("--max-explicit-k", type=int, default=3)
    parser.add_argument("--n-eta-grid", type=int, default=61)
    parser.add_argument("--box-sd", type=float, default=8.0)
    parser.add_argument("--box-min-width", type=float, default=0.04)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "eta_marginalization_selected_points.csv",
    )
    return parser.parse_args()


def parse_points(values):
    points = []
    for value in values:
        pieces = value.replace(":", ",").split(",")
        if len(pieces) != 2:
            raise ValueError(f"point must be zeta,delta: {value!r}")
        points.append((float(pieces[0]), float(pieces[1])))
    return points


def _log_mvn_density_rows(rows, mean, cov):
    rows = np.asarray(rows, dtype=float)
    mean = np.asarray(mean, dtype=float)
    c, lower = cho_factor(cov, lower=False, check_finite=False)
    resid = rows - mean
    solved = cho_solve((c, lower), resid.T, check_finite=False).T
    logdet = 2.0 * np.sum(np.log(np.diag(c)))
    quad = np.sum(resid * solved, axis=1)
    return -0.5 * mean.size * np.log(2.0 * np.pi) - 0.5 * logdet - 0.5 * quad


def explicit_eta_midpoint_loge(alt, n_eta_grid=61, box_sd=8.0, box_min_width=0.04):
    K = int(alt["K"])
    if K == 0 or not np.isfinite(alt["loge"]):
        return np.nan, "no_active_eta", 0
    if K > 3:
        return np.nan, "skipped_k_gt_3", int(n_eta_grid**K)

    mean = np.asarray(alt["mean_post"], dtype=float)
    cov = np.asarray(alt["Sigma_post"], dtype=float)
    sd = np.sqrt(np.diag(cov))
    D = np.asarray(alt["D"], dtype=float)
    d = np.asarray(alt["d"], dtype=float)

    if D.shape == (K, K) and np.allclose(D, np.eye(K)) and np.allclose(d, 0.0):
        lower = np.zeros(K)
    else:
        lower = mean - box_sd * sd
    upper = np.maximum(mean + box_sd * sd, lower + box_min_width)
    widths = (upper - lower) / n_eta_grid
    axes = [lower[j] + (np.arange(n_eta_grid) + 0.5) * widths[j] for j in range(K)]
    mesh = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    eta_rows = mesh.reshape(-1, K)
    keep = np.all(D @ eta_rows.T >= d[:, None] - 1.0e-12, axis=0)
    if not np.any(keep):
        return -np.inf, "no_grid_points_satisfy_constraints", int(eta_rows.shape[0])

    eta_keep = eta_rows[keep]
    log_density = _log_mvn_density_rows(eta_keep, mean, cov)
    loge = (
        alt["logp_star"]
        - alt["log_prob_prior"]
        + logsumexp(log_density)
        + np.sum(np.log(widths))
    )
    return float(loge), "ok", int(eta_rows.shape[0])


def compare_points(spec_dir, points, max_explicit_k, n_eta_grid, box_sd, box_min_width):
    data = pd.read_csv(spec_dir / "data.csv")
    y = data["flux"].to_numpy(float)
    hyperparams, _basis = load_hyperparams_from_fixture(spec_dir)
    summary = pd.read_csv(spec_dir / "summary.csv").iloc[0]
    sigma2 = float(summary["sigma2"])
    null_model = compute_null_model(y, hyperparams, sigma2=sigma2, cov_case=1)
    alt_context = make_alt_context(y, hyperparams, null_model, sigma2)

    rows = []
    for zeta, delta in points:
        started = time.perf_counter()
        alt = compute_alt_loge_point(
            y,
            hyperparams,
            zeta,
            delta,
            null_model,
            sigma2,
            alt_context=alt_context,
            mvn_cdf_options=R_MVN_CDF_OPTIONS,
        )
        marginalized_runtime = time.perf_counter() - started
        K = int(alt["K"])

        explicit_loge = np.nan
        explicit_runtime = np.nan
        explicit_total_runtime = np.nan
        n_eta_evaluations = int(n_eta_grid**K) if K > 0 else 0
        status = "skipped_k_gt_limit" if K > max_explicit_k else "ok"
        if K <= max_explicit_k:
            started = time.perf_counter()
            explicit_loge, status, n_eta_evaluations = explicit_eta_midpoint_loge(
                alt,
                n_eta_grid=n_eta_grid,
                box_sd=box_sd,
                box_min_width=box_min_width,
            )
            explicit_runtime = time.perf_counter() - started
            explicit_total_runtime = marginalized_runtime + explicit_runtime

        rows.append(
            {
                "spectrum": spec_dir.name,
                "zeta": zeta,
                "delta": delta,
                "sigma2": sigma2,
                "K": K,
                "marginalized_loge": float(alt["loge"]),
                "explicit_eta_loge": explicit_loge,
                "abs_diff": abs(explicit_loge - alt["loge"]) if np.isfinite(explicit_loge) else np.nan,
                "marginalized_runtime_seconds": marginalized_runtime,
                "explicit_runtime_seconds": explicit_runtime,
                "explicit_total_runtime_seconds": explicit_total_runtime,
                "runtime_ratio_explicit_over_marginalized": (
                    explicit_total_runtime / marginalized_runtime
                    if np.isfinite(explicit_total_runtime) and marginalized_runtime > 0
                    else np.nan
                ),
                "n_eta_grid": n_eta_grid,
                "n_eta_evaluations": n_eta_evaluations,
                "explicit_status": status,
            }
        )
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    spec_dir = args.fixture_root / args.spectrum
    points = parse_points(args.points)
    out = compare_points(
        spec_dir,
        points,
        args.max_explicit_k,
        args.n_eta_grid,
        args.box_sd,
        args.box_min_width,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(out.to_string(index=False))
    print(f"Wrote selected-point eta comparison to {args.output}")


if __name__ == "__main__":
    main()
