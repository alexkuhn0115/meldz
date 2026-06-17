#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import pandas as pd
from scipy.special import logsumexp


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "emline_matplotlib"))

from meldz import (
    R_MVN_CDF_OPTIONS,
    compute_null_model,
    hpd_grid_multimodal,
    summarize_param_grid,
)
from meldz.model import (
    evaluate_param_grid_rows,
    load_hyperparams_from_fixture,
    scaled_beta_logpdf,
)
from experiments.sampler_comparisons.extensions import log_sigma2_quadrature_rule, marginalized_alt_loge_given_sigma2


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare plugin and sigma2-integrated redshift marginals on a reduced grid."
    )
    parser.add_argument("--spectrum", default="spec_00004")
    parser.add_argument(
        "--fixture-root",
        type=Path,
        default=ROOT / "validation" / "r_parity" / "fixtures",
    )
    parser.add_argument(
        "--posterior-input",
        type=Path,
        default=ROOT / "outputs" / "python_full_grid_all_examples_posterior.csv",
    )
    parser.add_argument("--posterior-threshold", type=float, default=1.0e-3)
    parser.add_argument("--sigma2-lower", type=float, default=0.2)
    parser.add_argument("--sigma2-upper", type=float, default=30.0)
    parser.add_argument("--n-sigma2-grid", type=int, default=9)
    parser.add_argument(
        "--sigma2-quadrature",
        choices=["midpoint", "legendre"],
        default="legendre",
        help="Fixed quadrature rule over log(sigma2).",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=ROOT / "outputs" / "sigma2_integration_reduced_grid_summary.csv",
    )
    parser.add_argument(
        "--posterior-output",
        type=Path,
        default=ROOT / "outputs" / "sigma2_integration_reduced_grid_posterior.csv",
    )
    parser.add_argument(
        "--plot-output",
        type=Path,
        default=ROOT / "outputs" / "sigma2_integration_reduced_grid.png",
    )
    return parser.parse_args()


def select_reduced_grid(full_grid, posterior, spectrum, posterior_threshold):
    spec_post = posterior[posterior["spectrum"] == spectrum].copy()
    if spec_post.empty:
        raise ValueError(f"posterior has no rows for spectrum {spectrum!r}")
    keep_zeta = spec_post.loc[
        spec_post["post_weight"] > posterior_threshold, "zeta"
    ].astype(float)
    if keep_zeta.empty:
        raise ValueError("posterior_threshold selected no redshift values")
    captured_mass = float(
        spec_post.loc[spec_post["zeta"].astype(float).isin(keep_zeta), "post_weight"].sum()
    )
    reduced = full_grid[full_grid["zeta"].astype(float).isin(keep_zeta)].copy()
    return reduced[["zeta", "delta"]].reset_index(drop=True), captured_mass


def evaluate_integrated_grid(
    y,
    hyperparams,
    reduced_grid,
    delta_values,
    n_sigma2_grid,
    sigma2_lower,
    sigma2_upper,
    sigma2_quadrature,
):
    log_sigma2_grid, sigma2_weights = log_sigma2_quadrature_rule(
        n=n_sigma2_grid,
        lower=sigma2_lower,
        upper=sigma2_upper,
        method=sigma2_quadrature,
    )
    log_interval_width = np.log(sigma2_upper) - np.log(sigma2_lower)
    log_delta_prior = -np.log(len(delta_values))
    log_zeta_res = np.log(0.001)

    rows = []
    started = time.perf_counter()
    for row in reduced_grid.itertuples(index=False):
        loge_values = [
            marginalized_alt_loge_given_sigma2(
                y,
                hyperparams,
                zeta=float(row.zeta),
                delta=float(row.delta),
                sigma2=float(np.exp(log_sigma2)),
                mvn_cdf_options=R_MVN_CDF_OPTIONS,
            )
            for log_sigma2 in log_sigma2_grid
        ]
        loge = float(logsumexp(np.log(sigma2_weights) + loge_values) - np.log(log_interval_width))
        log_prior_zeta = float(
            scaled_beta_logpdf(
                row.zeta,
                hyperparams.a4,
                hyperparams.b4,
                hyperparams.zmin,
                hyperparams.zmax,
            )
        )
        rows.append(
            {
                "zeta": float(row.zeta),
                "delta": float(row.delta),
                "loge": loge,
                "log_prior_zeta": log_prior_zeta,
                "log_prior_delta": log_delta_prior,
                "log_joint": loge + log_prior_zeta + log_delta_prior + log_zeta_res,
            }
        )
    return pd.DataFrame(rows), time.perf_counter() - started


def compare_reduced_grid(
    spec_dir,
    posterior,
    posterior_threshold,
    n_sigma2_grid,
    sigma2_lower,
    sigma2_upper,
    sigma2_quadrature,
):
    data = pd.read_csv(spec_dir / "data.csv")
    y = data["flux"].to_numpy(float)
    hyperparams, _basis = load_hyperparams_from_fixture(spec_dir)
    summary = pd.read_csv(spec_dir / "summary.csv").iloc[0]
    sigma2 = float(summary["sigma2"])
    full_grid = pd.read_csv(spec_dir / "param_grid.csv")
    reduced_grid, captured_mass = select_reduced_grid(
        full_grid,
        posterior,
        spectrum=spec_dir.name,
        posterior_threshold=posterior_threshold,
    )
    delta_values = np.sort(full_grid["delta"].drop_duplicates().to_numpy(float))

    null_model = compute_null_model(y, hyperparams, sigma2=sigma2, cov_case=1)
    started = time.perf_counter()
    plugin_grid = evaluate_param_grid_rows(
        y,
        hyperparams,
        reduced_grid,
        null_model,
        sigma2,
        zeta_resolution=0.001,
        delta_prior_values=delta_values,
        n_jobs=1,
        mvn_cdf_options=R_MVN_CDF_OPTIONS,
    )
    plugin_runtime = time.perf_counter() - started
    integrated_grid, integrated_runtime = evaluate_integrated_grid(
        y,
        hyperparams,
        reduced_grid,
        delta_values,
        n_sigma2_grid,
        sigma2_lower,
        sigma2_upper,
        sigma2_quadrature,
    )

    plugin_summary = summarize_param_grid(plugin_grid)
    integrated_summary = summarize_param_grid(integrated_grid)
    plugin_hpd = hpd_grid_multimodal(
        plugin_summary["zeta_posterior"]["zeta"],
        plugin_summary["zeta_posterior"]["post_weight"],
        cred_mass=0.95,
    )
    integrated_hpd = hpd_grid_multimodal(
        integrated_summary["zeta_posterior"]["zeta"],
        integrated_summary["zeta_posterior"]["post_weight"],
        cred_mass=0.95,
    )

    posterior_compare = plugin_summary["zeta_posterior"].merge(
        integrated_summary["zeta_posterior"],
        on="zeta",
        suffixes=("_plugin", "_integrated_sigma2"),
    )
    posterior_compare.insert(0, "spectrum", spec_dir.name)

    summary_rows = [
        {
            "spectrum": spec_dir.name,
            "case": "plugin_sigma2",
            "n_rows": len(reduced_grid),
            "n_zeta": reduced_grid["zeta"].nunique(),
            "n_delta": reduced_grid["delta"].nunique(),
            "captured_plugin_posterior_mass": captured_mass,
            "runtime_seconds": plugin_runtime,
            "log_evidence_alt_reduced": plugin_summary["log_evidence_alt"],
            "zeta_hat": plugin_summary["zeta_hat"],
            "zeta_mean": plugin_summary["zeta_post_mean"],
        },
        {
            "spectrum": spec_dir.name,
            "case": "integrated_sigma2",
            "n_rows": len(reduced_grid),
            "n_zeta": reduced_grid["zeta"].nunique(),
            "n_delta": reduced_grid["delta"].nunique(),
            "captured_plugin_posterior_mass": captured_mass,
            "runtime_seconds": integrated_runtime,
            "sigma2_quadrature": sigma2_quadrature,
            "n_sigma2_grid": n_sigma2_grid,
            "log_evidence_alt_reduced": integrated_summary["log_evidence_alt"],
            "zeta_hat": integrated_summary["zeta_hat"],
            "zeta_mean": integrated_summary["zeta_post_mean"],
        },
    ]
    hpd = pd.concat(
        [
            plugin_hpd.assign(spectrum=spec_dir.name, case="plugin_sigma2"),
            integrated_hpd.assign(spectrum=spec_dir.name, case="integrated_sigma2"),
        ],
        ignore_index=True,
    )
    return pd.DataFrame(summary_rows), posterior_compare, hpd


def write_plot(posterior_compare, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    ax.vlines(
        posterior_compare["zeta"] - 0.00008,
        0.0,
        posterior_compare["post_weight_plugin"],
        color="black",
        linewidth=1.2,
        label="plugin sigma2",
    )
    ax.vlines(
        posterior_compare["zeta"] + 0.00008,
        0.0,
        posterior_compare["post_weight_integrated_sigma2"],
        color="#1f77b4",
        linewidth=1.2,
        label="integrated sigma2",
    )
    ax.set_xlabel("Redshift")
    ax.set_ylabel("Posterior weight on reduced grid")
    ax.legend(frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    args = parse_args()
    posterior = pd.read_csv(args.posterior_input)
    spec_dir = args.fixture_root / args.spectrum
    summary, posterior_compare, hpd = compare_reduced_grid(
        spec_dir,
        posterior,
        args.posterior_threshold,
        args.n_sigma2_grid,
        args.sigma2_lower,
        args.sigma2_upper,
        args.sigma2_quadrature,
    )

    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.summary_output, index=False)
    args.posterior_output.parent.mkdir(parents=True, exist_ok=True)
    posterior_compare.to_csv(args.posterior_output, index=False)
    write_plot(posterior_compare, args.plot_output)
    hpd_path = args.summary_output.with_name(args.summary_output.stem + "_hpd.csv")
    hpd.to_csv(hpd_path, index=False)

    print(summary.to_string(index=False))
    print("\nHPD intervals:")
    print(hpd.to_string(index=False))
    print(f"Wrote summary to {args.summary_output}")
    print(f"Wrote posterior comparison to {args.posterior_output}")
    print(f"Wrote HPD intervals to {hpd_path}")
    print(f"Wrote plot to {args.plot_output}")


if __name__ == "__main__":
    main()
