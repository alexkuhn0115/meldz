#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from meldz.model import (
    R_MVN_CDF_OPTIONS,
    STRICT_MVN_CDF_OPTIONS,
    estimate_sigma2,
    fit_linedet_grid,
    load_hyperparams_from_fixture,
)
from validation.r_parity.scripts.blas_threads import blas_thread_context, default_blas_threads


DEFAULT_SPECTRA = ["spec_00004", "spec_00033", "spec_02263"]
DEFAULT_DELTA_GRID = np.array([1.0, 1.5, 2.0, 2.5, 3.0])
ETA_MOMENT_BACKENDS = [
    "auto",
    "truncnorm-package",
    "rpy2-tmvtnorm",
    "analytic-gradient",
    "finite-difference",
]
MVN_CDF_PRESETS = {
    "r-default": R_MVN_CDF_OPTIONS,
    "strict": STRICT_MVN_CDF_OPTIONS,
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the Python emission-line model on reproducible-example fixtures."
    )
    parser.add_argument(
        "--fixture-root",
        type=Path,
        default=ROOT / "validation" / "r_parity" / "fixtures",
    )
    parser.add_argument("--spectra", nargs="+", default=DEFAULT_SPECTRA)
    parser.add_argument(
        "--grid",
        choices=["mode", "selected", "full"],
        default="mode",
        help="'full' uses the complete exported R grid; 'mode' and 'selected' are smaller checks.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "python_reproducible_examples.csv",
    )
    parser.add_argument(
        "--sigma2-source",
        choices=["r-fixture", "python"],
        default="r-fixture",
        help="Use R fixture sigma2 for parity, or estimate sigma2 natively in Python.",
    )
    parser.add_argument(
        "--posterior-output",
        type=Path,
        default=None,
        help="Optional CSV path for the redshift posterior from each Python grid run.",
    )
    parser.add_argument(
        "--posterior-plot",
        type=Path,
        default=None,
        help="Optional PNG path for a compact redshift posterior plot.",
    )
    parser.add_argument(
        "--agreement-output",
        type=Path,
        default=None,
        help="Optional CSV path for a compact Python-vs-R agreement report.",
    )
    parser.add_argument(
        "--eta-moment-backend",
        choices=ETA_MOMENT_BACKENDS,
        default="auto",
        help="Backend for truncated MVN moments used in eta_hat.",
    )
    parser.add_argument("--zeta-resolution", type=float, default=0.001)
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Number of worker processes for grid-row evaluation.",
    )
    parser.add_argument(
        "--mvn-cdf-preset",
        choices=sorted(MVN_CDF_PRESETS),
        default="r-default",
        help="MVN orthant CDF settings for evidence calculations.",
    )
    parser.add_argument(
        "--blas-threads",
        type=int,
        default=None,
        help="BLAS/OpenMP threads per process. Defaults to 1 when --n-jobs > 1.",
    )
    return parser.parse_args()


def grid_from_fixture(spec_dir, grid_name):
    if grid_name == "full":
        full_grid = pd.read_csv(spec_dir / "param_grid.csv")
        zeta_grid = full_grid["zeta"].drop_duplicates().to_numpy(float)
        delta_grid = full_grid["delta"].drop_duplicates().to_numpy(float)
        return zeta_grid, delta_grid

    if grid_name == "mode":
        mode_grid = pd.read_csv(spec_dir / "mode_grid.csv")
        zeta_grid = mode_grid["zeta"].drop_duplicates().to_numpy(float)
        return zeta_grid, DEFAULT_DELTA_GRID

    selected_grid = pd.read_csv(spec_dir / "selected_grid.csv")
    zeta_grid = selected_grid["zeta"].drop_duplicates().to_numpy(float)
    delta_grid = selected_grid["delta"].drop_duplicates().to_numpy(float)
    return zeta_grid, delta_grid


def summarize_against_r(
    spec_dir,
    grid_name,
    result,
    sigma2_source,
    n_jobs,
    blas_threads,
    mvn_cdf_preset,
):
    r_summary = pd.read_csv(spec_dir / "summary.csv").iloc[0]
    row = {
        "spectrum": spec_dir.name,
        "grid": grid_name,
        "n_grid_rows": len(result["param_grid"]),
        "sigma2_source": sigma2_source,
        "n_jobs": n_jobs,
        "blas_threads": blas_threads,
        "mvn_cdf_preset": mvn_cdf_preset,
        "eta_moment_backend": result["eta_moment_backend"],
        "python_sigma2": result["sigma2"],
        "python_log_BF": result["log_BF"],
        "python_log_evidence_alt": result["log_evidence_alt"],
        "python_log_evidence_null": result["log_evidence_null"],
        "python_zeta_hat": result["zeta_hat"],
        "python_zeta_post_mean": result["zeta_post_mean"],
        "python_delta_hat": result["delta_hat"],
        "r_log_BF": float(r_summary["log_BF"]),
        "r_log_evidence_alt": float(r_summary["log_evidence_alt"]),
        "r_log_evidence_null": float(r_summary["log_evidence_null"]),
        "r_sigma2": float(r_summary["sigma2"]),
        "r_zeta_hat": float(r_summary["zeta_hat"]),
        "r_zeta_post_mean": float(r_summary["zeta_post_mean"]),
        "r_delta_hat": float(r_summary["delta_hat"]),
    }

    if grid_name in {"mode", "full"}:
        expected_grid = pd.read_csv(spec_dir / f"{'mode' if grid_name == 'mode' else 'param'}_grid.csv")
        merged = expected_grid.merge(
            result["param_grid"][["zeta", "delta", "log_joint"]],
            on=["zeta", "delta"],
            suffixes=("_r", "_py"),
        )
        r_finite = np.isfinite(merged["log_joint_r"])
        py_finite = np.isfinite(merged["log_joint_py"])
        finite_both = r_finite & py_finite
        if finite_both.any():
            max_finite_diff = np.max(
                np.abs(
                    merged.loc[finite_both, "log_joint_py"]
                    - merged.loc[finite_both, "log_joint_r"]
                )
            )
        else:
            max_finite_diff = np.nan
        row[f"max_{grid_name}_finite_log_joint_abs_diff"] = float(max_finite_diff)
        row[f"{grid_name}_finite_overlap_rows"] = int(finite_both.sum())
        row[f"{grid_name}_r_finite_python_nonfinite_rows"] = int((r_finite & ~py_finite).sum())
        row[f"{grid_name}_python_finite_r_nonfinite_rows"] = int((~r_finite & py_finite).sum())

    return row


def run_one(
    spec_dir,
    grid_name,
    zeta_resolution,
    sigma2_source,
    eta_moment_backend,
    n_jobs,
    blas_threads,
    mvn_cdf_preset,
):
    data = pd.read_csv(spec_dir / "data.csv")
    summary = pd.read_csv(spec_dir / "summary.csv").iloc[0]
    hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
    zeta_grid, delta_grid = grid_from_fixture(spec_dir, grid_name)
    if sigma2_source == "python":
        sigma2 = estimate_sigma2(data["flux"].to_numpy(float), hyperparams, cov_case=1)
    else:
        sigma2 = float(summary["sigma2"])

    started = time.perf_counter()
    with blas_thread_context(blas_threads):
        result = fit_linedet_grid(
            data["flux"].to_numpy(float),
            hyperparams,
            zeta_grid=zeta_grid,
            delta_grid=delta_grid,
            sigma2=sigma2,
            zeta_resolution=zeta_resolution,
            cov_case=1,
            eta_moment_backend=eta_moment_backend,
            n_jobs=n_jobs,
            mvn_cdf_options=MVN_CDF_PRESETS[mvn_cdf_preset],
            blas_threads=blas_threads,
        )
    row = summarize_against_r(
        spec_dir,
        grid_name,
        result,
        sigma2_source,
        n_jobs,
        blas_threads,
        mvn_cdf_preset,
    )
    row["runtime_seconds"] = time.perf_counter() - started
    posterior = result["zeta_posterior"].copy()
    posterior.insert(0, "spectrum", spec_dir.name)
    posterior["grid"] = grid_name
    posterior["sigma2_source"] = sigma2_source
    return row, posterior


def write_posterior_plot(posterior, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    spectra = posterior["spectrum"].drop_duplicates().tolist()
    fig, axes = plt.subplots(
        len(spectra),
        1,
        figsize=(7.0, max(2.4, 2.1 * len(spectra))),
        sharex=True,
        squeeze=False,
    )
    for ax, spec_name in zip(axes.ravel(), spectra):
        curr = posterior[posterior["spectrum"] == spec_name].sort_values("zeta")
        ax.vlines(curr["zeta"], 0.0, curr["post_weight"], color="black", linewidth=1.0)
        ax.scatter(curr["zeta"], curr["post_weight"], color="black", s=14, zorder=3)
        ax.set_title(spec_name)
        ax.set_ylabel("posterior")
    axes[-1, 0].set_xlabel("redshift zeta")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def build_agreement_report(comparison, posterior, fixture_root):
    rows = []
    for row in comparison.itertuples(index=False):
        spec_name = row.spectrum
        r_posterior = pd.read_csv(Path(fixture_root) / spec_name / "zeta_posterior.csv")
        py_posterior = posterior[posterior["spectrum"] == spec_name]
        merged = r_posterior.merge(
            py_posterior[["zeta", "post_weight"]],
            on="zeta",
            suffixes=("_r", "_py"),
        )
        posterior_abs_diff = np.abs(
            merged["post_weight_py"].to_numpy(float)
            - merged["post_weight_r"].to_numpy(float)
        )
        rows.append(
            {
                "spectrum": spec_name,
                "grid": row.grid,
                "python_log_BF": row.python_log_BF,
                "r_log_BF": row.r_log_BF,
                "log_BF_abs_diff": abs(row.python_log_BF - row.r_log_BF),
                "python_zeta_hat": row.python_zeta_hat,
                "r_zeta_hat": row.r_zeta_hat,
                "zeta_hat_abs_diff": abs(row.python_zeta_hat - row.r_zeta_hat),
                "python_zeta_post_mean": row.python_zeta_post_mean,
                "r_zeta_post_mean": row.r_zeta_post_mean,
                "zeta_post_mean_abs_diff": abs(
                    row.python_zeta_post_mean - row.r_zeta_post_mean
                ),
                "python_delta_hat": row.python_delta_hat,
                "r_delta_hat": row.r_delta_hat,
                "delta_hat_abs_diff": abs(row.python_delta_hat - row.r_delta_hat),
                "posterior_l1_diff": float(np.sum(posterior_abs_diff)),
                "posterior_max_abs_diff": float(np.max(posterior_abs_diff)),
                "runtime_seconds": row.runtime_seconds,
                "n_jobs": row.n_jobs,
                "blas_threads": row.blas_threads,
                "mvn_cdf_preset": row.mvn_cdf_preset,
                "eta_moment_backend": row.eta_moment_backend,
            }
        )
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    blas_threads = default_blas_threads(args.n_jobs, args.blas_threads)
    rows = []
    posterior_rows = []
    for spec_name in args.spectra:
        spec_dir = args.fixture_root / spec_name
        if not spec_dir.exists():
            raise FileNotFoundError(f"missing fixture directory: {spec_dir}")
        row, posterior = run_one(
            spec_dir,
            args.grid,
            args.zeta_resolution,
            args.sigma2_source,
            args.eta_moment_backend,
            args.n_jobs,
            blas_threads,
            args.mvn_cdf_preset,
        )
        rows.append(row)
        posterior_rows.append(posterior)

    out = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    posterior_out = pd.concat(posterior_rows, ignore_index=True)
    if args.posterior_output is not None:
        args.posterior_output.parent.mkdir(parents=True, exist_ok=True)
        posterior_out.to_csv(args.posterior_output, index=False)
    if args.posterior_plot is not None:
        write_posterior_plot(posterior_out, args.posterior_plot)
    agreement = build_agreement_report(out, posterior_out, args.fixture_root)
    if args.agreement_output is not None:
        args.agreement_output.parent.mkdir(parents=True, exist_ok=True)
        agreement.to_csv(args.agreement_output, index=False)
    print(out.to_string(index=False))
    print("\nAgreement report:")
    print(agreement.to_string(index=False))
    print(f"Wrote comparison to {args.output}")
    if args.posterior_output is not None:
        print(f"Wrote posterior to {args.posterior_output}")
    if args.posterior_plot is not None:
        print(f"Wrote posterior plot to {args.posterior_plot}")
    if args.agreement_output is not None:
        print(f"Wrote agreement report to {args.agreement_output}")


if __name__ == "__main__":
    main()
