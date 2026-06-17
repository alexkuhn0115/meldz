#!/usr/bin/env python3
"""Fit one bundled MELDz fixture and write a compact analysis bundle.

This script is intentionally small: it shows the main public API calls needed
to go from one spectrum to a fitted result, posterior summaries, and diagnostic
plots using the manuscript-style full redshift grid.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import meldz
from meldz.model import load_hyperparams_from_fixture


DEFAULT_DELTA_GRID = np.array([1.0, 1.5, 2.0, 2.5, 3.0])


def _default_n_jobs():
    n_cpu = os.cpu_count() or 1
    return max(1, n_cpu - 1)


def _default_blas_threads(n_jobs, blas_threads):
    if blas_threads is not None:
        return blas_threads
    if n_jobs > 1:
        return 1
    return None


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run an end-to-end MELDz fit and write diagnostic plots."
    )
    parser.add_argument(
        "--fixture-root",
        type=Path,
        default=ROOT / "validation" / "r_parity" / "fixtures",
        help="Directory containing bundled fixture spectra.",
    )
    parser.add_argument("--spectrum", default="spec_00004")
    parser.add_argument(
        "--grid",
        choices=("full", "smoke"),
        default="full",
        help="'full' is the real analysis grid; 'smoke' is a quick syntax check only.",
    )
    parser.add_argument(
        "--n-jobs",
        default="auto",
        help="Parallel workers for grid evaluation. Use 'auto' or an integer.",
    )
    parser.add_argument(
        "--blas-threads",
        type=int,
        default=None,
        help="BLAS/LAPACK threads per worker. Defaults to 1 when --n-jobs > 1.",
    )
    parser.add_argument("--n-predictive-draws", type=int, default=500)
    parser.add_argument("--n-parameter-draws", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260616)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "example_fit",
    )
    return parser.parse_args()


def load_grid(spec_dir, grid):
    grid_name = "param_grid.csv" if grid == "full" else "mode_grid.csv"
    grid_data = pd.read_csv(spec_dir / grid_name)
    zeta_grid = grid_data["zeta"].drop_duplicates().to_numpy(float)
    return zeta_grid, DEFAULT_DELTA_GRID


def parse_n_jobs(value):
    if str(value).lower() == "auto":
        return _default_n_jobs()
    n_jobs = int(value)
    if n_jobs < 1:
        raise ValueError("--n-jobs must be 'auto' or a positive integer")
    return n_jobs


def write_summary(result, out_dir):
    pd.DataFrame(
        [
            {
                "log_BF": result["log_BF"],
                "zeta_hat": result["zeta_hat"],
                "zeta_post_mean": result["zeta_post_mean"],
                "delta_hat": result["delta_hat"],
                "sigma2": result["sigma2"],
                "sigma2_source": result["sigma2_source"],
            }
        ]
    ).to_csv(out_dir / "fit_summary.csv", index=False)
    result["hpd_set"].to_csv(out_dir / "hpd_set.csv", index=False)
    result["zeta_posterior"].to_csv(out_dir / "zeta_posterior.csv", index=False)


def save_fig(fig, path, tight=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    if tight:
        fig.tight_layout()
    fig.savefig(path, dpi=180)


@contextmanager
def timed_step(rows, label):
    started = time.perf_counter()
    yield
    rows.append({"step": label, "seconds": time.perf_counter() - started})


def main():
    args = parse_args()
    n_jobs = parse_n_jobs(args.n_jobs)
    blas_threads = _default_blas_threads(n_jobs, args.blas_threads)
    warnings.filterwarnings(
        "ignore",
        message="invalid value encountered in divide",
        category=RuntimeWarning,
        module="truncnorm.truncnorm",
    )
    spec_dir = args.fixture_root / args.spectrum
    out_dir = args.output_dir / args.spectrum
    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(out_dir / ".matplotlib-cache"))

    data = pd.read_csv(spec_dir / "data.csv")
    y = data["flux"].to_numpy(float)
    hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
    zeta_grid, delta_grid = load_grid(spec_dir, args.grid)
    timing_rows = []
    if args.grid == "smoke":
        print("Using --grid smoke: quick syntax check only, not a scientific fit.")
    print(
        f"Fitting {args.spectrum} on {len(zeta_grid)} redshift points "
        f"and {len(delta_grid)} line-width points with n_jobs={n_jobs}, "
        f"blas_threads={blas_threads}."
    )

    print("[1/5] Fitting redshift and line-width grid...")
    with timed_step(timing_rows, "fit"):
        result = meldz.fit(
            y,
            hyperparams,
            zeta_grid=zeta_grid,
            delta_grid=delta_grid,
            zeta_resolution=0.001,
            eta_moment_backend="truncnorm-package",
            n_jobs=n_jobs,
            blas_threads=blas_threads,
        )
    print("[2/5] Writing fit summaries...")
    with timed_step(timing_rows, "write fit summaries"):
        write_summary(result, out_dir)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("[3/5] Creating observed-spectrum and MAP-fit plots...")
    with timed_step(timing_rows, "spectrum and MAP-fit plots"):
        fig, _ax = meldz.plot_spectrum(data)
        save_fig(fig, out_dir / "observed_spectrum.png")
        plt.close(fig)

        fig, _ax = meldz.plot_fitted_spectrum(data, result, hyperparams)
        save_fig(fig, out_dir / "map_fit.png")
        plt.close(fig)

    print("[4/5] Drawing posterior predictive samples and plot...")
    with timed_step(timing_rows, "posterior predictive draws and plot"):
        predictive_draws = meldz.sample_posterior_predictive(
            y,
            hyperparams,
            result,
            n=args.n_predictive_draws,
            seed=args.seed,
        )
        predictive = meldz.posterior_predictive_summary(data, predictive_draws)
        predictive.to_csv(out_dir / "posterior_predictive_summary.csv", index=False)
        fig, _ax = meldz.plot_posterior_predictive(predictive)
        save_fig(fig, out_dir / "posterior_predictive.png")
        plt.close(fig)

    print("[5/5] Drawing posterior parameter samples and redshift/eta plot...")
    with timed_step(timing_rows, "posterior parameter draws and redshift/eta plot"):
        parameter_draws = meldz.sample_posterior_parameters(
            y,
            hyperparams,
            result,
            n=args.n_parameter_draws,
            seed=args.seed + 1,
            inactive_value=0.0,
            include_fixed_companions=True,
        )
        parameter_draws.to_csv(out_dir / "posterior_parameter_draws.csv", index=False)
        fig, _axes = meldz.plot_redshift_eta_summary(
            parameter_draws,
            result,
            prob_scale="log",
            cmap="gray_r",
        )
        save_fig(fig, out_dir / "redshift_eta_summary.png", tight=False)
        plt.close(fig)

    print(f"Wrote MELDz example outputs to {out_dir}")
    print(
        pd.read_csv(out_dir / "fit_summary.csv").to_string(index=False)
    )
    timing = pd.DataFrame(timing_rows)
    timing.loc[len(timing)] = {"step": "total", "seconds": timing["seconds"].sum()}
    timing.to_csv(out_dir / "runtime_summary.csv", index=False)
    print("\nRuntime breakdown:")
    print(timing.to_string(index=False, formatters={"seconds": "{:.2f}".format}))


if __name__ == "__main__":
    main()
