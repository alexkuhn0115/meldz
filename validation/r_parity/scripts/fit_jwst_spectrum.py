#!/usr/bin/env python3
"""Historical three-model analysis of prepared manuscript-format JWST spectra."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time
import warnings

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import meldz


CSV_FLOAT_FORMAT = "%.17g"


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
        description="Fit one prepared JWST spectrum and write MELDz outputs."
    )
    parser.add_argument(
        "--prepared-csv",
        type=Path,
        required=True,
        help="Long-form CSV created by validation/r_parity/scripts/prepare_jwst_dat.py.",
    )
    parser.add_argument(
        "--object-id",
        required=True,
        help="Five-digit object ID to fit, e.g. 00004.",
    )
    parser.add_argument(
        "--observed-interval",
        type=float,
        nargs=2,
        action="append",
        required=True,
        metavar=("LOWER", "UPPER"),
        help=(
            "Observed wavelength interval in microns. Repeat for each disjoint "
            "interval."
        ),
    )
    parser.add_argument(
        "--grid",
        choices=("full", "smoke"),
        default="full",
        help="'full' is the manuscript JWST grid; 'smoke' is a quick syntax check only.",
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
    parser.add_argument("--seed", type=int, default=20260617)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "jwst_fit",
    )
    return parser.parse_args()


def parse_n_jobs(value):
    if str(value).lower() == "auto":
        return _default_n_jobs()
    n_jobs = int(value)
    if n_jobs < 1:
        raise ValueError("--n-jobs must be 'auto' or a positive integer")
    return n_jobs


def save_fig(fig, path, tight=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    if tight:
        fig.tight_layout()
    fig.savefig(path, dpi=180)


def timed_step(rows, label):
    class Timer:
        def __enter__(self):
            self.started = time.perf_counter()
            return self

        def __exit__(self, *_exc):
            rows.append({"step": label, "seconds": time.perf_counter() - self.started})

    return Timer()


def write_summary(result, out_dir):
    pd.DataFrame(
        [
            {
                "log_BF_smooth_only": result["log_BF"],
                "log_BF_1_composite0": result["log_BF_1_composite0"],
                "posterior_probability_m00": result["posterior_probability_m00"],
                "posterior_probability_m01": result["posterior_probability_m01"],
                "posterior_probability_m0": result["posterior_probability_m0"],
                "posterior_probability_m1": result["posterior_probability_m1"],
                "structured_detected": result["structured_detected"],
                "high_confidence_structured": result[
                    "high_confidence_structured"
                ],
                "zeta_hat": result["zeta_hat"],
                "delta_hat": result["delta_hat"],
                "sigma2": result["sigma2"],
                "sigma2_alt": result["sigma2_alt"],
                "sigma2_null": result["sigma2_null"],
                "sigma2_convention": result["sigma2_convention"],
                "sigma2_source": result["sigma2_source"],
            }
        ]
    ).to_csv(out_dir / "fit_summary.csv", index=False, float_format=CSV_FLOAT_FORMAT)
    result["hpd_set"].to_csv(out_dir / "hpd_set.csv", index=False, float_format=CSV_FLOAT_FORMAT)
    result["zeta_posterior"].to_csv(
        out_dir / "zeta_posterior.csv",
        index=False,
        float_format=CSV_FLOAT_FORMAT,
    )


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

    data = meldz.load_prepared_spectrum(args.prepared_csv, args.object_id)
    setup = meldz.build_jwst_setup(
        data,
        observed_intervals=args.observed_interval,
    )
    zeta_grid = setup.zeta_grid
    if args.grid == "smoke":
        print("Using --grid smoke: quick syntax check only, not a scientific fit.")
        zeta_grid = zeta_grid[::200]

    object_id = data["object_id"].iloc[0] if "object_id" in data.columns else args.object_id
    out_dir = args.output_dir / str(object_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(out_dir / ".matplotlib-cache"))

    y = data["flux"].to_numpy(float)
    timing_rows = []
    print(
        f"Fitting object {object_id} on {len(zeta_grid)} redshift points "
        f"and {len(setup.delta_grid)} line-width points with n_jobs={n_jobs}, "
        f"blas_threads={blas_threads}."
    )

    print("[1/6] Fitting redshift and line-width grid...")
    with timed_step(timing_rows, "fit"):
        result = meldz.fit_composite_linedet(
            y,
            setup.hyperparams,
            zeta_grid=zeta_grid,
            delta_grid=setup.delta_grid,
            delta_prior_weights=setup.delta_prior_weights,
            zeta_resolution=setup.zeta_resolution,
            eta_moment_backend="truncnorm-package",
            n_jobs=n_jobs,
            blas_threads=blas_threads,
        )

    print("[2/6] Writing fit summaries...")
    with timed_step(timing_rows, "write fit summaries"):
        write_summary(result, out_dir)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("[3/6] Creating observed-spectrum and MAP-fit plots...")
    with timed_step(timing_rows, "spectrum and MAP-fit plots"):
        fig, _ax = meldz.plot_spectrum(data)
        save_fig(fig, out_dir / "observed_spectrum.png")
        plt.close(fig)

        fig, _ax = meldz.plot_fitted_spectrum(data, result, setup.hyperparams)
        save_fig(fig, out_dir / "map_fit.png")
        plt.close(fig)

    print("[4/6] Creating smooth-only posterior-odds sensitivity diagnostic...")
    with timed_step(timing_rows, "smooth-only posterior odds sensitivity"):
        sensitivity = meldz.posterior_odds_sensitivity(result["log_BF"])
        sensitivity.to_csv(
            out_dir / "posterior_odds_sensitivity.csv",
            index=False,
            float_format=CSV_FLOAT_FORMAT,
        )
        fig, _ax = meldz.plot_posterior_odds_sensitivity(
            sensitivity,
            default_prior_prob_alt=0.1,
        )
        fig.savefig(out_dir / "posterior_odds_sensitivity.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    print("[5/6] Drawing posterior predictive samples and plot...")
    with timed_step(timing_rows, "posterior predictive draws and plot"):
        predictive_draws = meldz.sample_posterior_predictive(
            y,
            setup.hyperparams,
            result,
            n=args.n_predictive_draws,
            seed=args.seed,
        )
        predictive = meldz.posterior_predictive_summary(data, predictive_draws)
        predictive.to_csv(
            out_dir / "posterior_predictive_summary.csv",
            index=False,
            float_format=CSV_FLOAT_FORMAT,
        )
        fig, _ax = meldz.plot_posterior_predictive(predictive)
        save_fig(fig, out_dir / "posterior_predictive.png")
        plt.close(fig)

    print("[6/6] Drawing posterior parameter samples and redshift/eta plot...")
    with timed_step(timing_rows, "posterior parameter draws and redshift/eta plot"):
        parameter_draws = meldz.sample_posterior_parameters(
            y,
            setup.hyperparams,
            result,
            n=args.n_parameter_draws,
            seed=args.seed + 1,
            inactive_value=0.0,
            include_fixed_companions=True,
        )
        parameter_draws.to_csv(
            out_dir / "posterior_parameter_draws.csv",
            index=False,
            float_format=CSV_FLOAT_FORMAT,
        )
        fig, _axes = meldz.plot_redshift_eta_summary(
            parameter_draws,
            result,
            prob_scale="log",
            cmap="gray_r",
        )
        save_fig(fig, out_dir / "redshift_eta_summary.png", tight=False)
        plt.close(fig)

    print(f"Wrote MELDz outputs to {out_dir}")
    print(pd.read_csv(out_dir / "fit_summary.csv").to_string(index=False))
    timing = pd.DataFrame(timing_rows)
    timing.loc[len(timing)] = {"step": "total", "seconds": timing["seconds"].sum()}
    timing.to_csv(out_dir / "runtime_summary.csv", index=False, float_format=CSV_FLOAT_FORMAT)
    print("\nRuntime breakdown:")
    print(timing.to_string(index=False, formatters={"seconds": "{:.2f}".format}))


if __name__ == "__main__":
    main()
