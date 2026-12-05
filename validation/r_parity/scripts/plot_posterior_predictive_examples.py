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
    fit_linedet_grid,
    load_hyperparams_from_fixture,
    posterior_predictive_summary,
    sample_posterior_predictive,
)
from meldz.plotting import plot_posterior_predictive
from validation.r_parity.scripts.blas_threads import blas_thread_context, default_blas_threads
from validation.r_parity.scripts.run_reproducible_examples import MVN_CDF_PRESETS


DEFAULT_SPECTRA = ["spec_00004", "spec_00033", "spec_02263"]
DEFAULT_DELTA_GRID = np.array([1.0, 1.5, 2.0, 2.5, 3.0])


def parse_args():
    parser = argparse.ArgumentParser(
        description="Draw posterior predictive spectra and plot manuscript-style PPC figures."
    )
    parser.add_argument(
        "--fixture-root",
        type=Path,
        default=ROOT / "validation" / "r_parity" / "fixtures",
    )
    parser.add_argument("--spectra", nargs="+", default=DEFAULT_SPECTRA)
    parser.add_argument("--n-draws", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260615)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--blas-threads", type=int, default=None)
    parser.add_argument(
        "--mvn-cdf-preset",
        choices=sorted(MVN_CDF_PRESETS),
        default="r-default",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "python_posterior_predictive_examples.png",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=ROOT / "outputs" / "python_posterior_predictive_examples.csv",
    )
    parser.add_argument(
        "--individual-dir",
        type=Path,
        default=ROOT / "outputs" / "posterior_predictive_examples",
        help="Directory for one PNG per spectrum.",
    )
    parser.add_argument(
        "--no-titles",
        action="store_true",
        help="Do not add spectrum titles to the combined plot.",
    )
    return parser.parse_args()


def run_one(spec_dir, n_draws, seed, n_jobs, blas_threads, mvn_cdf_preset):
    data = pd.read_csv(spec_dir / "data.csv")
    y = data["flux"].to_numpy(float)
    summary = pd.read_csv(spec_dir / "summary.csv").iloc[0]
    hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
    zeta_grid = pd.read_csv(spec_dir / "param_grid.csv")["zeta"].drop_duplicates().to_numpy(float)

    started = time.perf_counter()
    with blas_thread_context(blas_threads):
        fit = fit_linedet_grid(
            y,
            hyperparams,
            zeta_grid=zeta_grid,
            delta_grid=DEFAULT_DELTA_GRID,
            sigma2=float(summary["sigma2"]),
            zeta_resolution=0.001,
            cov_case=1,
            eta_moment_backend="truncnorm-package",
            n_jobs=n_jobs,
            mvn_cdf_options=MVN_CDF_PRESETS[mvn_cdf_preset],
            blas_threads=blas_threads,
        )
    draws = sample_posterior_predictive(
        y,
        hyperparams,
        fit,
        n=n_draws,
        seed=seed,
    )
    pred = posterior_predictive_summary(data, draws)
    pred.insert(0, "spectrum", spec_dir.name)
    return pred, time.perf_counter() - started


def plot_predictive(summaries, path, show_titles=True):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    spectra = summaries["spectrum"].drop_duplicates().tolist()
    fig, axes = plt.subplots(
        len(spectra),
        1,
        figsize=(9.0, 3.2 * len(spectra)),
        sharex=True,
        squeeze=False,
    )
    for ax, spec_name in zip(axes.ravel(), spectra):
        curr = summaries[summaries["spectrum"] == spec_name].sort_values("wavelength")
        plot_posterior_predictive(curr, ax=ax)
        if show_titles:
            ax.set_title(spec_name)
    axes[-1, 0].set_xlabel("Observed wavelength (um)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_individual_plots(summaries, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    for spec_name in summaries["spectrum"].drop_duplicates():
        curr = summaries[summaries["spectrum"] == spec_name].sort_values("wavelength")
        fig, ax = plot_posterior_predictive(curr)
        fig.tight_layout()
        fig.savefig(out_dir / f"{spec_name}.png", dpi=180)
        plt.close(fig)


def main():
    args = parse_args()
    blas_threads = default_blas_threads(args.n_jobs, args.blas_threads)
    summaries = []
    runtime_rows = []
    for i, spec_name in enumerate(args.spectra):
        pred, runtime = run_one(
            args.fixture_root / spec_name,
            n_draws=args.n_draws,
            seed=args.seed + i,
            n_jobs=args.n_jobs,
            blas_threads=blas_threads,
            mvn_cdf_preset=args.mvn_cdf_preset,
        )
        summaries.append(pred)
        runtime_rows.append({"spectrum": spec_name, "runtime_seconds": runtime})
    out = pd.concat(summaries, ignore_index=True)
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.summary_output, index=False)
    plot_predictive(out, args.output, show_titles=not args.no_titles)
    write_individual_plots(out, args.individual_dir)
    print(pd.DataFrame(runtime_rows).to_string(index=False))
    print(f"Wrote posterior predictive summary to {args.summary_output}")
    print(f"Wrote posterior predictive plot to {args.output}")
    print(f"Wrote individual posterior predictive plots to {args.individual_dir}")


if __name__ == "__main__":
    main()
