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

from meldz.model import compute_null_model, evaluate_param_grid_rows, load_hyperparams_from_fixture
from validation.r_parity.scripts.blas_threads import blas_thread_context, default_blas_threads


DELTA_GRID = np.array([1.0, 1.5, 2.0, 2.5, 3.0])


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark parallel grid-row evaluation against an exported R fixture grid."
    )
    parser.add_argument(
        "--fixture-root",
        type=Path,
        default=ROOT / "validation" / "r_parity" / "fixtures",
    )
    parser.add_argument("--spectrum", default="spec_00004")
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--n-sample", type=int, default=120)
    parser.add_argument("--zeta-resolution", type=float, default=0.001)
    parser.add_argument(
        "--blas-threads",
        type=int,
        default=None,
        help="BLAS/OpenMP threads per process. Defaults to 1 when --n-jobs > 1.",
    )
    parser.add_argument(
        "--compare-serial",
        action="store_true",
        help="Also run the same sampled rows serially and compare to the parallel result.",
    )
    return parser.parse_args()


def build_sample_grid(full_grid, mode_grid, n_sample):
    n_sample = min(int(n_sample), len(full_grid))
    sampled = full_grid.iloc[
        np.linspace(0, len(full_grid) - 1, n_sample, dtype=int)
    ][["zeta", "delta"]]
    return (
        pd.concat([sampled, mode_grid[["zeta", "delta"]]], ignore_index=True)
        .drop_duplicates()
        .reset_index(drop=True)
    )


def evaluate_sample(spec_dir, n_jobs, n_sample, zeta_resolution, blas_threads=None):
    hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
    data = pd.read_csv(spec_dir / "data.csv")
    y = data["flux"].to_numpy(float)
    sigma2 = float(pd.read_csv(spec_dir / "summary.csv").iloc[0]["sigma2"])
    null_model = compute_null_model(y, hyperparams, sigma2=sigma2, cov_case=1)
    full_grid = pd.read_csv(spec_dir / "param_grid.csv")
    mode_grid = pd.read_csv(spec_dir / "mode_grid.csv")
    sample_grid = build_sample_grid(full_grid, mode_grid, n_sample=n_sample)

    started = time.perf_counter()
    with blas_thread_context(blas_threads):
        result = evaluate_param_grid_rows(
            y,
            hyperparams,
            sample_grid,
            null_model=null_model,
            sigma2=sigma2,
            zeta_resolution=zeta_resolution,
            delta_prior_values=DELTA_GRID,
            n_jobs=n_jobs,
            blas_threads=blas_threads,
        )
    elapsed = time.perf_counter() - started
    merged = full_grid[["zeta", "delta", "log_joint"]].merge(
        result[["zeta", "delta", "log_joint"]],
        on=["zeta", "delta"],
        suffixes=("_r", "_py"),
    )
    r_finite = np.isfinite(merged["log_joint_r"])
    py_finite = np.isfinite(merged["log_joint_py"])
    finite_both = r_finite & py_finite
    if finite_both.any():
        max_finite_abs_diff = float(
            np.max(
                np.abs(
                    merged.loc[finite_both, "log_joint_py"]
                    - merged.loc[finite_both, "log_joint_r"]
                )
            )
        )
    else:
        max_finite_abs_diff = np.nan

    return {
        "result": result,
        "sample_rows": len(result),
        "full_rows": len(full_grid),
        "elapsed_seconds": elapsed,
        "estimated_full_grid_seconds": elapsed / len(result) * len(full_grid),
        "finite_overlap_rows": int(finite_both.sum()),
        "r_finite_python_nonfinite_rows": int((r_finite & ~py_finite).sum()),
        "python_finite_r_nonfinite_rows": int((~r_finite & py_finite).sum()),
        "max_finite_r_log_joint_abs_diff": max_finite_abs_diff,
    }


def main():
    args = parse_args()
    blas_threads = default_blas_threads(args.n_jobs, args.blas_threads)
    spec_dir = args.fixture_root / args.spectrum
    if not spec_dir.exists():
        raise FileNotFoundError(f"missing fixture directory: {spec_dir}")

    parallel = evaluate_sample(
        spec_dir,
        n_jobs=args.n_jobs,
        n_sample=args.n_sample,
        zeta_resolution=args.zeta_resolution,
        blas_threads=blas_threads,
    )
    print(f"spectrum={args.spectrum}")
    print(f"n_jobs={args.n_jobs}")
    print(f"blas_threads={blas_threads}")
    print(f"sample_rows={parallel['sample_rows']}")
    print(f"full_rows={parallel['full_rows']}")
    print(f"elapsed_seconds={parallel['elapsed_seconds']:.3f}")
    print(f"estimated_full_grid_seconds={parallel['estimated_full_grid_seconds']:.1f}")
    print(f"finite_overlap_rows={parallel['finite_overlap_rows']}")
    print(f"r_finite_python_nonfinite_rows={parallel['r_finite_python_nonfinite_rows']}")
    print(f"python_finite_r_nonfinite_rows={parallel['python_finite_r_nonfinite_rows']}")
    print(f"max_finite_r_log_joint_abs_diff={parallel['max_finite_r_log_joint_abs_diff']:.6g}")

    if args.compare_serial:
        serial = evaluate_sample(
            spec_dir,
            n_jobs=1,
            n_sample=args.n_sample,
            zeta_resolution=args.zeta_resolution,
            blas_threads=args.blas_threads,
        )
        pd.testing.assert_frame_equal(parallel["result"], serial["result"])
        print(f"serial_elapsed_seconds={serial['elapsed_seconds']:.3f}")
        print("parallel_matches_serial=True")


if __name__ == "__main__":
    main()
