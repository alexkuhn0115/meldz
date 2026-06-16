#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import logsumexp


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from meldz import load_hyperparams_from_fixture
from meldz.model import get_active
from scripts.blas_threads import blas_thread_context, default_blas_threads
from experiments.sampler_comparisons.run_dynesty_explicit_eta_smoke import run_dynesty_explicit_eta_smoke
from experiments.sampler_comparisons.run_dynesty_marginalized_eta_smoke import (
    continuous_grid_reference,
    restricted_prior_mass,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Partitioned fixed-active-set explicit-eta dynesty smoke run."
    )
    parser.add_argument("--spectrum", default="spec_00004")
    parser.add_argument(
        "--fixture-root",
        type=Path,
        default=ROOT / "fixtures" / "parity",
    )
    parser.add_argument("--nlive", type=int, default=50)
    parser.add_argument("--dlogz", type=float, default=5.0)
    parser.add_argument("--maxiter", type=int, default=300)
    parser.add_argument("--sample", default="rwalk")
    parser.add_argument("--bound", default="single")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--eta-box-scale", type=float, default=4.0)
    parser.add_argument("--delta-lower", type=float, default=1.0)
    parser.add_argument("--delta-upper", type=float, default=3.0)
    parser.add_argument("--max-partitions", type=int, default=None)
    parser.add_argument("--min-prior-mass", type=float, default=0.0)
    parser.add_argument("--include-empty-active", action="store_true")
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--blas-threads", type=int, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "dynesty_partitioned_explicit_eta.csv",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=ROOT / "outputs" / "dynesty_partitioned_explicit_eta_summary.csv",
    )
    return parser.parse_args()


def _active_tuple(active_row):
    return tuple(np.where(np.asarray(active_row, dtype=int) == 1)[0] + 1)


def build_fixed_active_partitions(hyperparams, zeta_grid, delta_bounds=(1.0, 3.0)):
    zeta_grid = np.sort(np.asarray(zeta_grid, dtype=float))
    if zeta_grid.size == 0:
        raise ValueError("zeta_grid must be nonempty")
    active = get_active(hyperparams.lambdas, zeta_grid, hyperparams)["active"]
    rows = []
    start = 0
    current = _active_tuple(active[0])
    for idx in range(1, zeta_grid.size):
        key = _active_tuple(active[idx])
        if key != current:
            rows.append((start, idx - 1, current))
            start = idx
            current = key
    rows.append((start, zeta_grid.size - 1, current))

    out = []
    for partition_index, (start, end, active_idx) in enumerate(rows):
        lower = float(zeta_grid[start])
        upper = float(zeta_grid[end])
        prior_mass = (
            restricted_prior_mass(hyperparams, (lower, upper), delta_bounds)
            if lower < upper
            else 0.0
        )
        out.append(
            {
                "partition_index": partition_index,
                "zeta_lower": lower,
                "zeta_upper": upper,
                "K": len(active_idx),
                "active_idx": active_idx,
                "active_idx_text": " ".join(str(x) for x in active_idx),
                "prior_mass": float(prior_mass),
                "n_zeta_grid": int(end - start + 1),
            }
        )
    return pd.DataFrame(out)


def combine_partition_logz(partitions):
    partitions = partitions.copy()
    if partitions.empty or "prior_mass" not in partitions or "dynesty_logz" not in partitions:
        return -np.inf
    mask = (
        (partitions["prior_mass"].to_numpy(float) > 0.0)
        & np.isfinite(partitions["dynesty_logz"].to_numpy(float))
    )
    if not np.any(mask):
        return -np.inf
    terms = (
        np.log(partitions.loc[mask, "prior_mass"].to_numpy(float))
        + partitions.loc[mask, "dynesty_logz"].to_numpy(float)
    )
    return float(logsumexp(terms))


def select_partitions(partitions, max_partitions=None, min_prior_mass=0.0, include_empty_active=False):
    selected = partitions.copy()
    selected = selected[selected["prior_mass"] > float(min_prior_mass)]
    if not include_empty_active:
        selected = selected[selected["K"] > 0]
    if max_partitions is not None:
        selected = selected.sort_values("prior_mass", ascending=False).head(int(max_partitions))
    return selected.sort_values("partition_index").reset_index(drop=True)


def run_one_partition(
    spec_dir,
    part,
    run_index,
    nlive=50,
    dlogz=5.0,
    maxiter=300,
    seed=123,
    sample="rwalk",
    bound="single",
    eta_box_scale=4.0,
    delta_bounds=(1.0, 3.0),
    blas_threads=None,
):
    row = part.to_dict()
    if row["K"] == 0 or row["prior_mass"] <= 0.0:
        row.update(
            {
                "dynesty_logz": -np.inf,
                "dynesty_logzerr": np.nan,
                "runtime_seconds": 0.0,
                "niter": 0,
                "ncall": 0,
                "status": "skipped",
            }
        )
        return row
    try:
        with blas_thread_context(blas_threads):
            dynesty_row = run_dynesty_explicit_eta_smoke(
                spec_dir,
                nlive=nlive,
                dlogz=dlogz,
                maxiter=maxiter,
                seed=seed + int(run_index),
                sample=sample,
                bound=bound,
                zeta_bounds=(row["zeta_lower"], row["zeta_upper"]),
                delta_bounds=delta_bounds,
                eta_box_scale=eta_box_scale,
                full_redshift=False,
            )
        dynesty_row.pop("parameterization", None)
        row.update(dynesty_row)
        row["status"] = "ok"
    except Exception as exc:
        row.update(
            {
                "dynesty_logz": -np.inf,
                "dynesty_logzerr": np.nan,
                "runtime_seconds": np.nan,
                "niter": 0,
                "ncall": 0,
                "status": f"error: {exc}",
            }
        )
    return row


def run_partitioned_dynesty(
    spec_dir,
    nlive=50,
    dlogz=5.0,
    maxiter=300,
    seed=123,
    sample="rwalk",
    bound="single",
    eta_box_scale=4.0,
    delta_bounds=(1.0, 3.0),
    max_partitions=None,
    min_prior_mass=0.0,
    include_empty_active=False,
    n_jobs=1,
    blas_threads=None,
):
    n_jobs = int(n_jobs)
    if n_jobs < 1:
        raise ValueError("n_jobs must be >= 1")
    blas_threads = default_blas_threads(n_jobs, blas_threads)
    hyperparams, _basis = load_hyperparams_from_fixture(spec_dir)
    param_grid = pd.read_csv(spec_dir / "param_grid.csv")
    all_partitions = build_fixed_active_partitions(
        hyperparams,
        param_grid["zeta"].drop_duplicates().to_numpy(float),
        delta_bounds=delta_bounds,
    )
    selected = select_partitions(
        all_partitions,
        max_partitions=max_partitions,
        min_prior_mass=min_prior_mass,
        include_empty_active=include_empty_active,
    )

    started = time.perf_counter()
    partition_items = list(selected.iterrows())
    if n_jobs == 1 or len(partition_items) <= 1:
        rows = [
            run_one_partition(
                spec_dir,
                part,
                run_index,
                nlive=nlive,
                dlogz=dlogz,
                maxiter=maxiter,
                seed=seed,
                sample=sample,
                bound=bound,
                eta_box_scale=eta_box_scale,
                delta_bounds=delta_bounds,
                blas_threads=blas_threads,
            )
            for run_index, part in partition_items
        ]
    else:
        try:
            from joblib import Parallel, delayed
        except ImportError as exc:
            raise RuntimeError("joblib is required when n_jobs > 1") from exc
        rows = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(run_one_partition)(
                spec_dir,
                part,
                run_index,
                nlive=nlive,
                dlogz=dlogz,
                maxiter=maxiter,
                seed=seed,
                sample=sample,
                bound=bound,
                eta_box_scale=eta_box_scale,
                delta_bounds=delta_bounds,
                blas_threads=blas_threads,
            )
            for run_index, part in partition_items
        )

    results = pd.DataFrame(rows)
    combined_logz = combine_partition_logz(results)
    global_grid = continuous_grid_reference(spec_dir, conditional=False)
    summary = pd.DataFrame(
        [
            {
                "spectrum": spec_dir.name,
                "n_partitions_total": int(len(all_partitions)),
                "n_partitions_run": int(len(results)),
                "covered_prior_mass": float(results["prior_mass"].sum()) if len(results) else 0.0,
                "combined_dynesty_logz": combined_logz,
                "global_marginalized_grid_logz": global_grid["logz_continuous_grid"],
                "combined_minus_grid": combined_logz - global_grid["logz_continuous_grid"],
                "runtime_seconds": float(time.perf_counter() - started),
                "ncall_total": int(results["ncall"].sum()) if len(results) else 0,
                "sample": sample,
                "bound": bound,
                "nlive": nlive,
                "dlogz": dlogz,
                "maxiter": maxiter,
                "eta_box_scale": eta_box_scale,
                "n_jobs": n_jobs,
                "blas_threads": blas_threads if blas_threads is not None else np.nan,
            }
        ]
    )
    return results, summary


def main():
    args = parse_args()
    spec_dir = args.fixture_root / args.spectrum
    results, summary = run_partitioned_dynesty(
        spec_dir,
        nlive=args.nlive,
        dlogz=args.dlogz,
        maxiter=args.maxiter,
        seed=args.seed,
        sample=args.sample,
        bound=args.bound,
        eta_box_scale=args.eta_box_scale,
        delta_bounds=(args.delta_lower, args.delta_upper),
        max_partitions=args.max_partitions,
        min_prior_mass=args.min_prior_mass,
        include_empty_active=args.include_empty_active,
        n_jobs=args.n_jobs,
        blas_threads=args.blas_threads,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.summary_output, index=False)
    print(summary.to_string(index=False))
    print(f"Wrote partition results to {args.output}")
    print(f"Wrote partition summary to {args.summary_output}")


if __name__ == "__main__":
    main()
