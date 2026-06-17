#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import betainc, betaincinv, logsumexp


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from meldz import R_MVN_CDF_OPTIONS, compute_null_model, make_alt_context
from experiments.sampler_comparisons.extensions import marginalized_eta_loglikelihood, marginalized_eta_prior_transform
from meldz.model import load_hyperparams_from_fixture, scaled_beta_logpdf


def parse_args():
    parser = argparse.ArgumentParser(
        description="Tiny dynesty smoke run for fixed-sigma2, eta-marginalized model."
    )
    parser.add_argument("--spectrum", default="spec_00004")
    parser.add_argument(
        "--fixture-root",
        type=Path,
        default=ROOT / "validation" / "r_parity" / "fixtures",
    )
    parser.add_argument("--nlive", type=int, default=200)
    parser.add_argument("--dlogz", type=float, default=1.0)
    parser.add_argument("--maxiter", type=int, default=None)
    parser.add_argument("--sample", default="unif")
    parser.add_argument("--bound", default="multi")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--zeta-lower", type=float, default=None)
    parser.add_argument("--zeta-upper", type=float, default=None)
    parser.add_argument("--delta-lower", type=float, default=1.0)
    parser.add_argument("--delta-upper", type=float, default=3.0)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "dynesty_marginalized_eta_smoke.csv",
    )
    return parser.parse_args()


def _load_fixture_model(spec_dir):
    data = pd.read_csv(spec_dir / "data.csv")
    y = data["flux"].to_numpy(float)
    hyperparams, _basis = load_hyperparams_from_fixture(spec_dir)
    summary = pd.read_csv(spec_dir / "summary.csv").iloc[0]
    sigma2 = float(summary["sigma2"])
    null_model = compute_null_model(y, hyperparams, sigma2=sigma2, cov_case=1)
    alt_context = make_alt_context(y, hyperparams, null_model, sigma2)
    return y, hyperparams, sigma2, null_model, alt_context


def _clean_bounds(bounds, default_bounds):
    if bounds is None:
        return tuple(default_bounds)
    lower = default_bounds[0] if bounds[0] is None else float(bounds[0])
    upper = default_bounds[1] if bounds[1] is None else float(bounds[1])
    if not lower < upper:
        raise ValueError(f"bounds must be increasing, got {bounds}")
    if lower < default_bounds[0] or upper > default_bounds[1]:
        raise ValueError(f"bounds {bounds} must lie within {default_bounds}")
    return lower, upper


def restricted_prior_mass(hyperparams, zeta_bounds=None, delta_bounds=None):
    """Prior probability of a rectangular local domain."""
    zeta_bounds = _clean_bounds(zeta_bounds, (hyperparams.zmin, hyperparams.zmax))
    delta_bounds = _clean_bounds(delta_bounds, (1.0, 3.0))
    zeta_width = hyperparams.zmax - hyperparams.zmin
    zeta_lo = (zeta_bounds[0] - hyperparams.zmin) / zeta_width
    zeta_hi = (zeta_bounds[1] - hyperparams.zmin) / zeta_width
    zeta_mass = float(
        betainc(hyperparams.a4, hyperparams.b4, zeta_hi)
        - betainc(hyperparams.a4, hyperparams.b4, zeta_lo)
    )
    delta_mass = (delta_bounds[1] - delta_bounds[0]) / (3.0 - 1.0)
    return float(zeta_mass * delta_mass)


def restricted_prior_transform(u, hyperparams, zeta_bounds=None, delta_bounds=None):
    """Conditional prior transform for theta=(zeta, delta) inside a local box."""
    u = np.asarray(u, dtype=float)
    if u.shape != (2,):
        raise ValueError("u must contain exactly two unit-cube coordinates")
    zeta_bounds = _clean_bounds(zeta_bounds, (hyperparams.zmin, hyperparams.zmax))
    delta_bounds = _clean_bounds(delta_bounds, (1.0, 3.0))
    zeta_width = hyperparams.zmax - hyperparams.zmin
    zeta_lo = (zeta_bounds[0] - hyperparams.zmin) / zeta_width
    zeta_hi = (zeta_bounds[1] - hyperparams.zmin) / zeta_width
    cdf_lo = float(betainc(hyperparams.a4, hyperparams.b4, zeta_lo))
    cdf_hi = float(betainc(hyperparams.a4, hyperparams.b4, zeta_hi))
    q = cdf_lo + float(np.clip(u[0], 0.0, 1.0)) * (cdf_hi - cdf_lo)
    if q <= 0.0:
        zeta_unit = zeta_lo
    elif q >= 1.0:
        zeta_unit = zeta_hi
    else:
        zeta_unit = float(betaincinv(hyperparams.a4, hyperparams.b4, q))
    zeta = hyperparams.zmin + zeta_width * zeta_unit
    delta = delta_bounds[0] + float(np.clip(u[1], 0.0, 1.0)) * (
        delta_bounds[1] - delta_bounds[0]
    )
    return np.array([zeta, delta], dtype=float)


def _filter_grid_to_bounds(grid, zeta_bounds, delta_bounds):
    mask = (
        (grid["zeta"] >= zeta_bounds[0])
        & (grid["zeta"] <= zeta_bounds[1])
        & (grid["delta"] >= delta_bounds[0])
        & (grid["delta"] <= delta_bounds[1])
    )
    return grid.loc[mask].copy()


def continuous_grid_reference(
    spec_dir,
    grid=None,
    zeta_bounds=None,
    delta_bounds=None,
    conditional=False,
):
    y, hyperparams, sigma2, null_model, alt_context = _load_fixture_model(spec_dir)
    if grid is None:
        grid = pd.read_csv(spec_dir / "param_grid.csv")
    zeta_bounds = _clean_bounds(zeta_bounds, (hyperparams.zmin, hyperparams.zmax))
    delta_bounds = _clean_bounds(delta_bounds, (1.0, 3.0))
    grid = grid.copy()
    grid = _filter_grid_to_bounds(grid, zeta_bounds, delta_bounds)
    if grid.empty:
        raise ValueError("No grid rows remain after applying restricted bounds")
    zeta_values = np.sort(grid["zeta"].drop_duplicates().to_numpy(float))
    delta_values = np.sort(grid["delta"].drop_duplicates().to_numpy(float))
    zeta_step = float(np.median(np.diff(zeta_values))) if len(zeta_values) > 1 else 0.001
    delta_step = float(np.median(np.diff(delta_values))) if len(delta_values) > 1 else 2.0
    prior_mass = restricted_prior_mass(hyperparams, zeta_bounds, delta_bounds)
    conditional_correction = -np.log(prior_mass) if conditional else 0.0

    if "log_joint" in grid.columns and len(delta_values) > 1:
        # Exported grid log_joint uses a discrete uniform prior over delta.
        # Convert it to a continuous uniform-density quadrature approximation.
        delta_prior_width = 3.0 - 1.0
        correction = np.log(len(delta_values) * delta_step / delta_prior_width)
        return {
            "logz_continuous_grid": float(
                logsumexp(grid["log_joint"].to_numpy(float))
                + correction
                + conditional_correction
            ),
            "n_rows": int(len(grid)),
            "zeta_step": zeta_step,
            "delta_step": delta_step,
            "restricted_prior_mass": prior_mass,
            "conditional_reference": bool(conditional),
        }

    log_terms = []
    for row in grid.itertuples(index=False):
        theta = np.array([float(row.zeta), float(row.delta)])
        loglik = marginalized_eta_loglikelihood(
            theta,
            y,
            hyperparams,
            sigma2=sigma2,
            null_model=null_model,
            alt_context=alt_context,
            mvn_cdf_options=R_MVN_CDF_OPTIONS,
        )
        if not np.isfinite(loglik):
            continue
        log_prior_zeta = float(
            scaled_beta_logpdf(
                theta[0],
                hyperparams.a4,
                hyperparams.b4,
                hyperparams.zmin,
                hyperparams.zmax,
            )
        )
        log_prior_delta = -np.log(3.0 - 1.0)
        log_terms.append(loglik + log_prior_zeta + log_prior_delta)
    return {
        "logz_continuous_grid": float(
            logsumexp(np.asarray(log_terms, dtype=float)) + np.log(zeta_step) + np.log(delta_step)
            + conditional_correction
        ),
        "n_rows": int(len(grid)),
        "zeta_step": zeta_step,
        "delta_step": delta_step,
        "restricted_prior_mass": prior_mass,
        "conditional_reference": bool(conditional),
    }


def run_dynesty_smoke(
    spec_dir,
    nlive=200,
    dlogz=1.0,
    maxiter=None,
    seed=123,
    sample="unif",
    bound="multi",
    zeta_bounds=None,
    delta_bounds=None,
):
    try:
        from dynesty import NestedSampler
    except ImportError as exc:
        raise RuntimeError("dynesty is required for this smoke run") from exc

    y, hyperparams, sigma2, null_model, alt_context = _load_fixture_model(spec_dir)

    default_zeta_bounds = (hyperparams.zmin, hyperparams.zmax)
    default_delta_bounds = (1.0, 3.0)
    zeta_bounds = _clean_bounds(zeta_bounds, default_zeta_bounds)
    delta_bounds = _clean_bounds(delta_bounds, default_delta_bounds)
    is_restricted = zeta_bounds != default_zeta_bounds or delta_bounds != default_delta_bounds

    def prior_transform(u):
        if is_restricted:
            return restricted_prior_transform(u, hyperparams, zeta_bounds, delta_bounds)
        return marginalized_eta_prior_transform(u, hyperparams)

    def loglikelihood(theta):
        return marginalized_eta_loglikelihood(
            theta,
            y,
            hyperparams,
            sigma2=sigma2,
            null_model=null_model,
            alt_context=alt_context,
            mvn_cdf_options=R_MVN_CDF_OPTIONS,
        )

    rng = np.random.default_rng(seed)
    started = time.perf_counter()
    sampler = NestedSampler(
        loglikelihood,
        prior_transform,
        ndim=2,
        nlive=nlive,
        bound=bound,
        sample=sample,
        rstate=rng,
    )
    sampler.run_nested(dlogz=dlogz, maxiter=maxiter, print_progress=False)
    runtime = time.perf_counter() - started
    results = sampler.results
    logz = float(results.logz[-1])
    logzerr = float(results.logzerr[-1])
    samples = np.asarray(results.samples)
    return {
        "spectrum": spec_dir.name,
        "nlive": nlive,
        "dlogz": dlogz,
        "maxiter": maxiter if maxiter is not None else np.nan,
        "seed": seed,
        "sample": sample,
        "bound": bound,
        "sigma2": sigma2,
        "dynesty_logz": logz,
        "dynesty_logzerr": logzerr,
        "runtime_seconds": runtime,
        "niter": int(results.niter),
        "ncall": int(np.sum(results.ncall)),
        "sample_zeta_mean": float(np.mean(samples[:, 0])),
        "sample_delta_mean": float(np.mean(samples[:, 1])),
        "zeta_lower": zeta_bounds[0],
        "zeta_upper": zeta_bounds[1],
        "delta_lower": delta_bounds[0],
        "delta_upper": delta_bounds[1],
        "restricted_prior_mass": restricted_prior_mass(hyperparams, zeta_bounds, delta_bounds),
        "conditional_reference": bool(is_restricted),
    }


def main():
    args = parse_args()
    spec_dir = args.fixture_root / args.spectrum
    row = run_dynesty_smoke(
        spec_dir,
        nlive=args.nlive,
        dlogz=args.dlogz,
        maxiter=args.maxiter,
        seed=args.seed,
        sample=args.sample,
        bound=args.bound,
        zeta_bounds=(args.zeta_lower, args.zeta_upper),
        delta_bounds=(args.delta_lower, args.delta_upper),
    )
    row.update(
        continuous_grid_reference(
            spec_dir,
            zeta_bounds=(args.zeta_lower, args.zeta_upper),
            delta_bounds=(args.delta_lower, args.delta_upper),
            conditional=bool(row["conditional_reference"]),
        )
    )
    row["logz_minus_grid"] = row["dynesty_logz"] - row["logz_continuous_grid"]
    out = pd.DataFrame([row])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(out.to_string(index=False))
    print(f"Wrote dynesty smoke summary to {args.output}")


if __name__ == "__main__":
    main()
