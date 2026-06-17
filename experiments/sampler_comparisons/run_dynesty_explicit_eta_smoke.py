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

from meldz import R_MVN_CDF_OPTIONS, compute_null_model, make_alt_context
from meldz.model import (
    compute_phi_matrix,
    get_active,
    get_constraints,
    load_hyperparams_from_fixture,
    log_mvn_density,
    mvn_upper_orthant_logprob,
    scaled_beta_logpdf,
)
from experiments.sampler_comparisons.run_dynesty_marginalized_eta_smoke import (
    _clean_bounds,
    continuous_grid_reference,
    restricted_prior_transform,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Restricted dynesty smoke run for fixed-sigma2, explicit-eta model."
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
    parser.add_argument("--full-redshift", action="store_true")
    parser.add_argument("--zeta-lower", type=float, default=None)
    parser.add_argument("--zeta-upper", type=float, default=None)
    parser.add_argument("--delta-lower", type=float, default=1.0)
    parser.add_argument("--delta-upper", type=float, default=3.0)
    parser.add_argument("--eta-box-scale", type=float, default=4.0)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "dynesty_explicit_eta_smoke.csv",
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


def _active_indices(hyperparams, zeta):
    active_obj = get_active(hyperparams.lambdas, np.array([zeta]), hyperparams)
    active = active_obj["active"].ravel()
    return np.where(active == 1)[0] + 1


def explicit_eta_parameterization(
    hyperparams,
    zeta_bounds,
    delta_bounds=(1.0, 3.0),
    eta_box_scale=4.0,
):
    zeta_bounds = _clean_bounds(zeta_bounds, (hyperparams.zmin, hyperparams.zmax))
    delta_bounds = _clean_bounds(delta_bounds, (1.0, 3.0))
    zetas = np.array([zeta_bounds[0], np.mean(zeta_bounds), zeta_bounds[1]], dtype=float)
    active_sets = [tuple(_active_indices(hyperparams, zeta)) for zeta in zetas]
    if len(set(active_sets)) != 1:
        raise ValueError(f"restricted zeta window changes active line set: {active_sets}")
    active_idx = np.array(active_sets[0], dtype=int)
    if active_idx.size == 0:
        raise ValueError("restricted zeta window has no active eta parameters")

    active_mask = np.zeros(hyperparams.a2_vec.size, dtype=bool)
    active_mask[active_idx - 1] = True
    eta_mean = hyperparams.a2_vec[active_mask]
    eta_sd = hyperparams.b2_vec[active_mask]
    eta_lower = np.maximum(0.0, eta_mean - float(eta_box_scale) * eta_sd)
    eta_upper = eta_mean + float(eta_box_scale) * eta_sd
    eta_upper = np.maximum(eta_upper, eta_lower + 1.0e-8)
    D, d = get_constraints(active_idx)
    prior_cov = np.diag(eta_sd**2)
    log_constraint_prob = mvn_upper_orthant_logprob(
        D @ eta_mean,
        D @ prior_cov @ D.T,
        d,
        options=R_MVN_CDF_OPTIONS,
    )
    return {
        "zeta_bounds": zeta_bounds,
        "delta_bounds": delta_bounds,
        "active_idx": active_idx,
        "K": int(active_idx.size),
        "eta_mean": eta_mean,
        "eta_var": eta_sd**2,
        "eta_lower": eta_lower,
        "eta_upper": eta_upper,
        "D": D,
        "d": d,
        "log_eta_constraint_prob": float(log_constraint_prob),
        "log_eta_box_volume": float(np.sum(np.log(eta_upper - eta_lower))),
        "dynamic_active_set": False,
    }


def _eta_box_from_prior(hyperparams, eta_box_scale):
    eta_mean = hyperparams.a2_vec.astype(float)
    eta_sd = hyperparams.b2_vec.astype(float)
    eta_lower = np.maximum(0.0, eta_mean - float(eta_box_scale) * eta_sd)
    eta_upper = eta_mean + float(eta_box_scale) * eta_sd
    eta_upper = np.maximum(eta_upper, eta_lower + 1.0e-8)
    return eta_mean, eta_sd, eta_lower, eta_upper


def full_explicit_eta_parameterization(
    hyperparams,
    eta_box_scale=4.0,
    delta_bounds=(1.0, 3.0),
):
    eta_mean, eta_sd, eta_lower, eta_upper = _eta_box_from_prior(hyperparams, eta_box_scale)
    return {
        "zeta_bounds": (hyperparams.zmin, hyperparams.zmax),
        "delta_bounds": _clean_bounds(delta_bounds, (1.0, 3.0)),
        "active_idx": np.arange(1, eta_mean.size + 1, dtype=int),
        "K": int(eta_mean.size),
        "eta_mean": eta_mean,
        "eta_var": eta_sd**2,
        "eta_lower": eta_lower,
        "eta_upper": eta_upper,
        "D": None,
        "d": None,
        "log_eta_box_volume": float(np.sum(np.log(eta_upper - eta_lower))),
        "dynamic_active_set": True,
        "active_prior_cache": {},
    }


def _active_parameterization(hyperparams, parameterization, zeta, eta_full):
    if not parameterization.get("dynamic_active_set", False):
        return parameterization, np.asarray(eta_full, dtype=float)

    active_idx = _active_indices(hyperparams, zeta)
    if active_idx.size == 0:
        return None, np.array([], dtype=float)
    active_zero = active_idx - 1
    key = tuple(int(x) for x in active_idx)
    cache = parameterization["active_prior_cache"]
    if key not in cache:
        D, d = get_constraints(active_idx)
        eta_mean = parameterization["eta_mean"][active_zero]
        eta_var = parameterization["eta_var"][active_zero]
        prior_cov = np.diag(eta_var)
        log_constraint_prob = mvn_upper_orthant_logprob(
            D @ eta_mean,
            D @ prior_cov @ D.T,
            d,
            options=R_MVN_CDF_OPTIONS,
        )
        cache[key] = {
            "zeta_bounds": parameterization["zeta_bounds"],
            "delta_bounds": parameterization["delta_bounds"],
            "active_idx": active_idx,
            "K": int(active_idx.size),
            "eta_mean": eta_mean,
            "eta_var": eta_var,
            "eta_lower": parameterization["eta_lower"][active_zero],
            "eta_upper": parameterization["eta_upper"][active_zero],
            "D": D,
            "d": d,
            "log_eta_constraint_prob": float(log_constraint_prob),
            "log_eta_box_volume": float(
                np.sum(
                    np.log(
                        parameterization["eta_upper"][active_zero]
                        - parameterization["eta_lower"][active_zero]
                    )
                )
            ),
            "dynamic_active_set": False,
        }
    return cache[key], np.asarray(eta_full, dtype=float)[active_zero]


def explicit_eta_prior_transform(u, hyperparams, parameterization):
    u = np.asarray(u, dtype=float)
    if u.size != 2 + parameterization["K"]:
        raise ValueError("u dimension must be 2 + K")
    theta_zd = restricted_prior_transform(
        u[:2],
        hyperparams,
        parameterization["zeta_bounds"],
        parameterization["delta_bounds"],
    )
    eta = parameterization["eta_lower"] + u[2:] * (
        parameterization["eta_upper"] - parameterization["eta_lower"]
    )
    return np.concatenate([theta_zd, eta])


def explicit_eta_runtime_context(y, null_model, alt_context):
    chol = cho_factor(alt_context["Sigma_star_base"], lower=False, check_finite=False)
    return {
        "sigma_star_base_chol": chol,
        "logdet_sigma_star_base": float(2.0 * np.sum(np.log(np.diag(chol[0])))),
        "n": int(np.asarray(y).size),
        "ones": null_model["ones"].ravel(),
    }


def _log_background_marginal_density(y, mean, runtime_context):
    resid = np.asarray(y, dtype=float) - np.asarray(mean, dtype=float)
    solved = cho_solve(runtime_context["sigma_star_base_chol"], resid, check_finite=False)
    return float(
        -0.5 * runtime_context["n"] * np.log(2.0 * np.pi)
        - 0.5 * runtime_context["logdet_sigma_star_base"]
        - 0.5 * (resid @ solved)
    )


def explicit_eta_loglikelihood_fast(
    theta,
    y,
    hyperparams,
    sigma2,
    null_model,
    parameterization,
    alt_context=None,
    runtime_context=None,
):
    theta = np.asarray(theta, dtype=float)
    if theta.size != 2 + parameterization["K"]:
        return -np.inf
    zeta = float(theta[0])
    delta = float(theta[1])
    eta = theta[2:]
    if zeta < parameterization["zeta_bounds"][0] or zeta > parameterization["zeta_bounds"][1]:
        return -np.inf
    if delta < parameterization["delta_bounds"][0] or delta > parameterization["delta_bounds"][1]:
        return -np.inf
    if np.any(eta < parameterization["eta_lower"]) or np.any(eta > parameterization["eta_upper"]):
        return -np.inf
    active_parameterization, eta_active = _active_parameterization(
        hyperparams, parameterization, zeta, eta
    )
    if active_parameterization is None:
        return -np.inf
    if np.any(active_parameterization["D"] @ eta_active < active_parameterization["d"] - 1.0e-12):
        return -np.inf
    if (
        not parameterization.get("dynamic_active_set", False)
        and tuple(_active_indices(hyperparams, zeta)) != tuple(parameterization["active_idx"])
    ):
        return -np.inf
    if alt_context is None:
        alt_context = make_alt_context(y, hyperparams, null_model, sigma2)
    if runtime_context is None:
        runtime_context = explicit_eta_runtime_context(y, null_model, alt_context)

    W = compute_phi_matrix(zeta, delta, hyperparams)
    W_orth = alt_context["M_X_perp_times_M_ones"] @ W
    prior_cov = np.diag(active_parameterization["eta_var"])
    mu_eta = hyperparams.a0 * runtime_context["ones"] + W_orth @ eta_active
    log_prior_gaussian = log_mvn_density(
        eta_active, active_parameterization["eta_mean"], prior_cov
    )
    log_y_given_eta = _log_background_marginal_density(y, mu_eta, runtime_context)
    log_eta_prior = log_prior_gaussian - active_parameterization["log_eta_constraint_prob"]
    return float(
        log_y_given_eta + log_eta_prior + active_parameterization["log_eta_box_volume"]
    )


def explicit_eta_box_grid_reference(
    spec_dir,
    parameterization,
    eta_grid_size=121,
):
    y, hyperparams, sigma2, null_model, alt_context = _load_fixture_model(spec_dir)
    grid_ref = continuous_grid_reference(
        spec_dir,
        zeta_bounds=parameterization["zeta_bounds"],
        delta_bounds=parameterization["delta_bounds"],
        conditional=True,
    )
    param_grid = pd.read_csv(spec_dir / "param_grid.csv")
    zeta_mask = (
        (param_grid["zeta"] >= parameterization["zeta_bounds"][0])
        & (param_grid["zeta"] <= parameterization["zeta_bounds"][1])
    )
    delta_mask = (
        (param_grid["delta"] >= parameterization["delta_bounds"][0])
        & (param_grid["delta"] <= parameterization["delta_bounds"][1])
    )
    zeta_values = np.sort(param_grid.loc[zeta_mask, "zeta"].unique())
    delta_values = np.sort(param_grid.loc[delta_mask, "delta"].unique())
    if parameterization["K"] != 1:
        return {
            "explicit_box_grid_logz": np.nan,
            "explicit_box_grid_eta_size": int(eta_grid_size),
            "explicit_box_grid_note": "skipped unless K=1",
            **grid_ref,
        }
    eta_values = np.linspace(
        parameterization["eta_lower"][0],
        parameterization["eta_upper"][0],
        int(eta_grid_size),
    )
    eta_step = float(np.median(np.diff(eta_values))) if eta_values.size > 1 else 1.0
    terms = []
    for zeta in zeta_values:
        for delta in delta_values:
            log_prior_zeta = scaled_beta_logpdf(
                zeta,
                hyperparams.a4,
                hyperparams.b4,
                hyperparams.zmin,
                hyperparams.zmax,
            )
            log_prior_delta = -np.log(3.0 - 1.0)
            for eta in eta_values:
                ll = explicit_eta_loglikelihood_fast(
                    np.array([zeta, delta, eta]),
                    y,
                    hyperparams,
                    sigma2,
                    null_model,
                    parameterization,
                    alt_context=alt_context,
                )
                terms.append(ll + log_prior_zeta + log_prior_delta)
    log_prior_mass = grid_ref["restricted_prior_mass"]
    logz = (
        logsumexp(np.asarray(terms, dtype=float))
        + np.log(grid_ref["zeta_step"])
        + np.log(grid_ref["delta_step"])
        + np.log(eta_step)
        - np.log(log_prior_mass)
        - parameterization["log_eta_box_volume"]
    )
    return {
        "explicit_box_grid_logz": float(logz),
        "explicit_box_grid_eta_size": int(eta_grid_size),
        "explicit_box_grid_note": "",
        **grid_ref,
    }


def run_dynesty_explicit_eta_smoke(
    spec_dir,
    nlive=200,
    dlogz=1.0,
    maxiter=None,
    seed=123,
    sample="unif",
    bound="multi",
    zeta_bounds=None,
    delta_bounds=(1.0, 3.0),
    eta_box_scale=4.0,
    full_redshift=False,
):
    try:
        from dynesty import NestedSampler
    except ImportError as exc:
        raise RuntimeError("dynesty is required for this smoke run") from exc

    y, hyperparams, sigma2, null_model, alt_context = _load_fixture_model(spec_dir)
    if full_redshift:
        parameterization = full_explicit_eta_parameterization(
            hyperparams,
            eta_box_scale=eta_box_scale,
            delta_bounds=delta_bounds,
        )
    else:
        if zeta_bounds is None or zeta_bounds[0] is None or zeta_bounds[1] is None:
            raise ValueError("zeta bounds are required unless --full-redshift is used")
        parameterization = explicit_eta_parameterization(
            hyperparams,
            zeta_bounds=zeta_bounds,
            delta_bounds=delta_bounds,
            eta_box_scale=eta_box_scale,
        )
    runtime_context = explicit_eta_runtime_context(y, null_model, alt_context)

    def prior_transform(u):
        return explicit_eta_prior_transform(u, hyperparams, parameterization)

    def loglikelihood(theta):
        return explicit_eta_loglikelihood_fast(
            theta,
            y,
            hyperparams,
            sigma2=sigma2,
            null_model=null_model,
            parameterization=parameterization,
            alt_context=alt_context,
            runtime_context=runtime_context,
        )

    rng = np.random.default_rng(seed)
    started = time.perf_counter()
    sampler = NestedSampler(
        loglikelihood,
        prior_transform,
        ndim=2 + parameterization["K"],
        nlive=nlive,
        bound=bound,
        sample=sample,
        rstate=rng,
    )
    sampler.run_nested(dlogz=dlogz, maxiter=maxiter, print_progress=False)
    runtime = time.perf_counter() - started
    results = sampler.results
    samples = np.asarray(results.samples)
    return {
        "spectrum": spec_dir.name,
        "model": "explicit_eta_box",
        "nlive": nlive,
        "dlogz": dlogz,
        "maxiter": maxiter if maxiter is not None else np.nan,
        "seed": seed,
        "sample": sample,
        "bound": bound,
        "sigma2": sigma2,
        "K": parameterization["K"],
        "active_idx": " ".join(str(x) for x in parameterization["active_idx"]),
        "dynamic_active_set": bool(parameterization.get("dynamic_active_set", False)),
        "eta_box_scale": eta_box_scale,
        "eta_box_volume": float(np.exp(parameterization["log_eta_box_volume"])),
        "dynesty_logz": float(results.logz[-1]),
        "dynesty_logzerr": float(results.logzerr[-1]),
        "runtime_seconds": runtime,
        "niter": int(results.niter),
        "ncall": int(np.sum(results.ncall)),
        "sample_zeta_mean": float(np.mean(samples[:, 0])),
        "sample_delta_mean": float(np.mean(samples[:, 1])),
        "sample_eta_mean": " ".join(f"{x:.8g}" for x in np.mean(samples[:, 2:], axis=0)),
        "zeta_lower": parameterization["zeta_bounds"][0],
        "zeta_upper": parameterization["zeta_bounds"][1],
        "delta_lower": parameterization["delta_bounds"][0],
        "delta_upper": parameterization["delta_bounds"][1],
        "parameterization": parameterization,
    }


def main():
    args = parse_args()
    spec_dir = args.fixture_root / args.spectrum
    row = run_dynesty_explicit_eta_smoke(
        spec_dir,
        nlive=args.nlive,
        dlogz=args.dlogz,
        maxiter=args.maxiter,
        seed=args.seed,
        sample=args.sample,
        bound=args.bound,
        zeta_bounds=(args.zeta_lower, args.zeta_upper),
        delta_bounds=(args.delta_lower, args.delta_upper),
        eta_box_scale=args.eta_box_scale,
        full_redshift=args.full_redshift,
    )
    parameterization = row.pop("parameterization")
    row.update(explicit_eta_box_grid_reference(spec_dir, parameterization))
    row["logz_minus_marginalized_grid"] = row["dynesty_logz"] - row["logz_continuous_grid"]
    if np.isfinite(row["explicit_box_grid_logz"]):
        row["logz_minus_explicit_box_grid"] = row["dynesty_logz"] - row["explicit_box_grid_logz"]
    else:
        row["logz_minus_explicit_box_grid"] = np.nan
    out = pd.DataFrame([row])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(out.to_string(index=False))
    print(f"Wrote explicit-eta dynesty smoke summary to {args.output}")


if __name__ == "__main__":
    main()
