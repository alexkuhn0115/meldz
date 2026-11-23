"""Composite smooth-or-one-feature null model comparison."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import math
from types import MappingProxyType
import time

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from meldz.model import fit_linedet_grid
from meldz.quadrature import validated_quadrature_weights


DEFAULT_NUISANCE_LOCATION_STEP_UM = 0.000375
DEFAULT_COMPONENT_PRIORS = MappingProxyType(
    {"M00": 0.80, "M01": 0.10, "M1": 0.10}
)


def _finite_positive(value, name):
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def observed_support_intervals(wavelength):
    """Return disjoint observed-support intervals inferred from cell centers."""
    values = np.asarray(wavelength, dtype=float).reshape(-1)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("wavelength must contain finite values")
    values = np.unique(values)
    if values.size < 2:
        raise ValueError("at least two distinct wavelengths are required")

    differences = np.diff(values)
    median_spacing = float(np.median(differences[differences > 0.0]))
    if not math.isfinite(median_spacing) or median_spacing <= 0.0:
        raise ValueError("wavelength spacing must be finite and positive")
    boundaries = np.flatnonzero(differences > 1.5 * median_spacing) + 1
    segments = np.split(values, boundaries)

    rows = []
    for index, segment in enumerate(segments):
        if segment.size == 1:
            lower = float(segment[0] - 0.5 * median_spacing)
            upper = float(segment[0] + 0.5 * median_spacing)
            singleton_mu = float(segment[0])
        else:
            lower = float(segment[0])
            upper = float(segment[-1])
            singleton_mu = math.nan
        support_length = upper - lower
        if not math.isfinite(support_length) or support_length <= 0.0:
            raise ValueError("each observed support segment must have positive length")
        rows.append(
            {
                "segment": index,
                "lower": lower,
                "upper": upper,
                "support_length": support_length,
                "n_observed": int(segment.size),
                "singleton_mu": singleton_mu,
                "median_spacing": median_spacing,
            }
        )
    return pd.DataFrame(rows)


def build_observed_location_grid(
    wavelength,
    step_um=DEFAULT_NUISANCE_LOCATION_STEP_UM,
):
    """Build normalized midpoint quadrature over actual observed support."""
    step_um = _finite_positive(step_um, "step_um")
    intervals = observed_support_intervals(wavelength)
    rows = []
    for interval in intervals.itertuples(index=False):
        if interval.n_observed == 1:
            nodes = np.array([interval.singleton_mu], dtype=float)
            cell_width = float(interval.support_length)
        else:
            count = max(1, int(math.ceil(interval.support_length / step_um)))
            cell_width = float(interval.support_length / count)
            nodes = interval.lower + cell_width * (np.arange(count) + 0.5)
        rows.extend(
            {
                "segment": int(interval.segment),
                "mu": float(node),
                "cell_width": cell_width,
            }
            for node in nodes
        )

    grid = pd.DataFrame(rows, columns=["segment", "mu", "cell_width"])
    if grid.empty or not np.all(np.diff(grid["mu"].to_numpy()) > 0.0):
        raise ValueError("location-grid nodes must be strictly increasing")
    if not np.all(np.isfinite(grid["cell_width"])) or not np.all(
        grid["cell_width"] > 0.0
    ):
        raise ValueError("location-grid cell widths must be finite and positive")

    total_support = float(grid["cell_width"].sum())
    grid["prior_weight"] = grid["cell_width"] / total_support
    if not np.all(np.isfinite(grid["prior_weight"])) or not np.all(
        grid["prior_weight"] > 0.0
    ):
        raise ValueError("location-grid prior weights must be finite and positive")
    if not math.isclose(
        float(grid["prior_weight"].sum()), 1.0, rel_tol=0.0, abs_tol=1e-12
    ):
        raise ValueError("location-grid prior weights must sum to one")
    return grid


def make_nuisance_hyperparams(
    hyperparams,
    *,
    location,
    amplitude_location=0.10,
    amplitude_scale=0.05,
):
    """Replace the physical line inventory by one positive free feature."""
    location = float(location)
    amplitude_location = float(amplitude_location)
    amplitude_scale = float(amplitude_scale)
    if not math.isfinite(location):
        raise ValueError("nuisance-feature location must be finite")
    if not math.isfinite(amplitude_location) or amplitude_location < 0.0:
        raise ValueError("nuisance-feature amplitude location must be nonnegative")
    if not math.isfinite(amplitude_scale) or amplitude_scale <= 0.0:
        raise ValueError("nuisance-feature amplitude scale must be positive")

    missing_intervals = np.asarray(hyperparams.missing_intervals, dtype=float).copy()
    if missing_intervals.size:
        missing_intervals[:, 1] = np.nextafter(
            missing_intervals[:, 1], missing_intervals[:, 0]
        )
    return replace(
        hyperparams,
        lab=np.array([location]),
        lines=["unstructured_feature"],
        eta_fac=np.array([0.0]),
        eta_parent_ind=np.array([0]),
        lab_free_ind=np.array([1]),
        lab_fix_ind=np.array([], dtype=int),
        a2_vec=np.array([amplitude_location]),
        b2_vec=np.array([amplitude_scale]),
        missing_intervals=missing_intervals,
        minimum_ratio_constraints=(),
        ratio_constraints=(),
        a4=1.0,
        b4=1.0,
    )


def component_posterior(log_evidences, prior_probabilities):
    """Return normalized component probabilities on a stable log scale."""
    evidences = {str(name): float(value) for name, value in log_evidences.items()}
    priors = {
        str(name): float(value) for name, value in prior_probabilities.items()
    }
    if set(evidences) != set(priors):
        raise ValueError("log evidences and priors must have identical component keys")
    if not evidences or not all(math.isfinite(value) for value in evidences.values()):
        raise ValueError("log evidences must be finite")
    if not all(math.isfinite(value) and value > 0.0 for value in priors.values()):
        raise ValueError("prior probabilities must be finite and strictly positive")
    if not math.isclose(sum(priors.values()), 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("prior probabilities must sum to one")

    names = tuple(sorted(evidences))
    log_terms = np.array(
        [evidences[name] + math.log(priors[name]) for name in names], dtype=float
    )
    denominator = float(logsumexp(log_terms))
    probabilities = np.exp(log_terms - denominator)
    return {
        name: float(probability)
        for name, probability in zip(names, probabilities)
    }


def _initialize_worker_thread_limits(blas_threads):
    global _WORKER_THREADPOOL_LIMIT
    if blas_threads is None:
        return
    from threadpoolctl import threadpool_limits

    _WORKER_THREADPOOL_LIMIT = threadpool_limits(limits=blas_threads)


def _evaluate_nuisance_chunk(arguments):
    (
        y,
        hyperparams,
        rows,
        null_model,
        alt_context,
        sigma2,
        amplitude_location,
        amplitude_scale,
        mvn_cdf_options,
    ) = arguments
    from meldz import model

    output = []
    for row in rows:
        hp = make_nuisance_hyperparams(
            hyperparams,
            location=float(row["mu"]),
            amplitude_location=amplitude_location,
            amplitude_scale=amplitude_scale,
        )
        fitted = model.compute_alt_loge_point(
            y,
            hp,
            zeta=0.0,
            delta=float(row["delta"]),
            null_model=null_model,
            sigma2=sigma2,
            alt_context=alt_context,
            mvn_cdf_options=mvn_cdf_options,
        )
        output.append(
            {
                **row,
                "loge": float(fitted["loge"]),
                "K": int(fitted["K"]),
            }
        )
    return pd.DataFrame(output)


def fit_one_nuisance_feature(
    y,
    hyperparams,
    *,
    delta_grid,
    delta_prior_weights=None,
    sigma2,
    location_step_um=DEFAULT_NUISANCE_LOCATION_STEP_UM,
    amplitude_location=0.10,
    amplitude_scale=0.05,
    cov_case=1,
    expected_log_m00=None,
    n_jobs=1,
    chunk_size=None,
    mvn_cdf_options=None,
    blas_threads=None,
):
    """Integrate one positive nuisance feature over location and width."""
    from meldz import model

    started = time.perf_counter()
    y = np.asarray(y, dtype=float).reshape(-1)
    wavelength = np.asarray(hyperparams.lambdas, dtype=float).reshape(-1)
    delta_grid = np.asarray(delta_grid, dtype=float).reshape(-1)
    delta_prior_weights = validated_quadrature_weights(
        delta_grid, delta_prior_weights
    )
    sigma2 = float(sigma2)
    n_jobs = int(n_jobs)
    cov_case = int(cov_case)
    if y.size == 0 or y.size != wavelength.size or not np.all(np.isfinite(y)):
        raise ValueError("y and wavelength must be equally sized finite vectors")
    if not math.isfinite(sigma2) or sigma2 < 0.0:
        raise ValueError("sigma2 must be finite and nonnegative")
    if (
        delta_grid.size == 0
        or not np.all(np.isfinite(delta_grid))
        or np.any(delta_grid <= 0.0)
        or np.unique(delta_grid).size != delta_grid.size
    ):
        raise ValueError("delta_grid must contain distinct finite positive values")
    if n_jobs < 1:
        raise ValueError("n_jobs must be a positive integer")
    if blas_threads is not None and int(blas_threads) < 1:
        raise ValueError("blas_threads must be positive or None")
    if chunk_size is not None and int(chunk_size) < 1:
        raise ValueError("chunk_size must be positive or None")

    location_grid = build_observed_location_grid(
        wavelength, step_um=location_step_um
    )
    null_model = model.compute_null_model(
        y,
        hyperparams,
        sigma2=sigma2,
        cov_case=cov_case,
    )
    log_m00 = float(null_model["log_evidence_null"])
    if not math.isfinite(log_m00):
        raise RuntimeError("recomputed M00 evidence is nonfinite")
    if expected_log_m00 is not None and not np.isclose(
        log_m00,
        float(expected_log_m00),
        rtol=1e-9,
        atol=1e-6,
    ):
        raise ValueError("recomputed M00 evidence does not match the structured fit")
    alt_context = model.make_alt_context(y, hyperparams, null_model, sigma2)

    rows = [
        {
            "segment": int(location.segment),
            "mu": float(location.mu),
            "cell_width": float(location.cell_width),
            "prior_weight": float(location.prior_weight),
            "delta": float(delta),
            "delta_prior_weight": float(delta_prior_weight),
        }
        for location in location_grid.itertuples(index=False)
        for delta, delta_prior_weight in zip(
            delta_grid, delta_prior_weights
        )
    ]
    resolved_chunk_size = (
        max(1, int(math.ceil(len(rows) / n_jobs)))
        if chunk_size is None
        else int(chunk_size)
    )
    chunks = [
        rows[start : start + resolved_chunk_size]
        for start in range(0, len(rows), resolved_chunk_size)
    ]
    arguments = [
        (
            y,
            hyperparams,
            chunk,
            null_model,
            alt_context,
            sigma2,
            float(amplitude_location),
            float(amplitude_scale),
            mvn_cdf_options,
        )
        for chunk in chunks
    ]
    if n_jobs == 1:
        parameter_grid = pd.concat(
            [_evaluate_nuisance_chunk(argument) for argument in arguments],
            ignore_index=True,
        )
    else:
        executor_kwargs = {"max_workers": n_jobs}
        if blas_threads is not None:
            executor_kwargs["initializer"] = _initialize_worker_thread_limits
            executor_kwargs["initargs"] = (int(blas_threads),)
        with ProcessPoolExecutor(**executor_kwargs) as pool:
            parameter_grid = pd.concat(
                pool.map(_evaluate_nuisance_chunk, arguments), ignore_index=True
            )

    if len(parameter_grid) != len(rows):
        raise RuntimeError("nuisance-feature evaluation returned the wrong row count")
    if not np.all(np.isfinite(parameter_grid["loge"].to_numpy(float))):
        raise RuntimeError("nuisance-feature evaluation returned nonfinite evidence")
    if not np.all(parameter_grid["K"].to_numpy(int) == 1):
        raise RuntimeError("nuisance-feature evaluation must contain exactly one line")
    parameter_grid["log_joint"] = (
        parameter_grid["loge"].to_numpy(float)
        + np.log(parameter_grid["prior_weight"].to_numpy(float))
        + np.log(parameter_grid["delta_prior_weight"].to_numpy(float))
    )
    log_m01 = float(logsumexp(parameter_grid["log_joint"].to_numpy(float)))
    if not math.isfinite(log_m01):
        raise RuntimeError("integrated M01 evidence is nonfinite")

    mu_posterior = (
        parameter_grid.groupby(
            ["segment", "mu", "cell_width", "prior_weight"],
            sort=True,
            as_index=False,
        )["log_joint"]
        .agg(lambda values: float(logsumexp(values.to_numpy(float))))
        .rename(columns={"log_joint": "log_marginal"})
    )
    mu_posterior["post_weight"] = np.exp(
        mu_posterior["log_marginal"].to_numpy(float) - log_m01
    )
    mu_posterior["log_post_density"] = (
        mu_posterior["log_marginal"].to_numpy(float)
        - np.log(mu_posterior["cell_width"].to_numpy(float))
        - log_m01
    )
    delta_posterior = (
        parameter_grid.groupby("delta", sort=True, as_index=False)["log_joint"]
        .agg(lambda values: float(logsumexp(values.to_numpy(float))))
        .rename(columns={"log_joint": "log_marginal"})
    )
    delta_posterior["post_weight"] = np.exp(
        delta_posterior["log_marginal"].to_numpy(float) - log_m01
    )
    if not np.isclose(
        mu_posterior["post_weight"].sum(), 1.0, rtol=0.0, atol=1e-10
    ) or not np.isclose(
        delta_posterior["post_weight"].sum(), 1.0, rtol=0.0, atol=1e-10
    ):
        raise RuntimeError("nuisance posterior weights do not normalize")

    mu_hat = float(
        mu_posterior.loc[mu_posterior["log_post_density"].idxmax(), "mu"]
    )
    delta_hat = float(
        np.sum(
            delta_posterior["delta"].to_numpy(float)
            * delta_posterior["post_weight"].to_numpy(float)
        )
    )
    return {
        "sigma2": sigma2,
        "log_m00": log_m00,
        "log_m01": log_m01,
        "mu_hat": mu_hat,
        "delta_hat": delta_hat,
        "delta_grid": delta_grid.copy(),
        "delta_prior_weights": delta_prior_weights.copy(),
        "parameter_grid": parameter_grid,
        "mu_posterior": mu_posterior,
        "delta_posterior": delta_posterior,
        "n_parameter_rows": int(len(parameter_grid)),
        "n_successful_rows": int(len(parameter_grid)),
        "runtime_seconds": float(time.perf_counter() - started),
    }


def fit_composite_linedet(
    y,
    hyperparams,
    zeta_grid,
    delta_grid,
    *,
    delta_prior_weights=None,
    component_priors=None,
    nuisance_location_step_um=DEFAULT_NUISANCE_LOCATION_STEP_UM,
    nuisance_amplitude_location=0.10,
    nuisance_amplitude_scale=0.05,
    structured_threshold=0.5,
    high_confidence_threshold=0.9973,
    **structured_fit_kwargs,
):
    """Fit the structured model against a smooth-or-one-feature null."""
    requested_convention = structured_fit_kwargs.pop(
        "sigma2_convention", "shared_m1"
    )
    if requested_convention != "shared_m1":
        raise ValueError(
            "the composite comparison requires sigma2_convention='shared_m1'"
        )
    if "sigma2_null" in structured_fit_kwargs:
        raise ValueError(
            "the composite comparison requires shared_m1 variance; "
            "do not provide sigma2_null"
        )
    structured_threshold = float(structured_threshold)
    high_confidence_threshold = float(high_confidence_threshold)
    if not 0.0 < structured_threshold < high_confidence_threshold < 1.0:
        raise ValueError(
            "decision thresholds must satisfy 0 < structured_threshold < "
            "high_confidence_threshold < 1"
        )
    priors = (
        DEFAULT_COMPONENT_PRIORS
        if component_priors is None
        else component_priors
    )

    structured = fit_linedet_grid(
        y,
        hyperparams,
        zeta_grid,
        delta_grid,
        delta_prior_weights=delta_prior_weights,
        sigma2_convention="shared_m1",
        **structured_fit_kwargs,
    )
    nuisance = fit_one_nuisance_feature(
        y,
        hyperparams,
        delta_grid=delta_grid,
        delta_prior_weights=delta_prior_weights,
        sigma2=structured["sigma2_alt"],
        expected_log_m00=structured["log_evidence_null"],
        location_step_um=nuisance_location_step_um,
        amplitude_location=nuisance_amplitude_location,
        amplitude_scale=nuisance_amplitude_scale,
        cov_case=structured_fit_kwargs.get("cov_case", 1),
        n_jobs=structured_fit_kwargs.get("n_jobs", 1),
        chunk_size=structured_fit_kwargs.get("chunk_size"),
        mvn_cdf_options=structured_fit_kwargs.get("mvn_cdf_options"),
        blas_threads=structured_fit_kwargs.get("blas_threads"),
    )
    log_evidences = {
        "M00": float(nuisance["log_m00"]),
        "M01": float(nuisance["log_m01"]),
        "M1": float(structured["log_evidence_alt"]),
    }
    probabilities = component_posterior(log_evidences, priors)
    prior_m0 = float(priors["M00"]) + float(priors["M01"])
    log_evidence_m0_composite = float(
        logsumexp(
            [
                log_evidences["M00"] + math.log(float(priors["M00"]) / prior_m0),
                log_evidences["M01"] + math.log(float(priors["M01"]) / prior_m0),
            ]
        )
    )
    posterior_probability_m1 = probabilities["M1"]

    result = dict(structured)
    result.update(
        {
            "log_evidence_m00": log_evidences["M00"],
            "log_evidence_m01": log_evidences["M01"],
            "log_evidence_m1": log_evidences["M1"],
            "log_evidence_m0_composite": log_evidence_m0_composite,
            "log_BF_1_composite0": (
                log_evidences["M1"] - log_evidence_m0_composite
            ),
            "posterior_probability_m00": probabilities["M00"],
            "posterior_probability_m01": probabilities["M01"],
            "posterior_probability_m0": (
                probabilities["M00"] + probabilities["M01"]
            ),
            "posterior_probability_m1": posterior_probability_m1,
            "structured_detected": (
                posterior_probability_m1 > structured_threshold
            ),
            "high_confidence_structured": (
                posterior_probability_m1 > high_confidence_threshold
            ),
            "nuisance_mu_hat": nuisance["mu_hat"],
            "nuisance_delta_hat": nuisance["delta_hat"],
            "nuisance_parameter_grid": nuisance["parameter_grid"],
            "nuisance_mu_posterior": nuisance["mu_posterior"],
            "nuisance_delta_posterior": nuisance["delta_posterior"],
            "n_nuisance_parameter_rows": nuisance["n_parameter_rows"],
            "n_nuisance_successful_rows": nuisance["n_successful_rows"],
            "nuisance_runtime_seconds": nuisance["runtime_seconds"],
            "component_priors": dict(priors),
            "structured_threshold": structured_threshold,
            "high_confidence_threshold": high_confidence_threshold,
        }
    )
    return result


FINAL_MODEL_PRIORS = MappingProxyType({"MB": 0.7, "MF": 0.1, "MD": 0.1, "MZ": 0.1})


def fit_four_models(y, hyperparams, zeta_grid, delta_grid, *,
                    delta_prior_weights=None, model_priors=None,
                    nuisance_location_step_um=DEFAULT_NUISANCE_LOCATION_STEP_UM,
                    nuisance_amplitude_location=0.10, nuisance_amplitude_scale=0.05,
                    detection_threshold=0.9973, **fit_kwargs):
    """Fit background, positive feature, dip and linked lines with shared variance.

    Variance is estimated under MZ unless supplied explicitly. MD is evaluated
    by reflecting both observations and background-prior means, so its feature
    has a negative sign on the original flux scale. Redshift summaries remain
    conditional on MZ. All four evidences enter the posterior probabilities.
    """
    priors = dict(FINAL_MODEL_PRIORS if model_priors is None else model_priors)
    if set(priors) != set(FINAL_MODEL_PRIORS):
        raise ValueError("model_priors must contain MB, MF, MD and MZ")
    values = np.asarray(list(priors.values()), dtype=float)
    if not np.isfinite(values).all() or np.any(values < 0) or values.sum() <= 0:
        raise ValueError("model priors must be finite, nonnegative and have positive sum")
    priors = {key: float(value / values.sum()) for key, value in priors.items()}
    if not 0 < detection_threshold < 1:
        raise ValueError("detection_threshold must lie between zero and one")
    if fit_kwargs.pop("sigma2_convention", "shared_m1") != "shared_m1":
        raise ValueError("four-model comparison requires one variance shared from MZ")
    if "sigma2_null" in fit_kwargs:
        raise ValueError("sigma2_null cannot be supplied: four models share the MZ variance")
    y = np.asarray(y, dtype=float)
    fit = fit_linedet_grid(y, hyperparams, zeta_grid, delta_grid,
                          delta_prior_weights=delta_prior_weights,
                          sigma2_convention="shared_m1", **fit_kwargs)
    sigma2 = float(fit["sigma2_alt"])
    options = dict(delta_grid=delta_grid, delta_prior_weights=delta_prior_weights,
                   sigma2=sigma2, location_step_um=nuisance_location_step_um,
                   amplitude_location=nuisance_amplitude_location,
                   amplitude_scale=nuisance_amplitude_scale,
                   **{key: fit_kwargs[key] for key in
                      ("cov_case", "n_jobs", "chunk_size", "mvn_cdf_options", "blas_threads")
                      if key in fit_kwargs})
    positive = fit_one_nuisance_feature(y, hyperparams, **options)
    reflected_hp = replace(hyperparams, a0=-hyperparams.a0, a1=-hyperparams.a1)
    dip = fit_one_nuisance_feature(-y, reflected_hp, **options)
    logs = {"MB": float(fit["log_evidence_null"]), "MF": float(positive["log_m01"]),
            "MD": float(dip["log_m01"]), "MZ": float(fit["log_evidence_alt"])}
    if not np.isfinite(list(logs.values())).all():
        raise RuntimeError("four-model integration produced a nonfinite evidence")
    with np.errstate(divide="ignore"):
        joint = np.array([logs[key] + np.log(priors[key]) for key in logs])
    weights = np.exp(joint - logsumexp(joint))
    probabilities = dict(zip(logs, map(float, weights)))
    fit.update(sigma2=sigma2, cov_case=int(fit_kwargs.get("cov_case", 1)), log_evidences=logs, model_probabilities=probabilities,
               model_priors=priors, detected=probabilities["MZ"] > detection_threshold,
               detection_threshold=detection_threshold,
               selected_model=max(probabilities, key=probabilities.get),
               positive_feature=positive, dip_feature=dip,
               nuisance_amplitude_location=nuisance_amplitude_location,
               nuisance_amplitude_scale=nuisance_amplitude_scale)
    return fit
