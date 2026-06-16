"""Exploratory model extensions beyond the R-parity implementation."""

from __future__ import annotations

import warnings

import numpy as np
from scipy.integrate import quad
from scipy.stats import beta

from meldz.model import (
    R_MVN_CDF_OPTIONS,
    compute_alt_loge_point,
    compute_null_model,
    get_active,
    get_constraints,
    log_mvn_density,
    make_alt_context,
    mvn_upper_orthant_logprob,
    scaled_beta_logpdf,
)


def _active_eta_prior(hyperparams, zeta):
    active_obj = get_active(hyperparams.lambdas, np.array([zeta]), hyperparams)
    active = active_obj["active"].ravel()
    active_idx = np.where(active == 1)[0] + 1
    if active_idx.size == 0:
        return {
            "active_idx": active_idx,
            "mean": np.array([], dtype=float),
            "var": np.array([], dtype=float),
            "D": np.zeros((0, 0)),
            "d": np.array([], dtype=float),
        }

    D, d = get_constraints(active_idx)
    return {
        "active_idx": active_idx,
        "mean": hyperparams.a2_vec[active == 1],
        "var": hyperparams.b2_vec[active == 1] ** 2,
        "D": D,
        "d": d,
    }


def explicit_eta_log_likelihood(
    y,
    hyperparams,
    zeta,
    delta,
    eta,
    null_model,
    sigma2,
    alt_context=None,
):
    """Log p(y | zeta, delta, eta), with background terms marginalized."""

    y = np.asarray(y, dtype=float)
    eta = np.asarray(eta, dtype=float)
    alt = compute_alt_loge_point(
        y,
        hyperparams,
        zeta,
        delta,
        null_model,
        sigma2,
        alt_context=alt_context,
        mvn_cdf_options=R_MVN_CDF_OPTIONS,
    )
    if eta.size != alt["K"]:
        raise ValueError(f"eta has length {eta.size}, but this point has {alt['K']} active eta values")
    if eta.size == 0:
        return alt["loge"]

    prior = _active_eta_prior(hyperparams, zeta)
    prior_cov = np.diag(prior["var"])
    return float(
        alt["logp_star"]
        + log_mvn_density(eta, alt["mean_post"], alt["Sigma_post"])
        - log_mvn_density(eta, prior["mean"], prior_cov)
    )


def explicit_eta_log_prior(hyperparams, zeta, eta, mvn_cdf_options=None):
    """Log truncated Gaussian prior density for active eta at fixed redshift."""

    eta = np.asarray(eta, dtype=float)
    if mvn_cdf_options is None:
        mvn_cdf_options = R_MVN_CDF_OPTIONS
    prior = _active_eta_prior(hyperparams, zeta)
    if eta.size != prior["mean"].size:
        raise ValueError(
            f"eta has length {eta.size}, but redshift {zeta} has {prior['mean'].size} active eta values"
        )
    if eta.size == 0:
        return 0.0

    if np.any(prior["D"] @ eta < prior["d"] - 1.0e-12):
        return -np.inf

    cov = np.diag(prior["var"])
    log_normal = log_mvn_density(eta, prior["mean"], cov)
    mean_constraint = prior["D"] @ prior["mean"]
    cov_constraint = prior["D"] @ cov @ prior["D"].T
    log_constraint_prob = mvn_upper_orthant_logprob(
        mean_constraint,
        cov_constraint,
        prior["d"],
        options=mvn_cdf_options,
    )
    return float(log_normal - log_constraint_prob)


def explicit_eta_log_posterior_kernel(
    y,
    hyperparams,
    zeta,
    delta,
    eta,
    null_model,
    sigma2,
    alt_context=None,
    mvn_cdf_options=None,
):
    """Log p(y | zeta, delta, eta) + log p(eta | zeta)."""

    log_prior = explicit_eta_log_prior(
        hyperparams,
        zeta,
        eta,
        mvn_cdf_options=mvn_cdf_options,
    )
    if not np.isfinite(log_prior):
        return -np.inf
    return float(
        explicit_eta_log_likelihood(
            y,
            hyperparams,
            zeta,
            delta,
            eta,
            null_model,
            sigma2,
            alt_context=alt_context,
        )
        + log_prior
    )


def log_sigma2_prior(sigma2, lower=0.2, upper=30.0):
    """Log-uniform prior density for sigma2 on [lower, upper]."""

    sigma2 = float(sigma2)
    lower = float(lower)
    upper = float(upper)
    if lower <= 0.0 or upper <= lower:
        raise ValueError("sigma2 prior bounds must satisfy 0 < lower < upper")
    if sigma2 < lower or sigma2 > upper:
        return -np.inf
    return float(-np.log(sigma2) - np.log(np.log(upper) - np.log(lower)))


def log_sigma2_quadrature_rule(n, lower=0.2, upper=30.0, method="legendre"):
    """Quadrature nodes and weights for integration over log(sigma2)."""

    n = int(n)
    lower = float(lower)
    upper = float(upper)
    if n < 1:
        raise ValueError("n must be positive")
    if lower <= 0.0 or upper <= lower:
        raise ValueError("sigma2 bounds must satisfy 0 < lower < upper")

    log_lower = np.log(lower)
    log_upper = np.log(upper)
    if method == "midpoint":
        width = (log_upper - log_lower) / n
        nodes = log_lower + (np.arange(n) + 0.5) * width
        weights = np.full(n, width)
        return nodes, weights
    if method == "legendre":
        raw_nodes, raw_weights = np.polynomial.legendre.leggauss(n)
        center = 0.5 * (log_upper + log_lower)
        half_width = 0.5 * (log_upper - log_lower)
        return center + half_width * raw_nodes, half_width * raw_weights
    raise ValueError("method must be 'midpoint' or 'legendre'")


def null_log_evidence_given_sigma2(y, hyperparams, sigma2, cov_case=1):
    """Null-model log evidence at fixed sigma2."""

    null_model = compute_null_model(y, hyperparams, sigma2=sigma2, cov_case=cov_case)
    return float(null_model["log_evidence_null"])


def marginalized_alt_loge_given_sigma2(
    y,
    hyperparams,
    zeta,
    delta,
    sigma2,
    cov_case=1,
    mvn_cdf_options=None,
):
    """Eta-marginalized alternative log evidence at fixed sigma2, zeta, and delta."""

    if mvn_cdf_options is None:
        mvn_cdf_options = R_MVN_CDF_OPTIONS
    null_model = compute_null_model(y, hyperparams, sigma2=sigma2, cov_case=cov_case)
    alt_context = make_alt_context(y, hyperparams, null_model, sigma2)
    return float(
        compute_alt_loge_point(
            y,
            hyperparams,
            zeta,
            delta,
            null_model,
            sigma2,
            alt_context=alt_context,
            mvn_cdf_options=mvn_cdf_options,
        )["loge"]
    )


def marginalized_eta_loglikelihood(
    theta,
    y,
    hyperparams,
    sigma2,
    null_model=None,
    alt_context=None,
    cov_case=1,
    mvn_cdf_options=None,
):
    """Log likelihood for theta=(zeta, delta), with eta marginalized."""

    theta = np.asarray(theta, dtype=float)
    if theta.size != 2:
        raise ValueError("theta must contain exactly zeta and delta")
    zeta = float(theta[0])
    delta = float(theta[1])
    if zeta <= hyperparams.zmin or zeta >= hyperparams.zmax:
        return -np.inf
    if delta < 1.0 or delta > 3.0:
        return -np.inf
    if mvn_cdf_options is None:
        mvn_cdf_options = R_MVN_CDF_OPTIONS
    if null_model is None:
        null_model = compute_null_model(y, hyperparams, sigma2=sigma2, cov_case=cov_case)
    if alt_context is None:
        alt_context = make_alt_context(y, hyperparams, null_model, sigma2)

    alt = compute_alt_loge_point(
        y,
        hyperparams,
        zeta,
        delta,
        null_model,
        sigma2,
        alt_context=alt_context,
        mvn_cdf_options=mvn_cdf_options,
    )
    loge = float(alt["loge"])
    if not np.isfinite(loge):
        return -np.inf
    return loge


def marginalized_eta_sampler_kernel(
    theta,
    y,
    hyperparams,
    sigma2,
    null_model=None,
    alt_context=None,
    cov_case=1,
    mvn_cdf_options=None,
):
    """Continuous log posterior kernel for theta=(zeta, delta), with eta marginalized."""

    theta = np.asarray(theta, dtype=float)
    if theta.size != 2:
        raise ValueError("theta must contain exactly zeta and delta")
    zeta = float(theta[0])
    delta = float(theta[1])
    loge = marginalized_eta_loglikelihood(
        theta,
        y,
        hyperparams,
        sigma2,
        null_model=null_model,
        alt_context=alt_context,
        cov_case=cov_case,
        mvn_cdf_options=mvn_cdf_options,
    )
    if not np.isfinite(loge):
        return -np.inf
    log_prior_zeta = float(
        scaled_beta_logpdf(
            zeta,
            hyperparams.a4,
            hyperparams.b4,
            hyperparams.zmin,
            hyperparams.zmax,
        )
    )
    log_prior_delta = -np.log(3.0 - 1.0)
    return float(loge + log_prior_zeta + log_prior_delta)


def marginalized_eta_prior_transform(u, hyperparams):
    """Prior transform for theta=(zeta, delta) with eta marginalized."""

    u = np.asarray(u, dtype=float)
    if u.size != 2:
        raise ValueError("u must contain exactly two unit-cube coordinates")
    if np.any((u < 0.0) | (u > 1.0)):
        raise ValueError("u values must lie in [0, 1]")
    if u[0] <= 0.0:
        zeta_unit = 0.0
    elif u[0] >= 1.0:
        zeta_unit = 1.0
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            zeta_unit = beta.ppf(u[0], hyperparams.a4, hyperparams.b4)
    zeta = hyperparams.zmin + (hyperparams.zmax - hyperparams.zmin) * zeta_unit
    delta = 1.0 + (3.0 - 1.0) * u[1]
    return np.array([zeta, delta], dtype=float)


def integrated_null_log_evidence(
    y,
    hyperparams,
    sigma2_lower=0.2,
    sigma2_upper=30.0,
    cov_case=1,
    epsabs=1.0e-8,
    epsrel=1.0e-8,
):
    """Null-model log evidence with sigma2 integrated under a log-uniform prior."""

    sigma2_lower = float(sigma2_lower)
    sigma2_upper = float(sigma2_upper)
    if sigma2_lower <= 0.0 or sigma2_upper <= sigma2_lower:
        raise ValueError("sigma2 bounds must satisfy 0 < lower < upper")

    log_lower = np.log(sigma2_lower)
    log_upper = np.log(sigma2_upper)
    probe = np.linspace(log_lower, log_upper, 33)
    shift = max(
        null_log_evidence_given_sigma2(
            y,
            hyperparams,
            sigma2=np.exp(log_sigma2),
            cov_case=cov_case,
        )
        for log_sigma2 in probe
    )

    def shifted_integrand(log_sigma2):
        log_evidence = null_log_evidence_given_sigma2(
            y,
            hyperparams,
            sigma2=np.exp(log_sigma2),
            cov_case=cov_case,
        )
        return float(np.exp(log_evidence - shift))

    integral, _error = quad(
        shifted_integrand,
        log_lower,
        log_upper,
        epsabs=epsabs,
        epsrel=epsrel,
        limit=100,
    )
    return float(shift + np.log(integral) - np.log(log_upper - log_lower))


def integrated_marginalized_alt_loge(
    y,
    hyperparams,
    zeta,
    delta,
    sigma2_lower=0.2,
    sigma2_upper=30.0,
    cov_case=1,
    mvn_cdf_options=None,
    epsabs=1.0e-6,
    epsrel=1.0e-6,
):
    """Eta-marginalized alternative log evidence with sigma2 integrated out."""

    sigma2_lower = float(sigma2_lower)
    sigma2_upper = float(sigma2_upper)
    if sigma2_lower <= 0.0 or sigma2_upper <= sigma2_lower:
        raise ValueError("sigma2 bounds must satisfy 0 < lower < upper")
    if mvn_cdf_options is None:
        mvn_cdf_options = R_MVN_CDF_OPTIONS

    log_lower = np.log(sigma2_lower)
    log_upper = np.log(sigma2_upper)
    probe = np.linspace(log_lower, log_upper, 17)
    shift = max(
        marginalized_alt_loge_given_sigma2(
            y,
            hyperparams,
            zeta,
            delta,
            sigma2=np.exp(log_sigma2),
            cov_case=cov_case,
            mvn_cdf_options=mvn_cdf_options,
        )
        for log_sigma2 in probe
    )

    def shifted_integrand(log_sigma2):
        log_evidence = marginalized_alt_loge_given_sigma2(
            y,
            hyperparams,
            zeta,
            delta,
            sigma2=np.exp(log_sigma2),
            cov_case=cov_case,
            mvn_cdf_options=mvn_cdf_options,
        )
        return float(np.exp(log_evidence - shift))

    integral, _error = quad(
        shifted_integrand,
        log_lower,
        log_upper,
        epsabs=epsabs,
        epsrel=epsrel,
        limit=100,
    )
    return float(shift + np.log(integral) - np.log(log_upper - log_lower))
