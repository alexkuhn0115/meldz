from dataclasses import dataclass, replace
from concurrent.futures import ProcessPoolExecutor
import warnings

import numpy as np
import pandas as pd
from patsy import dmatrix
from scipy.linalg import cho_factor, cho_solve, helmert
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logsumexp, ndtr
from scipy.stats import beta, multivariate_normal, norm, truncnorm as scipy_truncnorm

from meldz.quadrature import validated_quadrature_weights


R_MVN_CDF_OPTIONS = {"maxpts": 25000, "abseps": 1.0e-3, "releps": 0.0}
STRICT_MVN_CDF_OPTIONS = {"maxpts": 1000000, "abseps": 1.0e-10, "releps": 1.0e-10}
THREE_SIGMA_CRED_MASS = 0.9973002039367398
AUTO_ETA_MOMENT_BACKENDS = ("truncnorm-package", "analytic-gradient")
_WORKER_THREADPOOL_LIMIT = None
SUBMITTED_MINIMUM_RATIO_CONSTRAINTS = (
    (("Hgamma", 0.4341684), ("Hbeta", 0.4862683), 2.173913),
    (("Hbeta", 0.4862683), ("Halpha", 0.6564610), 2.86),
)
SIGMA2_ZETA_START_SPACING = 0.25
SIGMA2_DELTA_START = 2.0
SIGMA2_PRIMARY_OPTIMIZER = "L-BFGS-B"
SIGMA2_FALLBACK_OPTIMIZER = "Powell"
TRUNCATED_MVN_REJECTION_MAX_DRAWS = 10000
TRUNCATED_MVN_GIBBS_BURNIN = 100


def _validate_prior_prob_alt(prior_prob_alt):
    prior_prob_alt = float(prior_prob_alt)
    if not 0.0 < prior_prob_alt < 1.0:
        raise ValueError("prior_prob_alt must be between 0 and 1")
    return prior_prob_alt


def posterior_odds_summary(log_BF, prior_prob_alt=0.1):
    prior_prob_alt = _validate_prior_prob_alt(prior_prob_alt)
    prior_prob_null = 1.0 - prior_prob_alt
    log_prior_odds_alt_vs_null = np.log(prior_prob_alt) - np.log(prior_prob_null)
    log_BF_detection_threshold = np.log(prior_prob_null) - np.log(prior_prob_alt)
    log_posterior_odds = float(log_BF) + log_prior_odds_alt_vs_null
    posterior_prob_alt = float(expit(log_posterior_odds))
    posterior_prob_null = 1.0 - posterior_prob_alt
    return {
        "prior_prob_alt": prior_prob_alt,
        "prior_prob_null": prior_prob_null,
        "log_prior_odds_alt_vs_null": float(log_prior_odds_alt_vs_null),
        "log_BF_detection_threshold": float(log_BF_detection_threshold),
        "log_posterior_odds": float(log_posterior_odds),
        "posterior_prob_alt": posterior_prob_alt,
        "posterior_prob_null": posterior_prob_null,
        "detected": bool(log_posterior_odds > 1.0e-12),
    }


def posterior_odds_sensitivity(log_BF, prior_prob_alt_grid=None):
    if prior_prob_alt_grid is None:
        prior_prob_alt_grid = np.linspace(0.01, 0.99, 99)
    rows = [
        {"log_BF": float(log_BF), **posterior_odds_summary(log_BF, prior)}
        for prior in prior_prob_alt_grid
    ]
    return pd.DataFrame(rows)


def _resolve_parallel_blas_threads(n_jobs, blas_threads):
    if n_jobs > 1 and blas_threads is None:
        return 1
    if n_jobs > 1 and blas_threads != 1:
        warnings.warn(
            "Running a parallel MELDz fit with BLAS/LAPACK threads set above 1 "
            "can oversubscribe CPU cores and slow the fit. Use blas_threads=1 "
            "unless you have a specific reason to override it.",
            RuntimeWarning,
            stacklevel=3,
        )
    return blas_threads


@dataclass(frozen=True)
class Hyperparams:
    lambdas: np.ndarray
    err: np.ndarray
    lab: np.ndarray
    lines: list[str]
    eta_fac: np.ndarray
    eta_parent_ind: np.ndarray
    lab_free_ind: np.ndarray
    lab_fix_ind: np.ndarray
    n_bases: int
    degree: int
    zmin: float
    zmax: float
    lower: float
    upper: float
    missing_intervals: np.ndarray
    a0: float
    b0: float
    a1: float
    b1: float
    a4: float
    b4: float
    a2_vec: np.ndarray
    b2_vec: np.ndarray
    minimum_ratio_constraints: tuple
    ratio_constraints: tuple = ()
    line_width_transition: float | None = None
    blue_to_red_width_ratio: float = 1.0
    smooth_line_width_fractional_change: float = 0.0
    background_region_labels: np.ndarray | None = None
    background_bases_by_region: tuple[int, ...] = ()
    background_knots_by_region: tuple[tuple[float, ...], ...] = ()
    profile_cell_lower: np.ndarray | None = None
    profile_cell_upper: np.ndarray | None = None

    def __post_init__(self):
        line_arrays = {
            "lab": np.asarray(self.lab),
            "lines": np.asarray(self.lines, dtype=object),
            "eta_fac": np.asarray(self.eta_fac),
            "eta_parent_ind": np.asarray(self.eta_parent_ind),
            "a2_vec": np.asarray(self.a2_vec),
            "b2_vec": np.asarray(self.b2_vec),
        }
        lengths = {name: len(values) for name, values in line_arrays.items()}
        if len(set(lengths.values())) != 1:
            raise ValueError(
                "lab, lines, eta_fac, eta_parent_ind, a2_vec, and b2_vec "
                "must have the same length"
            )

        n_lines = lengths["lab"]
        parents_raw = np.asarray(self.eta_parent_ind)
        if parents_raw.ndim != 1 or not np.all(np.isfinite(parents_raw)):
            raise ValueError("eta_parent_ind must be a finite one-dimensional array")
        if not np.all(parents_raw == np.round(parents_raw)):
            raise ValueError("eta_parent_ind must contain integer indices")
        parents = parents_raw.astype(int)
        factors = np.asarray(self.eta_fac, dtype=float)
        if factors.ndim != 1:
            raise ValueError("eta_fac must be a one-dimensional array")

        free = parents == 0
        fixed = ~free
        if np.any((parents < 0) | (parents > n_lines)):
            raise ValueError(
                "each eta_parent_ind must be zero or a valid one-based line index"
            )
        if np.any(parents == np.arange(n_lines) + 1):
            raise ValueError("a constrained child cannot be its own parent")
        if np.any(factors[free] != 0.0):
            raise ValueError("free lines must have zero eta_fac")
        if np.any(~np.isfinite(factors[fixed])) or np.any(factors[fixed] <= 0.0):
            raise ValueError(
                "constrained children must have finite positive eta_fac"
            )

        expected_free = np.where(free)[0] + 1
        expected_fixed = np.where(fixed)[0] + 1
        if not np.array_equal(
            np.asarray(self.lab_free_ind, dtype=int), expected_free
        ):
            raise ValueError("lab_free_ind is inconsistent with eta_parent_ind")
        if not np.array_equal(
            np.asarray(self.lab_fix_ind, dtype=int), expected_fixed
        ):
            raise ValueError("lab_fix_ind is inconsistent with eta_parent_ind")

        for child0 in np.where(fixed)[0]:
            parent0 = parents[child0] - 1
            if parents[parent0] != 0:
                raise ValueError(
                    "each constrained child's parent must be a free line"
                )

        for start in np.where(fixed)[0]:
            seen = set()
            current = int(start)
            while parents[current] != 0:
                if current in seen:
                    raise ValueError("eta_parent_ind contains a cycle")
                seen.add(current)
                current = int(parents[current]) - 1

        for constraint in self.minimum_ratio_constraints:
            if len(constraint) != 3:
                raise ValueError(
                    "minimum_ratio_constraints entries must contain two line "
                    "identities and a positive minimum ratio"
                )
            _, _, minimum_ratio = constraint
            if not np.isfinite(minimum_ratio) or minimum_ratio <= 0.0:
                raise ValueError("minimum line-intensity ratios must be positive")

        region_labels = self.background_region_labels
        bases_by_region = tuple(self.background_bases_by_region)
        if region_labels is None:
            if bases_by_region:
                raise ValueError(
                    "background_bases_by_region requires background_region_labels"
                )
        else:
            labels = np.asarray(region_labels)
            if labels.ndim != 1 or labels.size != len(self.lambdas):
                raise ValueError(
                    "background_region_labels must have one entry per wavelength"
                )
            if not np.issubdtype(labels.dtype, np.integer):
                raise ValueError("background_region_labels must contain integers")
            unique = np.unique(labels.astype(int))
            if not np.array_equal(unique, np.arange(unique.size)):
                raise ValueError(
                    "background_region_labels must be consecutive zero-based groups"
                )
            if len(bases_by_region) != unique.size:
                raise ValueError(
                    "background_bases_by_region must have one entry per region"
                )
            if any(int(value) <= self.degree for value in bases_by_region):
                raise ValueError(
                    "each regional basis count must be greater than degree"
                )
            if sum(int(value) for value in bases_by_region) != self.n_bases:
                raise ValueError(
                    "n_bases must equal the sum of background_bases_by_region"
                )


def lab_to_shift(lab, z):
    return (1.0 + z) * np.asarray(lab, dtype=float)


def load_hyperparams_from_fixture(spec_dir):
    spec_dir = str(spec_dir)
    data = pd.read_csv(f"{spec_dir}/data.csv")
    lab_lines = pd.read_csv(f"{spec_dir}/lab_lines.csv")
    line_priors = pd.read_csv(f"{spec_dir}/line_priors.csv")
    scalars = pd.read_csv(f"{spec_dir}/hyperparams_scalars.csv").iloc[0]
    missing = pd.read_csv(f"{spec_dir}/missing_intervals.csv")
    bg_basis = pd.read_csv(f"{spec_dir}/bg_basis.csv").to_numpy()

    return Hyperparams(
        lambdas=data["wavelength"].to_numpy(float),
        err=data["error"].to_numpy(float),
        lab=lab_lines["lab_wavelength"].to_numpy(float),
        lines=lab_lines["line_name"].astype(str).tolist(),
        eta_fac=lab_lines["eta_fac"].to_numpy(float),
        eta_parent_ind=lab_lines["eta_parent_ind"].to_numpy(int),
        lab_free_ind=np.where(lab_lines["is_free"].to_numpy(bool))[0] + 1,
        lab_fix_ind=np.where(lab_lines["is_fixed"].to_numpy(bool))[0] + 1,
        n_bases=int(scalars["n_bases"]),
        degree=int(scalars["degree"]),
        zmin=float(scalars["zmin"]),
        zmax=float(scalars["zmax"]),
        lower=float(scalars["l"]),
        upper=float(scalars["u"]),
        missing_intervals=missing[["lower", "upper"]].to_numpy(float),
        a0=float(scalars["a0"]),
        b0=float(scalars["b0"]),
        a1=float(scalars["a1"]),
        b1=float(scalars["b1"]),
        a4=float(scalars["a4"]),
        b4=float(scalars["b4"]),
        a2_vec=line_priors["a2"].to_numpy(float),
        b2_vec=line_priors["b2"].to_numpy(float),
        minimum_ratio_constraints=SUBMITTED_MINIMUM_RATIO_CONSTRAINTS,
    ), bg_basis


def get_active(lambdas, z_grid, hyperparams):
    shift = np.vstack([lab_to_shift(hyperparams.lab, z) for z in np.asarray(z_grid)])
    active_star = (
        (hyperparams.lower <= shift)
        & (shift <= hyperparams.upper)
    )
    for low, high in hyperparams.missing_intervals:
        active_star &= ~((shift > low) & (shift <= high))
    active_star = active_star.astype(int)

    fixed_child_index = np.where(hyperparams.eta_parent_ind != 0)[0]
    active_fac = np.ones_like(active_star)
    for i in range(len(z_grid)):
        for child0 in fixed_child_index:
            parent0 = int(hyperparams.eta_parent_ind[child0]) - 1
            if active_star[i, parent0] and active_star[i, child0]:
                active_fac[i, child0] = 0

    active = active_star * active_fac
    return {
        "shift": shift,
        "active_star": active_star,
        "active_fac": active_fac,
        "active": active,
    }


def active_line_intensities(hyperparams, zeta, eta_free):
    """Expand active free eta values to physical emission-line intensities.

    ``get_active`` is an internal helper that identifies the active free
    parameters at a redshift. This user-facing helper keeps that convention but
    returns a table over all physically active observed lines, including
    fixed-ratio companion lines derived from their parent free line.
    """
    eta_free = np.asarray(eta_free, dtype=float).ravel()
    active_obj = get_active(hyperparams.lambdas, np.array([float(zeta)]), hyperparams)
    active_star = active_obj["active_star"].ravel().astype(bool)
    active = active_obj["active"].ravel().astype(bool)
    shift = active_obj["shift"].ravel().astype(float)
    active_free_idx = np.where(active)[0]
    if len(eta_free) != len(active_free_idx):
        raise ValueError(
            "eta_free has length "
            f"{len(eta_free)}, but {len(active_free_idx)} active free line "
            "intensities are required at this redshift"
        )

    intensity_by_idx = {}
    parent_by_idx = {}
    eta_iter = iter(eta_free)
    for idx in active_free_idx:
        value = float(next(eta_iter))
        intensity_by_idx[idx] = value
        parent_by_idx[idx] = idx

    for idx in np.where(active_star & ~active)[0]:
        eta_fac = float(hyperparams.eta_fac[idx])
        parent = int(hyperparams.eta_parent_ind[idx]) - 1
        if eta_fac == 0.0 or parent not in intensity_by_idx:
            continue
        intensity_by_idx[idx] = eta_fac * intensity_by_idx[parent]
        parent_by_idx[idx] = parent

    rows = []
    for idx in np.where(active_star)[0]:
        if idx not in intensity_by_idx:
            continue
        parent = parent_by_idx[idx]
        is_estimated = bool(active[idx])
        rows.append(
            {
                "line": hyperparams.lines[idx],
                "lab_wavelength_um": float(hyperparams.lab[idx]),
                "observed_wavelength_um": float(shift[idx]),
                "intensity": float(intensity_by_idx[idx]),
                "intensity_source": "estimated" if is_estimated else "fixed_ratio",
                "is_estimated": is_estimated,
                "eta_fac": float(hyperparams.eta_fac[idx]),
                "parent_line": hyperparams.lines[parent],
                "parent_lab_wavelength_um": float(hyperparams.lab[parent]),
            }
        )
    return pd.DataFrame(rows)


def remove_redundant_unit_rows(matrix, tol=1.0e-12):
    keep = np.ones(matrix.shape[0], dtype=bool)
    for j in range(matrix.shape[1]):
        nonzero_counts = np.sum(np.abs(matrix) > tol, axis=1)
        unit_rows = np.where(
            (nonzero_counts == 1)
            & (np.abs(matrix[:, j] - 1.0) < tol)
        )[0]
        for unit_row in unit_rows:
            other_rows = [i for i in range(matrix.shape[0]) if i != unit_row]
            for i in other_rows:
                has_extra = (
                    abs(matrix[i, j] - 1.0) < tol
                    and np.sum(np.abs(np.delete(matrix[i], j)) > tol) > 0
                )
                if has_extra:
                    keep[unit_row] = False
    return matrix[keep]


def _line_catalog_index(hyperparams, identity):
    name, wavelength = identity
    matches = [
        index + 1
        for index, (candidate_name, candidate_wavelength) in enumerate(
            zip(hyperparams.lines, hyperparams.lab)
        )
        if candidate_name == name
        and np.isclose(candidate_wavelength, wavelength, rtol=0.0, atol=5.0e-8)
    ]
    if len(matches) > 1:
        raise ValueError(
            f"line identity {name} at {wavelength} microns is not unique"
        )
    return matches[0] if matches else None


def get_constraints(active_idx, hyperparams):
    active_idx = np.asarray(active_idx, dtype=int)
    m = active_idx.size
    D = np.eye(m)

    active_set = set(active_idx)
    for (
        weaker_identity,
        stronger_identity,
        minimum_ratio,
    ) in hyperparams.minimum_ratio_constraints:
        weaker = _line_catalog_index(hyperparams, weaker_identity)
        stronger = _line_catalog_index(hyperparams, stronger_identity)
        if weaker is None or stronger is None:
            continue
        if not {weaker, stronger}.issubset(active_set):
            continue
        row = np.zeros(m)
        row[np.where(active_idx == stronger)[0][0]] = 1.0
        row[np.where(active_idx == weaker)[0][0]] = -minimum_ratio
        D = np.vstack([D, row])

    for left_identity, right_identity, lower, upper in hyperparams.ratio_constraints:
        left = _line_catalog_index(hyperparams, left_identity)
        right = _line_catalog_index(hyperparams, right_identity)
        if left is None or right is None:
            continue
        if not {left, right}.issubset(active_set):
            continue
        lower_row = np.zeros(m)
        lower_row[np.where(active_idx == left)[0][0]] = 1.0
        lower_row[np.where(active_idx == right)[0][0]] = -lower
        upper_row = np.zeros(m)
        upper_row[np.where(active_idx == left)[0][0]] = -1.0 / upper
        upper_row[np.where(active_idx == right)[0][0]] = 1.0
        D = np.vstack([D, lower_row, upper_row])

    D = remove_redundant_unit_rows(D)
    d = np.zeros(D.shape[0])
    return D, d


def make_background_basis(
    lambdas,
    n_bases,
    degree,
    *,
    region_labels=None,
    bases_by_region=None,
    knots_by_region=None,
):
    lambdas = np.asarray(lambdas, dtype=float)
    if region_labels is not None:
        labels = np.asarray(region_labels, dtype=int)
        bases = (
            ()
            if bases_by_region is None
            else tuple(int(value) for value in bases_by_region)
        )
        if labels.shape != lambdas.shape:
            raise ValueError("region_labels must have one entry per wavelength")
        regions = np.unique(labels)
        if not np.array_equal(regions, np.arange(regions.size)):
            raise ValueError("region_labels must be consecutive zero-based groups")
        if len(bases) != regions.size or sum(bases) != int(n_bases):
            raise ValueError("bases_by_region is inconsistent with regions or n_bases")
        full_basis = np.zeros((lambdas.size, int(n_bases)))
        column_start = 0
        for region, count in enumerate(bases):
            rows = labels == region
            if int(rows.sum()) < count:
                raise ValueError("each region needs at least its requested basis count")
            formula = (
                f"bs(x, df={count}, degree={degree}, "
                "include_intercept=True) - 1"
            )
            design_data = {"x": lambdas[rows]}
            if knots_by_region:
                if len(knots_by_region) != len(bases):
                    raise ValueError("knots_by_region must have one entry per region")
                knots = np.asarray(knots_by_region[region], dtype=float)
                if (len(knots) != count - degree - 1
                        or not np.all(np.isfinite(knots))
                        or np.any(knots <= lambdas[rows].min())
                        or np.any(knots >= lambdas[rows].max())):
                    raise ValueError("regional knots must match basis count and lie inside the region")
                formula = f"bs(x, knots=knots, degree={degree}, include_intercept=True) - 1"
                design_data["knots"] = knots
            local = np.asarray(dmatrix(formula, design_data, return_type="dataframe"))
            full_basis[rows, column_start : column_start + count] = local
            column_start += count
        return full_basis @ helmert(int(n_bases), full=False).T
    if bases_by_region is not None and len(bases_by_region) > 0:
        raise ValueError("bases_by_region requires region_labels")
    n_internal_knots = n_bases - degree - 1
    probs = np.linspace(0.0, 1.0, n_internal_knots + 2)[1:-1]
    knots = np.quantile(lambdas, probs)
    knot_text = ", ".join(repr(float(k)) for k in knots)
    formula = (
        f"bs(x, knots=({knot_text}), degree={degree}, "
        "include_intercept=False) - 1"
    )
    return np.asarray(
        dmatrix(formula, {"x": lambdas}, return_type="dataframe")
    )


def _background_basis_from_hyperparams(hyperparams):
    return make_background_basis(
        hyperparams.lambdas,
        hyperparams.n_bases,
        hyperparams.degree,
        region_labels=hyperparams.background_region_labels,
        bases_by_region=hyperparams.background_bases_by_region,
        knots_by_region=hyperparams.background_knots_by_region,
    )


def normal_pdf(x, mean, sd):
    return np.exp(-0.5 * ((x - mean) / sd) ** 2) / (sd * np.sqrt(2.0 * np.pi))


def _line_width_scales(means, hyperparams):
    ratio = float(hyperparams.blue_to_red_width_ratio)
    transition = hyperparams.line_width_transition
    fractional_change = float(hyperparams.smooth_line_width_fractional_change)
    if ratio <= 0.0:
        raise ValueError("blue_to_red_width_ratio must be positive")
    if not 0.0 <= fractional_change < 2.0:
        raise ValueError(
            "smooth_line_width_fractional_change must be in [0, 2)"
        )
    if fractional_change > 0.0:
        if ratio != 1.0:
            raise ValueError(
                "smooth and piecewise line-width adjustments cannot be combined"
            )
        lower = float(np.min(hyperparams.lambdas))
        upper = float(np.max(hyperparams.lambdas))
        midpoint = 0.5 * (lower + upper)
        observed_means = np.clip(np.asarray(means, dtype=float), lower, upper)
        return 1.0 + fractional_change * (observed_means - midpoint) / (upper - lower)
    if transition is None:
        if ratio != 1.0:
            raise ValueError(
                "line_width_transition is required when "
                "blue_to_red_width_ratio is not 1"
            )
        return np.ones_like(means, dtype=float)
    transition = float(transition)
    if not np.isfinite(transition):
        raise ValueError("line_width_transition must be finite")
    return np.where(np.asarray(means) < transition, ratio, 1.0)


def compute_phi_matrix(zeta, delta, hyperparams):
    active_obj = get_active(hyperparams.lambdas, np.array([zeta]), hyperparams)
    active_star = active_obj["active_star"].ravel()
    active = active_obj["active"].ravel()
    active_free_idx = np.where(active == 1)[0]
    if active_free_idx.size == 0:
        return np.zeros((hyperparams.lambdas.size, 0))

    means = lab_to_shift(hyperparams.lab, zeta)
    base_stdev = np.median(np.diff(hyperparams.lambdas)) * delta
    stdev = base_stdev * _line_width_scales(means, hyperparams)
    phi_full = normal_pdf(
        hyperparams.lambdas[:, None],
        means[None, :],
        stdev[None, :],
    )

    if hyperparams.profile_cell_lower is not None:
        lo = (hyperparams.profile_cell_lower[:, None] - means[None, :]) / stdev[None, :]
        hi = (hyperparams.profile_cell_upper[:, None] - means[None, :]) / stdev[None, :]
        mass = np.where(lo > 0, ndtr(-lo) - ndtr(-hi), ndtr(hi) - ndtr(lo))
        phi_full = mass / (hyperparams.profile_cell_upper - hyperparams.profile_cell_lower)[:, None]
    columns = []
    for free0 in active_free_idx:
        column = phi_full[:, free0].copy()
        children = np.where(
            (np.asarray(hyperparams.eta_parent_ind, dtype=int) == free0 + 1)
            & (active_star == 1)
        )[0]
        for child0 in children:
            column += float(hyperparams.eta_fac[child0]) * phi_full[:, child0]
        columns.append(column)
    return np.column_stack(columns)


def covariance_diag(hyperparams, sigma2, cov_case):
    if cov_case == 1:
        return sigma2 + hyperparams.err**2
    if cov_case == 2:
        return sigma2 * hyperparams.err**2
    if cov_case == 3:
        return np.full(hyperparams.err.size, sigma2)
    if cov_case == 4:
        return hyperparams.err**2
    raise ValueError(f"unsupported cov_case: {cov_case}")


def compute_null_model(y, hyperparams, sigma2, cov_case):
    y = np.asarray(y, dtype=float)
    C_diag = covariance_diag(hyperparams, sigma2, cov_case)
    C_inv_diag = 1.0 / C_diag
    n = y.size
    ones = np.ones((n, 1))
    X = _background_basis_from_hyperparams(hyperparams)

    denom = float((ones.T @ (C_inv_diag[:, None] * ones)).item())
    P_ones = ones @ (ones.T * C_inv_diag) / denom
    M_ones = np.eye(n) - P_ones
    X_perp = M_ones @ X

    Xt_Cinv_X = X_perp.T @ (C_inv_diag[:, None] * X_perp)
    P_X_perp = X_perp @ np.linalg.solve(
        Xt_Cinv_X,
        X_perp.T * C_inv_diag,
    )
    M_X_perp = np.eye(n) - P_X_perp

    Sigma0 = (
        hyperparams.b0**2 * (ones @ ones.T)
        + hyperparams.b1**2 * (X_perp @ X_perp.T)
        + np.diag(C_diag)
    )
    resid = y - hyperparams.a0 * ones.ravel()
    c, lower = cho_factor(Sigma0, lower=False, check_finite=False)
    solved = cho_solve((c, lower), resid, check_finite=False)
    logdet = 2.0 * np.sum(np.log(np.diag(c)))
    log_evidence_null = (
        -0.5 * n * np.log(2.0 * np.pi)
        - 0.5 * logdet
        - 0.5 * float(resid @ solved)
    )

    alpha_ls = float(((ones.T @ (C_inv_diag * y)) / denom).item())
    beta_ls = np.linalg.solve(
        Xt_Cinv_X,
        X_perp.T @ (C_inv_diag * (y - alpha_ls)),
    )

    return {
        "n": n,
        "C_diag": C_diag,
        "C_inv_diag": C_inv_diag,
        "ones": ones,
        "M_ones": M_ones,
        "X_perp": X_perp,
        "M_X_perp": M_X_perp,
        "alpha_ls": alpha_ls,
        "beta_ls": beta_ls,
        "log_evidence_null": float(log_evidence_null),
    }


def compute_background_posterior(hyperparams, null_model):
    ones = null_model["ones"]
    C_inv_diag = null_model["C_inv_diag"]
    X_perp = null_model["X_perp"]

    ones_Cinv_ones = float((ones.T @ (C_inv_diag[:, None] * ones)).item())
    alpha_var = float(1.0 / (ones_Cinv_ones + 1.0 / hyperparams.b0**2))
    alpha_hat = float(
        alpha_var
        * (
            ones_Cinv_ones * null_model["alpha_ls"]
            + hyperparams.a0 / hyperparams.b0**2
        )
    )

    Xt_Cinv_X = X_perp.T @ (C_inv_diag[:, None] * X_perp)
    beta_var = np.linalg.inv(
        Xt_Cinv_X + np.eye(X_perp.shape[1]) / hyperparams.b1**2
    )
    beta_hat = beta_var @ (Xt_Cinv_X @ null_model["beta_ls"])

    return {
        "alpha_hat": alpha_hat,
        "alpha_var": alpha_var,
        "beta_hat": beta_hat,
        "beta_var": beta_var,
    }


def estimate_sigma2(
    y,
    hyperparams,
    cov_case=1,
    sigma2_lower_bound=0.0,
    return_diagnostics=False,
):
    """Profile the noise scale, optionally subject to a nonnegative floor."""
    sigma2_lower_bound = float(sigma2_lower_bound)
    if not np.isfinite(sigma2_lower_bound) or sigma2_lower_bound < 0.0:
        raise ValueError("sigma2_lower_bound must be finite and nonnegative")
    if cov_case == 4:
        if return_diagnostics:
            return 1.0, {"method": "fixed", "n_starts": 0}
        return 1.0

    y = np.asarray(y, dtype=float)
    n = y.size
    ones = np.ones((n, 1))
    X = _background_basis_from_hyperparams(hyperparams)

    def neg_log_lik(par):
        sigma2, zeta, delta = par
        try:
            C_diag = covariance_diag(hyperparams, sigma2, cov_case)
            C_inv_diag = 1.0 / C_diag

            denom = float((ones.T @ (C_inv_diag[:, None] * ones)).item())
            P_ones = ones @ (ones.T * C_inv_diag) / denom
            M_ones = np.eye(n) - P_ones
            X_perp = M_ones @ X

            Xt_Cinv_X = X_perp.T @ (C_inv_diag[:, None] * X_perp)
            P_X_perp = X_perp @ np.linalg.solve(
                Xt_Cinv_X,
                X_perp.T * C_inv_diag,
            )
            M_X_perp = np.eye(n) - P_X_perp

            alpha_ls = float(((ones.T @ (C_inv_diag * y)) / denom).item())
            beta_ls = np.linalg.solve(
                Xt_Cinv_X,
                X_perp.T @ (C_inv_diag * (y - alpha_ls)),
            )

            W = compute_phi_matrix(zeta, delta, hyperparams)
            W_orth = M_X_perp @ M_ones @ W
            eta_residual = y - alpha_ls - X_perp @ beta_ls
            WSigma, bSigma = _whiten_eta_system(
                W_orth,
                eta_residual,
                C_inv_diag,
            )
            A = WSigma.T @ WSigma
            b = WSigma.T @ bSigma
            eta_ls = np.linalg.solve(A, b)

            m_ls = alpha_ls + X_perp @ beta_ls + W_orth @ eta_ls
            log_det = np.sum(np.log(C_diag))
            quad_form = np.sum((y - m_ls) ** 2 / C_diag)
            return float(0.5 * (log_det + quad_form + n * np.log(2.0 * np.pi)))
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            return 1.0e12

    zeta_lower = float(hyperparams.zmin)
    zeta_upper = float(hyperparams.zmax)
    bounds = [
        (sigma2_lower_bound, None),
        (zeta_lower, zeta_upper),
        (1.0, 3.0),
    ]
    zeta_starts = np.arange(
        zeta_lower + SIGMA2_ZETA_START_SPACING,
        zeta_upper,
        SIGMA2_ZETA_START_SPACING,
    )
    if zeta_starts.size == 0:
        zeta_starts = np.array([0.5 * (zeta_lower + zeta_upper)])

    def optimize_from_starts(method):
        candidates = []
        for start_zeta in zeta_starts:
            initial = np.array(
                [
                    max(1.0, sigma2_lower_bound),
                    start_zeta,
                    SIGMA2_DELTA_START,
                ]
            )
            candidate = minimize(
                neg_log_lik,
                x0=initial,
                method=method,
                bounds=bounds,
            )
            if (
                candidate.success
                and np.isfinite(candidate.fun)
                and float(candidate.fun) < 1.0e12
                and np.isfinite(candidate.x).all()
            ):
                candidates.append((float(candidate.fun), float(start_zeta), candidate))
        return candidates

    method = SIGMA2_PRIMARY_OPTIMIZER
    candidates = optimize_from_starts(method)
    n_primary_successful = len(candidates)
    if not candidates:
        method = SIGMA2_FALLBACK_OPTIMIZER
        candidates = optimize_from_starts(method)
    if not candidates:
        raise RuntimeError("sigma2 optimization failed from all starts")

    _, selected_start, result = min(candidates, key=lambda item: item[0])
    sigma2 = float(result.x[0])
    if not np.isfinite(sigma2) or sigma2 < sigma2_lower_bound:
        raise RuntimeError("sigma2 optimization returned an invalid value")
    diagnostics = {
        "method": method,
        "n_starts": int(zeta_starts.size),
        "n_primary_successful_starts": int(n_primary_successful),
        "n_successful_starts": int(len(candidates)),
        "start_zeta": float(selected_start),
        "zeta": float(result.x[1]),
        "delta": float(result.x[2]),
        "objective": float(result.fun),
    }
    if return_diagnostics:
        return sigma2, diagnostics
    return sigma2


def estimate_null_sigma2(
    y,
    hyperparams,
    cov_case=1,
    sigma2_lower_bound=0.0,
):
    """Profile the scalar covariance parameter under the no-line model."""
    sigma2_lower_bound = float(sigma2_lower_bound)
    if not np.isfinite(sigma2_lower_bound) or sigma2_lower_bound < 0.0:
        raise ValueError("sigma2_lower_bound must be finite and nonnegative")
    if cov_case == 4:
        return 1.0

    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or y.size != len(hyperparams.lambdas):
        raise ValueError("y must have one entry per wavelength")
    X = _background_basis_from_hyperparams(hyperparams)
    design = np.column_stack((np.ones(y.size), X))

    def negative_profile_log_likelihood(value):
        sigma2 = float(value)
        try:
            variance = covariance_diag(hyperparams, sigma2, cov_case)
            inverse_variance = 1.0 / variance
            weighted_design = design * np.sqrt(inverse_variance)[:, None]
            weighted_response = y * np.sqrt(inverse_variance)
            coefficients = np.linalg.lstsq(
                weighted_design,
                weighted_response,
                rcond=None,
            )[0]
            residual = y - design @ coefficients
            return float(
                0.5
                * (
                    np.log(variance).sum()
                    + np.sum(residual**2 / variance)
                    + y.size * np.log(2.0 * np.pi)
                )
            )
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            return np.inf

    if cov_case == 2:
        scale_guess = float(
            np.var(y) / max(np.median(np.asarray(hyperparams.err) ** 2), 1.0e-12)
        )
    else:
        scale_guess = float(np.var(y))
    upper = max(
        sigma2_lower_bound + 1.0,
        100.0 * scale_guess,
        100.0 * float(np.max(np.asarray(hyperparams.err) ** 2)),
    )
    optimized = minimize_scalar(
        negative_profile_log_likelihood,
        method="bounded",
        bounds=(sigma2_lower_bound, upper),
        options={"xatol": 1.0e-10},
    )
    candidates = [
        (
            sigma2_lower_bound,
            negative_profile_log_likelihood(sigma2_lower_bound),
        )
    ]
    if optimized.success:
        candidates.append((float(optimized.x), float(optimized.fun)))
    sigma2, objective = min(candidates, key=lambda item: item[1])
    if not np.isfinite([sigma2, objective]).all():
        raise RuntimeError("null sigma2 optimization failed")
    return float(sigma2)


def mvn_upper_orthant_logprob(mean, cov, lower, options=None):
    mean = np.asarray(mean, dtype=float)
    cov = np.asarray(cov, dtype=float)
    lower = np.asarray(lower, dtype=float)
    if options is None:
        options = STRICT_MVN_CDF_OPTIONS
    upper = np.full(mean.size, np.inf)
    prob = multivariate_normal.cdf(
        upper,
        mean=mean,
        cov=cov,
        allow_singular=False,
        lower_limit=lower,
        maxpts=options["maxpts"],
        abseps=options["abseps"],
        releps=options["releps"],
    )
    return float(np.log(max(prob, np.finfo(float).tiny)))


def mvn_upper_orthant_mean(mean, cov, lower, rel_step=1.0e-4):
    mean = np.asarray(mean, dtype=float)
    cov = np.asarray(cov, dtype=float)
    lower = np.asarray(lower, dtype=float)
    grad = np.zeros(mean.size)
    for i in range(mean.size):
        step = rel_step * max(1.0, abs(mean[i]))
        shift = np.zeros(mean.size)
        shift[i] = step
        logp_plus = mvn_upper_orthant_logprob(mean + shift, cov, lower)
        logp_minus = mvn_upper_orthant_logprob(mean - shift, cov, lower)
        grad[i] = (logp_plus - logp_minus) / (2.0 * step)
    return mean + cov @ grad


def mvn_upper_orthant_mean_analytic_gradient(mean, cov, lower):
    mean = np.asarray(mean, dtype=float)
    cov = np.asarray(cov, dtype=float)
    lower = np.asarray(lower, dtype=float)
    log_prob = mvn_upper_orthant_logprob(mean, cov, lower)
    prob = max(np.exp(log_prob), np.finfo(float).tiny)

    grad = np.zeros(mean.size)
    for i in range(mean.size):
        var_i = cov[i, i]
        sd_i = np.sqrt(var_i)
        boundary_density = norm.pdf(lower[i], loc=mean[i], scale=sd_i)
        if mean.size == 1:
            cond_prob = 1.0
        else:
            keep = np.array([j for j in range(mean.size) if j != i])
            cov_keep_i = cov[keep, i]
            cond_mean = mean[keep] + cov_keep_i / var_i * (lower[i] - mean[i])
            cond_cov = cov[np.ix_(keep, keep)] - np.outer(cov_keep_i, cov_keep_i) / var_i
            cond_prob = np.exp(
                mvn_upper_orthant_logprob(cond_mean, cond_cov, lower[keep])
            )
        grad[i] = boundary_density * cond_prob / prob
    return mean + cov @ grad


def rpy2_tmvtnorm_upper_orthant_mean(mean, cov, lower):
    try:
        import rpy2.robjects as ro
        from rpy2.robjects.packages import importr
    except ImportError as exc:
        raise RuntimeError("rpy2-tmvtnorm backend requires rpy2") from exc

    try:
        tmvtnorm = importr("tmvtnorm")
    except Exception as exc:
        raise RuntimeError("rpy2-tmvtnorm backend requires the R package tmvtnorm") from exc

    mean = np.asarray(mean, dtype=float)
    cov = np.asarray(cov, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.full(mean.size, np.inf)
    sigma = ro.r.matrix(
        ro.FloatVector(cov.ravel(order="F")),
        nrow=cov.shape[0],
        ncol=cov.shape[1],
    )
    result = tmvtnorm.mtmvnorm(
        mean=ro.FloatVector(mean),
        sigma=sigma,
        lower=ro.FloatVector(lower),
        upper=ro.FloatVector(upper),
    )
    return np.asarray(result.rx2("tmean"), dtype=float)


def truncnorm_package_upper_orthant_mean(mean, cov, lower):
    try:
        import truncnorm
    except ImportError as exc:
        raise RuntimeError("truncnorm-package backend requires the Python package truncnorm") from exc

    moments = truncnorm.moments(
        np.asarray(mean, dtype=float),
        np.asarray(cov, dtype=float),
        np.asarray(lower, dtype=float),
        None,
        1,
    )
    return np.asarray(moments[1], dtype=float)


def _require_finite_truncated_mean(value, backend):
    value = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(value)):
        raise RuntimeError(f"{backend} returned nonfinite truncated-normal moments")
    return value, backend


def truncated_mvn_mean(mean, cov, lower, backend="auto"):
    if backend == "analytic-gradient":
        return _require_finite_truncated_mean(
            mvn_upper_orthant_mean_analytic_gradient(mean, cov, lower),
            "analytic-gradient",
        )
    if backend == "truncnorm-package":
        return _require_finite_truncated_mean(
            truncnorm_package_upper_orthant_mean(mean, cov, lower),
            "truncnorm-package",
        )
    if backend == "finite-difference":
        return _require_finite_truncated_mean(
            mvn_upper_orthant_mean(mean, cov, lower),
            "finite-difference",
        )
    if backend == "rpy2-tmvtnorm":
        return _require_finite_truncated_mean(
            rpy2_tmvtnorm_upper_orthant_mean(mean, cov, lower),
            "rpy2-tmvtnorm",
        )
    if backend == "auto":
        # Production fallback only. The R and finite-difference implementations
        # remain available when requested explicitly for parity and diagnostics.
        for candidate in AUTO_ETA_MOMENT_BACKENDS:
            try:
                return truncated_mvn_mean(mean, cov, lower, backend=candidate)
            except RuntimeError:
                continue
    raise ValueError(
        "eta moment backend must be 'auto', 'analytic-gradient', 'finite-difference', 'rpy2-tmvtnorm', or 'truncnorm-package'"
    )


def log_mvn_density(y, mean, cov):
    y = np.asarray(y, dtype=float)
    mean = np.asarray(mean, dtype=float)
    c, lower = cho_factor(cov, lower=False, check_finite=False)
    resid = y - mean
    solved = cho_solve((c, lower), resid, check_finite=False)
    logdet = 2.0 * np.sum(np.log(np.diag(c)))
    return float(
        -0.5 * y.size * np.log(2.0 * np.pi)
        - 0.5 * logdet
        - 0.5 * (resid @ solved)
    )


def make_alt_context(y, hyperparams, null_model, sigma2):
    y = np.asarray(y, dtype=float)
    ones = null_model["ones"]
    # The null model and alternative must use the same requested covariance
    # parameterization. Reuse its realized diagonal rather than reconstructing
    # an implicitly additive covariance here.
    C_diag = np.asarray(null_model["C_diag"], dtype=float)
    return {
        "M_X_perp_times_M_ones": null_model["M_X_perp"] @ null_model["M_ones"],
        "Sigma_star_base": (
            hyperparams.b0**2 * (ones @ ones.T)
            + hyperparams.b1**2 * (null_model["X_perp"] @ null_model["X_perp"].T)
            + np.diag(C_diag)
        ),
        "eta_residual": (
            y
            - null_model["alpha_ls"]
            - null_model["X_perp"] @ null_model["beta_ls"]
        ),
        "C_inv_diag": null_model["C_inv_diag"],
        "background_log_density": null_model.get("log_evidence_null"),
    }


def _whiten_eta_system(design, residual, inverse_variance):
    """Whiten an eta regression so its normal equations equal GLS."""
    design = np.asarray(design, dtype=float)
    residual = np.asarray(residual, dtype=float)
    inverse_variance = np.asarray(inverse_variance, dtype=float)
    sqrt_precision = np.sqrt(inverse_variance)
    return (
        design * sqrt_precision[:, None],
        residual * sqrt_precision,
    )


def _eta_posterior_system(
    weighted_design,
    weighted_response,
    prior_location,
    prior_scale,
):
    """Solve the regularized Gaussian eta update, including rank-deficient designs."""
    weighted_design = np.asarray(weighted_design, dtype=float)
    weighted_response = np.asarray(weighted_response, dtype=float)
    prior_location = np.asarray(prior_location, dtype=float)
    prior_scale = np.asarray(prior_scale, dtype=float)

    likelihood_precision = weighted_design.T @ weighted_design
    likelihood_rhs = weighted_design.T @ weighted_response
    prior_precision = 1.0 / prior_scale**2
    posterior_precision = likelihood_precision + np.diag(prior_precision)
    posterior_rhs = likelihood_rhs + prior_precision * prior_location

    eta_ls = np.linalg.lstsq(
        weighted_design,
        weighted_response,
        rcond=None,
    )[0]
    factor = cho_factor(posterior_precision, lower=False, check_finite=False)
    posterior_mean = cho_solve(factor, posterior_rhs, check_finite=False)
    posterior_cov = cho_solve(
        factor,
        np.eye(posterior_precision.shape[0]),
        check_finite=False,
    )
    return eta_ls, posterior_cov, posterior_mean, factor, posterior_rhs


def _solve_eta_posterior(
    weighted_design,
    weighted_response,
    prior_location,
    prior_scale,
):
    """Retain the three-value posterior interface used by conditional samplers."""
    return _eta_posterior_system(
        weighted_design, weighted_response, prior_location, prior_scale
    )[:3]


def _gaussian_eta_log_density(
    background_log_density,
    prior_location,
    prior_scale,
    posterior_mean,
    posterior_factor,
    posterior_rhs,
):
    """Evaluate the prior/posterior density ratio, or request dense evaluation if unsafe."""
    if background_log_density is None:
        return None
    prior_quadratic = float(np.sum((prior_location / prior_scale) ** 2))
    posterior_quadratic = float(posterior_rhs @ posterior_mean)
    logdet_precision = float(2 * np.log(np.diag(posterior_factor[0])).sum())
    correction = -0.5 * (
        np.log(prior_scale**2).sum()
        + logdet_precision
        + prior_quadratic
        - posterior_quadratic
    )
    value = float(background_log_density + correction)
    # A strongly fitted signal can cancel a very large background log density.
    # Keep the existing dense formula when that subtraction risks meaningful
    # absolute error. This guard is conservative, not a universal error bound.
    cancellation_scale = (
        abs(background_log_density) + abs(correction)
        + abs(prior_quadratic) + abs(posterior_quadratic)
    )
    if not np.isfinite(value) or 32 * np.finfo(float).eps * cancellation_scale > 1e-8:
        return None
    return value


def compute_alt_loge_point(
    y,
    hyperparams,
    zeta,
    delta,
    null_model,
    sigma2,
    alt_context=None,
    mvn_cdf_options=None,
):
    y = np.asarray(y, dtype=float)
    if alt_context is None:
        alt_context = make_alt_context(y, hyperparams, null_model, sigma2)
    if mvn_cdf_options is None:
        mvn_cdf_options = R_MVN_CDF_OPTIONS

    W = compute_phi_matrix(zeta, delta, hyperparams)
    W_orth = alt_context["M_X_perp_times_M_ones"] @ W
    K = W_orth.shape[1]
    if K == 0:
        return {"loge": np.nan, "K": 0}

    active_obj = get_active(hyperparams.lambdas, np.array([zeta]), hyperparams)
    active = active_obj["active"].ravel()
    active_idx = np.where(active == 1)[0] + 1
    a2_active = hyperparams.a2_vec[active == 1]
    b2_active = hyperparams.b2_vec[active == 1]
    b2_sq = b2_active**2

    D, d = get_constraints(active_idx, hyperparams)
    mean_prior = D @ a2_active
    Sigma_prior = (D * b2_sq) @ D.T
    log_prob_prior = mvn_upper_orthant_logprob(
        mean_prior,
        Sigma_prior,
        d,
        options=mvn_cdf_options,
    )

    WC, bC = _whiten_eta_system(
        W_orth,
        alt_context["eta_residual"],
        alt_context["C_inv_diag"],
    )
    eta_ls, Sigma_post, mean_post, posterior_factor, posterior_rhs = _eta_posterior_system(
        WC,
        bC,
        a2_active,
        b2_active,
    )

    # Orthogonality decouples the Gaussian background and intensity updates.
    # Reusing the small posterior factor avoids refactorizing the n x n
    # observation covariance at every (redshift, width) evaluation.
    logp_star = _gaussian_eta_log_density(
        alt_context.get("background_log_density"), a2_active, b2_active,
        mean_post, posterior_factor, posterior_rhs,
    )
    gaussian_backend = "intensity_space"
    if logp_star is None:
        mu_star = hyperparams.a0 * null_model["ones"].ravel() + W_orth @ a2_active
        Sigma_star = alt_context["Sigma_star_base"] + (W_orth * b2_sq) @ W_orth.T
        logp_star = log_mvn_density(y, mu_star, Sigma_star)
        gaussian_backend = "dense_fallback"

    Dmean_post = D @ mean_post
    DSigma_post = D @ Sigma_post @ D.T
    log_prob_post = mvn_upper_orthant_logprob(
        Dmean_post,
        DSigma_post,
        d,
        options=mvn_cdf_options,
    )
    loge = logp_star + log_prob_post - log_prob_prior

    return {
        "loge": float(loge),
        "logp_star": float(logp_star),
        "gaussian_backend": gaussian_backend,
        "log_prob_prior": float(log_prob_prior),
        "log_prob_post": float(log_prob_post),
        "K": K,
        "W": W_orth,
        "eta_ls": eta_ls,
        "mean_post": mean_post,
        "Sigma_post": Sigma_post,
        "Dmean_post": Dmean_post,
        "DSigma_post": DSigma_post,
        "D": D,
        "d": d,
    }


def summarize_param_grid(param_grid):
    required = {"zeta", "delta", "log_joint"}
    missing = required.difference(param_grid.columns)
    if missing:
        raise ValueError(f"param_grid is missing columns: {sorted(missing)}")

    grid = param_grid[["zeta", "delta", "log_joint"]].copy()
    grid["log_joint"] = grid["log_joint"].astype(float)
    log_evidence_alt = float(logsumexp(grid["log_joint"].to_numpy()))

    zeta_marg = (
        grid.groupby("zeta", sort=True)["log_joint"]
        .agg(lambda values: float(logsumexp(values.to_numpy(float))))
        .reset_index(name="log_marginal")
    )
    zeta_marg["post_weight"] = np.exp(
        zeta_marg["log_marginal"].to_numpy(float) - log_evidence_alt
    )

    weights = zeta_marg["post_weight"].to_numpy(float)
    zetas = zeta_marg["zeta"].to_numpy(float)
    zeta_hat = float(zetas[np.argmax(weights)])
    zeta_post_mean = float(np.sum(zetas * weights))

    return {
        "log_evidence_alt": log_evidence_alt,
        "zeta_hat": zeta_hat,
        "zeta_post_mean": zeta_post_mean,
        "zeta_posterior": zeta_marg[["zeta", "post_weight"]],
    }


def hpd_grid_multimodal(zeta, post_probs, cred_mass=0.95, cell_width=None):
    """Construct HPD components from grid cells ordered by posterior mass.

    ``grid_lower`` and ``grid_upper`` retain the first and last selected grid
    centers. ``lower`` and ``upper`` are the corresponding cell edges, defined
    by midpoints between neighboring grid values, so every selected point
    contributes its represented cell width. A one-point grid has no neighbors
    and therefore requires its known quadrature ``cell_width``.
    """
    zeta = np.asarray(zeta, dtype=float)
    post_probs = np.asarray(post_probs, dtype=float)
    post_probs = post_probs / np.sum(post_probs)

    if zeta.size == 1:
        if cell_width is None or float(cell_width) <= 0.0:
            raise ValueError("a positive cell_width is required for a one-point zeta grid")
        half_width = 0.5 * float(cell_width)
        cell_edges = np.array([zeta[0] - half_width, zeta[0] + half_width])
    else:
        cell_edges = np.empty(zeta.size + 1, dtype=float)
        cell_edges[1:-1] = 0.5 * (zeta[:-1] + zeta[1:])
        cell_edges[0] = zeta[0] - 0.5 * (zeta[1] - zeta[0])
        cell_edges[-1] = zeta[-1] + 0.5 * (zeta[-1] - zeta[-2])
    if np.any(np.diff(zeta) <= 0.0):
        raise ValueError("zeta grid points must be strictly increasing")

    order = np.argsort(-post_probs)
    cumprob = np.cumsum(post_probs[order])
    cutoff = int(np.argmax(cumprob >= cred_mass))
    include = np.zeros(zeta.size, dtype=bool)
    include[order[: cutoff + 1]] = True

    rows = []
    start = None
    for i, value in enumerate(include):
        if value and start is None:
            start = i
        at_end = i == include.size - 1
        if start is not None and ((not value) or at_end):
            end = i if value and at_end else i - 1
            lower = float(cell_edges[start])
            upper = float(cell_edges[end + 1])
            rows.append(
                {
                    "lower": lower,
                    "upper": upper,
                    "grid_lower": float(zeta[start]),
                    "grid_upper": float(zeta[end]),
                    "mass": float(np.sum(post_probs[start : end + 1])),
                    "n_grid_points": int(end - start + 1),
                    "width": upper - lower,
                }
            )
            start = None
    return pd.DataFrame(
        rows,
        columns=[
            "lower",
            "upper",
            "grid_lower",
            "grid_upper",
            "mass",
            "n_grid_points",
            "width",
        ],
    )


def scaled_beta_logpdf(x, shape1, shape2, lower, upper):
    x = np.asarray(x, dtype=float)
    scaled = (x - lower) / (upper - lower)
    return beta.logpdf(scaled, shape1, shape2) - np.log(upper - lower)


def _evaluate_param_grid_rows_serial(
    y,
    hyperparams,
    grid,
    null_model,
    sigma2,
    zeta_resolution,
    delta_prior_values,
    delta_prior_weights,
    alt_context,
    mvn_cdf_options,
):
    grid = grid[["zeta", "delta"]].copy()
    delta_prior_values = np.asarray(delta_prior_values, dtype=float)
    delta_prior_weights = validated_quadrature_weights(
        delta_prior_values, delta_prior_weights
    )
    log_delta_prior = {
        float(delta): float(np.log(weight))
        for delta, weight in zip(delta_prior_values, delta_prior_weights)
    }

    rows = []
    for row in grid.itertuples(index=False):
        log_prior_zeta = float(
            scaled_beta_logpdf(
                row.zeta,
                hyperparams.a4,
                hyperparams.b4,
                hyperparams.zmin,
                hyperparams.zmax,
            )
        )
        alt = compute_alt_loge_point(
            y,
            hyperparams,
            zeta=float(row.zeta),
            delta=float(row.delta),
            null_model=null_model,
            sigma2=sigma2,
            alt_context=alt_context,
            mvn_cdf_options=mvn_cdf_options,
        )
        loge = float(alt["loge"])
        if not np.isfinite(loge):
            log_joint = -np.inf
        else:
            log_joint = (
                loge
                + log_prior_zeta
                + log_delta_prior[float(row.delta)]
                + np.log(zeta_resolution)
            )
        rows.append(
            {
                "zeta": float(row.zeta),
                "delta": float(row.delta),
                "loge": loge,
                "log_prior_zeta": log_prior_zeta,
                "log_prior_delta": log_delta_prior[float(row.delta)],
                "log_joint": float(log_joint),
            }
        )

    return pd.DataFrame(rows)


def _evaluate_param_grid_rows_worker(args):
    return _evaluate_param_grid_rows_serial(*args)


def _init_worker_threadpool_limits(blas_threads):
    global _WORKER_THREADPOOL_LIMIT
    if blas_threads is None:
        return
    from threadpoolctl import threadpool_limits

    _WORKER_THREADPOOL_LIMIT = threadpool_limits(limits=blas_threads)


def evaluate_param_grid_rows(
    y,
    hyperparams,
    grid,
    null_model,
    sigma2,
    zeta_resolution,
    delta_prior_values,
    delta_prior_weights=None,
    n_jobs=1,
    chunk_size=None,
    mvn_cdf_options=None,
    blas_threads=None,
):
    grid = grid[["zeta", "delta"]].copy().reset_index(drop=True)
    if mvn_cdf_options is None:
        mvn_cdf_options = R_MVN_CDF_OPTIONS
    alt_context = make_alt_context(y, hyperparams, null_model, sigma2)
    if n_jobs == 1 or len(grid) == 0:
        return _evaluate_param_grid_rows_serial(
            y,
            hyperparams,
            grid,
            null_model,
            sigma2,
            zeta_resolution,
            delta_prior_values,
            delta_prior_weights,
            alt_context,
            mvn_cdf_options,
        )

    if n_jobs < 1:
        raise ValueError("n_jobs must be a positive integer")
    if chunk_size is None:
        chunk_size = max(1, int(np.ceil(len(grid) / n_jobs)))
    if chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")

    chunks = [
        grid.iloc[start : start + chunk_size].reset_index(drop=True)
        for start in range(0, len(grid), chunk_size)
    ]
    worker_args = [
        (
            y,
            hyperparams,
            chunk,
            null_model,
            sigma2,
            zeta_resolution,
            delta_prior_values,
            delta_prior_weights,
            alt_context,
            mvn_cdf_options,
        )
        for chunk in chunks
    ]
    executor_kwargs = {"max_workers": n_jobs}
    if blas_threads is not None:
        executor_kwargs["initializer"] = _init_worker_threadpool_limits
        executor_kwargs["initargs"] = (blas_threads,)
    with ProcessPoolExecutor(**executor_kwargs) as pool:
        parts = list(pool.map(_evaluate_param_grid_rows_worker, worker_args))
    return pd.concat(parts, ignore_index=True)


def estimate_delta_at_zeta(
    y,
    hyperparams,
    zeta,
    delta_grid,
    null_model,
    sigma2,
    delta_prior_weights=None,
):
    delta_grid = np.asarray(delta_grid, dtype=float)
    delta_prior_weights = validated_quadrature_weights(
        delta_grid, delta_prior_weights
    )
    loge_values = []
    results = []
    for delta in delta_grid:
        result = compute_alt_loge_point(
            y,
            hyperparams,
            zeta=float(zeta),
            delta=float(delta),
            null_model=null_model,
            sigma2=sigma2,
        )
        results.append(result)
        loge = float(result["loge"])
        loge_values.append(loge if np.isfinite(loge) else -np.inf)

    loge_values = np.asarray(loge_values, dtype=float)
    log_weights = loge_values + np.log(delta_prior_weights)
    delta_weights = np.exp(log_weights - logsumexp(log_weights))
    delta_hat = float(np.sum(delta_grid * delta_weights))

    return {
        "delta_grid": delta_grid,
        "loge": loge_values,
        "delta_weights": delta_weights,
        "delta_hat": delta_hat,
        "alt_results": results,
    }


def truncated_eta_mean_from_alt_result(alt_result, eta_moment_backend="auto"):
    Dmean_post = alt_result["Dmean_post"]
    DSigma_post = alt_result["DSigma_post"]
    d = alt_result["d"]
    Dmean_trunc, backend_used = truncated_mvn_mean(
        Dmean_post,
        DSigma_post,
        d,
        backend=eta_moment_backend,
    )
    adjustment = np.linalg.solve(
        DSigma_post,
        Dmean_trunc - Dmean_post,
    )
    eta_mean = (
        alt_result["mean_post"]
        + alt_result["Sigma_post"] @ alt_result["D"].T @ adjustment
    )
    return eta_mean, backend_used


def estimate_eta_at_zeta(
    y,
    hyperparams,
    zeta,
    delta_grid,
    null_model,
    sigma2,
    eta_moment_backend="auto",
    delta_prior_weights=None,
):
    delta_summary = estimate_delta_at_zeta(
        y,
        hyperparams,
        zeta=zeta,
        delta_grid=delta_grid,
        null_model=null_model,
        sigma2=sigma2,
        delta_prior_weights=delta_prior_weights,
    )

    eta_means = {}
    eta_matrix = []
    backend_used = None
    for delta, alt_result in zip(delta_summary["delta_grid"], delta_summary["alt_results"]):
        eta_mean, curr_backend = truncated_eta_mean_from_alt_result(
            alt_result,
            eta_moment_backend=eta_moment_backend,
        )
        if backend_used is None:
            backend_used = curr_backend
        elif backend_used != curr_backend:
            backend_used = "mixed"
        eta_means[float(delta)] = eta_mean
        eta_matrix.append(eta_mean)
    eta_matrix = np.vstack(eta_matrix)
    eta_hat = eta_matrix.T @ delta_summary["delta_weights"]

    return {
        "eta_hat": eta_hat,
        "eta_means_by_delta": eta_means,
        "delta_weights": delta_summary["delta_weights"],
        "delta_grid": delta_summary["delta_grid"],
        "eta_moment_backend": backend_used,
    }


def fit_linedet_grid(
    y,
    hyperparams,
    zeta_grid,
    delta_grid,
    sigma2=None,
    zeta_resolution=0.001,
    cov_case=1,
    eta_moment_backend="auto",
    cred_mass=THREE_SIGMA_CRED_MASS,
    n_jobs=1,
    chunk_size=None,
    mvn_cdf_options=None,
    blas_threads=None,
    sigma2_null=None,
    sigma2_convention="model_specific",
    sigma2_lower_bound=0.0,
    delta_prior_weights=None,
):
    blas_threads = _resolve_parallel_blas_threads(n_jobs, blas_threads)
    if sigma2_convention not in {"model_specific", "shared_m1"}:
        raise ValueError(
            "sigma2_convention must be 'model_specific' or 'shared_m1'"
        )
    if sigma2 is None:
        sigma2 = estimate_sigma2(
            y,
            hyperparams,
            cov_case=cov_case,
            sigma2_lower_bound=sigma2_lower_bound,
        )
        sigma2_source = "estimated"
    else:
        sigma2 = float(sigma2)
        sigma2_source = "provided"
    sigma2_alt = float(sigma2)
    if sigma2_null is not None:
        sigma2_null = float(sigma2_null)
        sigma2_null_source = "provided"
        sigma2_convention_used = "model_specific"
    elif sigma2_source == "provided" or sigma2_convention == "shared_m1":
        sigma2_null = sigma2_alt
        sigma2_null_source = "reused_m1"
        sigma2_convention_used = "shared_m1"
    else:
        sigma2_null = estimate_null_sigma2(
            y,
            hyperparams,
            cov_case=cov_case,
            sigma2_lower_bound=sigma2_lower_bound,
        )
        sigma2_null_source = "estimated"
        sigma2_convention_used = "model_specific"

    zeta_grid = np.asarray(zeta_grid, dtype=float)
    delta_grid = np.asarray(delta_grid, dtype=float)
    delta_prior_weights = validated_quadrature_weights(
        delta_grid, delta_prior_weights
    )
    param_grid = pd.DataFrame(
        [(zeta, delta) for zeta in zeta_grid for delta in delta_grid],
        columns=["zeta", "delta"],
    )
    alt_model = compute_null_model(
        y,
        hyperparams,
        sigma2=sigma2_alt,
        cov_case=cov_case,
    )
    null_model = (
        alt_model
        if sigma2_null == sigma2_alt
        else compute_null_model(
            y,
            hyperparams,
            sigma2=sigma2_null,
            cov_case=cov_case,
        )
    )
    evaluated = evaluate_param_grid_rows(
        y,
        hyperparams,
        param_grid,
        null_model=alt_model,
        sigma2=sigma2_alt,
        zeta_resolution=zeta_resolution,
        delta_prior_values=delta_grid,
        delta_prior_weights=delta_prior_weights,
        n_jobs=n_jobs,
        chunk_size=chunk_size,
        mvn_cdf_options=mvn_cdf_options,
        blas_threads=blas_threads,
    )
    summary = summarize_param_grid(evaluated)
    log_evidence_null = null_model["log_evidence_null"]
    hpd_set = hpd_grid_multimodal(
        summary["zeta_posterior"]["zeta"].to_numpy(float),
        summary["zeta_posterior"]["post_weight"].to_numpy(float),
        cred_mass=cred_mass,
        cell_width=zeta_resolution,
    )
    delta_summary = estimate_delta_at_zeta(
        y,
        hyperparams,
        zeta=summary["zeta_hat"],
        delta_grid=delta_grid,
        null_model=alt_model,
        sigma2=sigma2_alt,
        delta_prior_weights=delta_prior_weights,
    )
    fit_point = compute_alt_loge_point(
        y,
        hyperparams,
        zeta=summary["zeta_hat"],
        delta=delta_summary["delta_hat"],
        null_model=alt_model,
        sigma2=sigma2_alt,
    )
    eta_fit, eta_fit_backend = truncated_eta_mean_from_alt_result(
        fit_point,
        eta_moment_backend=eta_moment_backend,
    )
    background = compute_background_posterior(hyperparams, alt_model)
    eta_summary = estimate_eta_at_zeta(
        y,
        hyperparams,
        zeta=summary["zeta_hat"],
        delta_grid=delta_grid,
        null_model=alt_model,
        sigma2=sigma2_alt,
        eta_moment_backend=eta_moment_backend,
        delta_prior_weights=delta_prior_weights,
    )

    return {
        "log_BF": summary["log_evidence_alt"] - log_evidence_null,
        "log_evidence_alt": summary["log_evidence_alt"],
        "log_evidence_null": log_evidence_null,
        "zeta_hat": summary["zeta_hat"],
        "zeta_post_mean": summary["zeta_post_mean"],
        "hpd_set": hpd_set,
        "delta_hat": delta_summary["delta_hat"],
        "delta_weights": delta_summary["delta_weights"],
        "delta_grid": delta_grid.copy(),
        "delta_prior_weights": delta_prior_weights.copy(),
        "alpha_hat": background["alpha_hat"],
        "alpha_var": background["alpha_var"],
        "beta_hat": background["beta_hat"],
        "beta_var": background["beta_var"],
        "eta_hat": eta_summary["eta_hat"],
        "eta_fit": eta_fit,
        "eta_fit_moment_backend": eta_fit_backend,
        "eta_means_by_delta": eta_summary["eta_means_by_delta"],
        "eta_moment_backend": eta_summary["eta_moment_backend"],
        "eta_ls": fit_point["eta_ls"],
        "W": fit_point["W"],
        "zeta_posterior": summary["zeta_posterior"],
        "param_grid": evaluated,
        "null_model": null_model,
        "alt_model": alt_model,
        "sigma2": sigma2_alt,
        "sigma2_alt": sigma2_alt,
        "sigma2_null": float(sigma2_null),
        "sigma2_convention": sigma2_convention_used,
        "sigma2_source": sigma2_source,
        "sigma2_null_source": sigma2_null_source,
    }


def _sample_truncated_mvn_gibbs(
    rng,
    mean,
    cov,
    D,
    d,
    n,
    *,
    initial,
):
    """Continue a stationary linearly truncated MVN by coordinate Gibbs."""
    precision = np.linalg.inv(cov)
    n_dim = mean.size
    state = np.asarray(initial, dtype=float).copy()
    if np.any(D @ state < d - 1.0e-10):
        raise ValueError("initial truncated MVN state is infeasible")

    samples = np.empty((int(n), n_dim), dtype=float)
    for sweep in range(int(n)):
        for coordinate in range(n_dim):
            precision_jj = float(precision[coordinate, coordinate])
            centered = state - mean
            conditional_mean = float(
                mean[coordinate]
                - (
                    precision[coordinate] @ centered
                    - precision_jj * centered[coordinate]
                )
                / precision_jj
            )
            conditional_sd = np.sqrt(1.0 / precision_jj)
            coefficient = D[:, coordinate]
            remainder = D @ state - coefficient * state[coordinate]
            rhs = d - remainder
            positive = coefficient > 1.0e-14
            negative = coefficient < -1.0e-14
            lower = (
                float(np.max(rhs[positive] / coefficient[positive]))
                if np.any(positive)
                else -np.inf
            )
            upper = (
                float(np.min(rhs[negative] / coefficient[negative]))
                if np.any(negative)
                else np.inf
            )
            if lower > upper + 1.0e-12:
                raise RuntimeError("truncated MVN Gibbs bounds are infeasible")
            lower_standard = (lower - conditional_mean) / conditional_sd
            upper_standard = (upper - conditional_mean) / conditional_sd
            state[coordinate] = scipy_truncnorm.rvs(
                lower_standard,
                upper_standard,
                loc=conditional_mean,
                scale=conditional_sd,
                random_state=rng,
            )

        if np.any(D @ state < d - 1.0e-9):
            raise RuntimeError("truncated MVN Gibbs sampler produced an invalid draw")
        samples[sweep] = state
    return samples


def _gibbs_effective_sample_size(samples):
    """Return the minimum coordinate-wise nonoverlapping batch-means ESS."""
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 2 or samples.shape[0] < 4:
        return np.nan

    n_draws, n_dim = samples.shape
    batch_size = max(1, int(np.floor(np.sqrt(n_draws))))
    n_batches = n_draws // batch_size
    used = n_batches * batch_size
    batch_means = samples[:used].reshape(n_batches, batch_size, n_dim).mean(axis=1)
    marginal_variance = np.var(samples, axis=0, ddof=1)
    long_run_variance = batch_size * np.var(batch_means, axis=0, ddof=1)
    ess = np.empty(n_dim, dtype=float)
    for coordinate in range(n_dim):
        if marginal_variance[coordinate] == 0.0:
            ess[coordinate] = float(n_draws)
        elif long_run_variance[coordinate] > 0.0:
            ess[coordinate] = (
                n_draws
                * marginal_variance[coordinate]
                / long_run_variance[coordinate]
            )
        else:
            ess[coordinate] = np.nan
    return float(np.nanmin(ess))


def _summarize_total_effective_draws(sampling_summaries, requested):
    """Summarize raw and effective constrained-normal draws."""
    effective_draws = float(
        sum(summary["effective_draws"] for summary in sampling_summaries)
    )
    raw_draws = int(
        sum(
            summary.get(
                "n_raw",
                summary.get("n_rejection", 0) + summary.get("n_gibbs", 0),
            )
            for summary in sampling_summaries
        )
    )
    requested = int(requested)
    return {
        "effective_draws": effective_draws,
        "raw_draws": raw_draws,
        "requested_draws": requested,
        "requirement_met": bool(
            np.isfinite(effective_draws) and effective_draws >= requested
        ),
    }


def _require_total_effective_draws(sampling_summaries, requested):
    """Require rejection counts plus Gibbs ESS to meet the draw request."""
    summary = _summarize_total_effective_draws(sampling_summaries, requested)
    if not summary["requirement_met"]:
        raise RuntimeError(
            "truncated MVN sampling supplied an estimated effective sample "
            f"size of {summary['effective_draws']:.1f}, below the requested "
            f"{summary['requested_draws']}; "
            "posterior predictive diagnostics are unavailable"
        )
    return summary["effective_draws"]


def sample_truncated_mvn_linear(
    rng,
    mean,
    cov,
    D,
    d,
    n,
    batch_size=256,
    max_draws=TRUNCATED_MVN_REJECTION_MAX_DRAWS,
    fallback_initial=None,
    gibbs_burnin=TRUNCATED_MVN_GIBBS_BURNIN,
    return_sampling_summary=False,
):
    mean = np.asarray(mean, dtype=float)
    cov = np.asarray(cov, dtype=float)
    D = np.asarray(D, dtype=float)
    d = np.asarray(d, dtype=float)
    samples = []
    draws = 0
    while len(samples) < n and draws < max_draws:
        curr_n = min(batch_size, max_draws - draws)
        proposal = rng.multivariate_normal(mean, cov, size=curr_n)
        draws += curr_n
        keep = np.all((D @ proposal.T).T >= d, axis=1)
        if np.any(keep):
            samples.extend(proposal[keep])
    if len(samples) >= n:
        result = np.asarray(samples[:n])
        sampling_summary = {
            "n_rejection": int(n),
            "n_gibbs": 0,
            "n_raw": int(n),
            "n_burnin": 0,
            "initialization": "rejection",
            "gibbs_min_ess": 0.0,
            "effective_draws": float(n),
        }
        return (result, sampling_summary) if return_sampling_summary else result

    accepted = np.asarray(samples, dtype=float).reshape(-1, mean.size)
    remaining = int(n) - len(samples)
    if not len(accepted):
        if fallback_initial is None:
            raise RuntimeError(
                "truncated MVN rejection sampler could not provide a stationary "
                "starting draw for Gibbs sampling"
            )
        initial = (
            fallback_initial()
            if callable(fallback_initial)
            else fallback_initial
        )
        initial = np.asarray(initial, dtype=float)
        if not np.isfinite(initial).all() or np.any(D @ initial < d):
            from scipy.optimize import linprog
            # Find an interior start in posterior-standardized coordinates.
            L = np.linalg.cholesky(cov)
            A = D @ L
            scale = np.linalg.norm(A, axis=1)
            if np.any(scale <= 0):
                raise RuntimeError("degenerate initialization constraint")
            A = A / scale[:, None]
            b = (d - D @ mean) / scale
            feasible = linprog(np.zeros(len(mean)), A_ub=-A, b_ub=-(b+1e-7),
                               bounds=[(None, None)]*len(mean), method="highs")
            if not feasible.success:
                raise RuntimeError("unable to initialize constrained posterior sampler")
            initial = mean + L @ feasible.x
        initialization = "feasible_fallback"
        burnin = int(gibbs_burnin)
        if burnin < 0:
            raise ValueError("gibbs_burnin must be nonnegative")
    else:
        initial = accepted[-1]
        initialization = "stationary_rejection"
        burnin = 0
    fallback_with_burnin = _sample_truncated_mvn_gibbs(
        rng,
        mean,
        cov,
        D,
        d,
        remaining + burnin,
        initial=initial,
    )
    fallback = fallback_with_burnin[burnin:]
    gibbs_min_ess = _gibbs_effective_sample_size(fallback)
    if not np.isfinite(gibbs_min_ess):
        gibbs_min_ess = 0.0
    result = np.vstack([accepted, fallback])
    sampling_summary = {
        "n_rejection": int(len(accepted)),
        "n_gibbs": int(len(fallback)),
        "n_raw": int(len(result)),
        "n_burnin": burnin,
        "initialization": initialization,
        "gibbs_min_ess": float(gibbs_min_ess),
        "effective_draws": float(len(accepted) + gibbs_min_ess),
    }
    return (result, sampling_summary) if return_sampling_summary else result


def _eta_column_names(labels):
    counts = {}
    names = []
    for label in labels:
        label = str(label)
        counts[label] = counts.get(label, 0) + 1
        suffix = "" if counts[label] == 1 else f"#{counts[label]}"
        names.append(f"eta:{label}{suffix}")
    return names


def sample_posterior_parameters(
    y,
    hyperparams,
    fit_result,
    n=5000,
    seed=1,
    inactive_value=np.nan,
    include_fixed_companions=False,
):
    """Draw posterior samples of redshift, line width, and line intensities.

    The grid posterior supplies ``zeta`` and ``delta``. Conditional eta draws
    are sampled from the truncated normal posterior at each sampled grid point.
    Set ``inactive_value=0.0`` for global diagnostic plots where inactive lines
    should appear as point masses at zero.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=float)
    null_model = (
        fit_result["alt_model"]
        if "alt_model" in fit_result
        else fit_result["null_model"]
    )
    sigma2 = float(fit_result.get("sigma2_alt", fit_result["sigma2"]))

    param_grid = fit_result["param_grid"]
    log_joint = param_grid["log_joint"].to_numpy(float)
    weights = np.exp(log_joint - logsumexp(log_joint))
    sample_idx = rng.choice(np.arange(len(param_grid)), size=n, replace=True, p=weights)
    sampled_grid = param_grid.iloc[sample_idx][["zeta", "delta"]].reset_index(drop=True)
    draws = pd.DataFrame(
        {
            "draw": np.arange(n, dtype=int),
            "zeta": sampled_grid["zeta"].to_numpy(float),
            "delta": sampled_grid["delta"].to_numpy(float),
        }
    )
    all_eta_cols = _eta_column_names(hyperparams.lines)
    free_mask = np.zeros(len(all_eta_cols), dtype=bool)
    free_mask[np.asarray(hyperparams.lab_free_ind, dtype=int) - 1] = True
    eta_draw_cols = all_eta_cols if include_fixed_companions else [
        col for col, is_free in zip(all_eta_cols, free_mask) if is_free
    ]
    for col in eta_draw_cols:
        draws[col] = inactive_value

    alt_context = make_alt_context(y, hyperparams, null_model, sigma2)
    eta_sampling = []
    grouped = sampled_grid.groupby(["zeta", "delta"], sort=False).indices
    for (zeta, delta), indices in grouped.items():
        zeta = float(zeta)
        delta = float(delta)
        alt = compute_alt_loge_point(
            y,
            hyperparams,
            zeta=zeta,
            delta=delta,
            null_model=null_model,
            sigma2=sigma2,
            alt_context=alt_context,
        )
        curr_eta, sampling_summary = sample_truncated_mvn_linear(
            rng,
            alt["mean_post"],
            alt["Sigma_post"],
            alt["D"],
            alt["d"],
            n=len(indices),
            fallback_initial=lambda alt=alt: truncated_eta_mean_from_alt_result(
                alt
            )[0],
            return_sampling_summary=True,
        )
        eta_sampling.append(
            {
                "zeta": zeta,
                "delta": delta,
                "n_requested": int(len(indices)),
                **sampling_summary,
            }
        )
        active_obj = get_active(hyperparams.lambdas, np.array([zeta]), hyperparams)
        active = active_obj["active"].ravel().astype(bool)
        active_free_idx = np.where(active)[0]
        eta_cols = [all_eta_cols[i] for i in active_free_idx]
        for local_i, draw_i in enumerate(indices):
            draws.loc[draw_i, eta_cols] = curr_eta[local_i]

        if include_fixed_companions:
            active_star = active_obj["active_star"].ravel().astype(bool)
            fixed_idx = np.where(
                active_star
                & ~active
                & (np.asarray(hyperparams.eta_fac, dtype=float) != 0.0)
            )[0]
            for j in fixed_idx:
                source = int(hyperparams.eta_parent_ind[j]) - 1
                if source < 0 or source >= len(all_eta_cols):
                    continue
                source_col = all_eta_cols[source]
                fixed_col = all_eta_cols[j]
                if source_col in draws.columns and fixed_col in draws.columns:
                    draws.loc[indices, fixed_col] = (
                        float(hyperparams.eta_fac[j])
                        * draws.loc[indices, source_col].to_numpy(float)
                    )

    _require_total_effective_draws(eta_sampling, n)
    return draws


def sample_posterior_predictive(
    y,
    hyperparams,
    fit_result,
    n=5000,
    seed=1,
    require_full_eta_ess=True,
):
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=float)
    null_model = (
        fit_result["alt_model"]
        if "alt_model" in fit_result
        else fit_result["null_model"]
    )
    sigma2 = float(fit_result.get("sigma2_alt", fit_result["sigma2"]))
    C_diag = covariance_diag(hyperparams, sigma2, cov_case=1)

    alpha_sample = rng.normal(
        loc=fit_result["alpha_hat"],
        scale=np.sqrt(fit_result["alpha_var"]),
        size=n,
    )
    beta_sample = rng.multivariate_normal(
        fit_result["beta_hat"],
        fit_result["beta_var"],
        size=n,
    )

    param_grid = fit_result["param_grid"]
    log_joint = param_grid["log_joint"].to_numpy(float)
    weights = np.exp(log_joint - logsumexp(log_joint))
    sample_idx = rng.choice(np.arange(len(param_grid)), size=n, replace=True, p=weights)
    sampled_grid = param_grid.iloc[sample_idx][["zeta", "delta"]].reset_index(drop=True)

    alt_context = make_alt_context(y, hyperparams, null_model, sigma2)
    eta_sample = [None] * n
    W_list = [None] * n
    eta_sampling = []
    grouped = sampled_grid.groupby(["zeta", "delta"], sort=False).indices
    for (zeta, delta), indices in grouped.items():
        alt = compute_alt_loge_point(
            y,
            hyperparams,
            zeta=float(zeta),
            delta=float(delta),
            null_model=null_model,
            sigma2=sigma2,
            alt_context=alt_context,
        )
        curr_eta, sampling_summary = sample_truncated_mvn_linear(
            rng,
            alt["mean_post"],
            alt["Sigma_post"],
            alt["D"],
            alt["d"],
            n=len(indices),
            fallback_initial=lambda alt=alt: truncated_eta_mean_from_alt_result(
                alt
            )[0],
            return_sampling_summary=True,
        )
        eta_sampling.append(
            {
                "zeta": float(zeta),
                "delta": float(delta),
                "n_requested": int(len(indices)),
                **sampling_summary,
            }
        )
        for local_i, draw_i in enumerate(indices):
            eta_sample[draw_i] = curr_eta[local_i]
            W_list[draw_i] = alt["W"]

    sampling_quality = _summarize_total_effective_draws(eta_sampling, n)
    if require_full_eta_ess:
        _require_total_effective_draws(eta_sampling, n)
    X = null_model["X_perp"]
    m = np.empty((n, y.size))
    for i in range(n):
        m[i] = alpha_sample[i] + X @ beta_sample[i] + W_list[i] @ eta_sample[i]
    y_tilde = m + rng.normal(scale=np.sqrt(C_diag), size=m.shape)

    return {
        "y_tilde": y_tilde,
        "m": m,
        "alpha": alpha_sample,
        "beta": beta_sample,
        "eta": eta_sample,
        "zeta": sampled_grid["zeta"].to_numpy(float),
        "delta": sampled_grid["delta"].to_numpy(float),
        "eta_sampling": eta_sampling,
        "eta_effective_draws": sampling_quality["effective_draws"],
        "eta_raw_draws": sampling_quality["raw_draws"],
        "eta_ess_requirement_met": sampling_quality["requirement_met"],
    }


def posterior_predictive_summary(data, draws, gap_indices=(56, 132)):
    y_tilde = np.asarray(draws["y_tilde"], dtype=float)
    out = pd.DataFrame(
        {
            "wavelength": data["wavelength"].to_numpy(float),
            "flux": data["flux"].to_numpy(float),
            "median": np.median(y_tilde, axis=0),
            "mean": np.mean(y_tilde, axis=0),
            "lower": np.quantile(y_tilde, 0.025, axis=0),
            "upper": np.quantile(y_tilde, 0.975, axis=0),
        }
    )
    out["segment"] = 1
    for segment, gap_idx in enumerate(gap_indices, start=2):
        if gap_idx < len(out):
            out.loc[gap_idx:, "segment"] = segment
    return out


def average_line_profiles_over_cells(hyperparams):
    """Use Gaussian averages over midpoint cells inferred within each region.

    This is an observation-model sensitivity option, not a claim about how the
    extraction software constructs its flux estimates.
    """
    labels = hyperparams.background_region_labels
    if labels is None:
        raise ValueError("cell averaging requires observed region labels")
    lower, upper = np.empty_like(hyperparams.lambdas), np.empty_like(hyperparams.lambdas)
    for region in np.unique(labels):
        rows = np.flatnonzero(labels == region)
        wave = hyperparams.lambdas[rows]
        if len(wave) < 2 or np.any(np.diff(wave) <= 0):
            raise ValueError("cell averaging requires increasing wavelengths within each region")
        edges = np.r_[wave[0]-(wave[1]-wave[0])/2, (wave[:-1]+wave[1:])/2,
                      wave[-1]+(wave[-1]-wave[-2])/2]
        lower[rows], upper[rows] = edges[:-1], edges[1:]
    return replace(hyperparams, profile_cell_lower=lower, profile_cell_upper=upper)
