from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace

import numpy as np
import pandas as pd

from meldz.model import Hyperparams, SUBMITTED_MINIMUM_RATIO_CONSTRAINTS
from meldz.quadrature import (
    uniform_midpoint_rule,
    validated_quadrature_weights,
)


JWST_LINE_TABLE = pd.DataFrame(
    {
        "lab_wavelength": [
            0.3727092,
            0.3729875,
            0.4341684,
            0.4862683,
            0.4960295,
            0.500824,
            0.656461,
            0.658528,
            0.671829,
            0.673267,
            0.90711,
            0.95332,
            1.28216,
        ],
        "line_name": [
            "OII",
            "OII",
            "Hgamma",
            "Hbeta",
            "OIII",
            "OIII",
            "Halpha",
            "NII",
            "SII",
            "SII",
            "[SIII]",
            "[SIII]",
            "PaBeta",
        ],
        "eta_fac": [
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            2.98,
            0.0,
            0.0,
            0.0,
            1.355,
            0.0,
            2.5,
            0.0,
        ],
        "eta_parent_ind": [
            0,
            1,
            0,
            0,
            0,
            5,
            0,
            0,
            0,
            9,
            0,
            11,
            0,
        ],
    }
)

JWST_LINE_PRIORS = pd.DataFrame(
    {
        "a2": [
            0.02,
            0.02,
            0.0091743119266055,
            0.02,
            0.2,
            0.596,
            0.2,
            0.02,
            0.02,
            0.0271,
            0.02,
            0.05,
            0.02,
        ],
        "b2": [
            0.01,
            0.01,
            0.01,
            0.01,
            1.0,
            1.0,
            1.0,
            0.01,
            0.01,
            0.01,
            0.01,
            0.01,
            0.01,
        ],
    }
)

PASSAGE_WEAK_LOCATION = 0.05
PASSAGE_WEAK_SCALE = 0.025
PASSAGE_STRONG_LOCATION = 0.10
PASSAGE_STRONG_SCALE = 0.05
PASSAGE_PRIOR_CONFIGURATIONS = {
    "passage_calibrated_primary": {
        "weak_location": 0.05,
        "weak_scale": 0.025,
        "strong_location": 0.10,
        "strong_scale": 0.05,
    },
    "higher_scale_sensitivity": {
        "weak_location": 0.08,
        "weak_scale": 0.04,
        "strong_location": 0.20,
        "strong_scale": 0.10,
    },
}
PASSAGE_OII_REFERENCE_RATIO = 1.5
PASSAGE_SII_REFERENCE_RATIO = 1.0 / 1.4
PASSAGE_OIII_EXACT_RATIO = 3.0
PASSAGE_SIII_EXACT_RATIO = 2.48
PASSAGE_HALPHA_NII_RELATIVE_INTENSITIES = (1.0, 1.0 / 30.0, 1.0 / 10.0)
PASSAGE_RATIO_CONSTRAINTS = (
    (("OII", 0.3729875), ("OII", 0.3727092), 0.38, 1.50),
    (("SII", 0.6718290), ("SII", 0.6732670), 0.42, 1.47),
)
PASSAGE_MINIMUM_RATIO_CONSTRAINTS = (
    (("Hgamma", 0.4341684), ("Hbeta", 0.4862683), 2.10),
    (("Hbeta", 0.4862683), ("Halpha", 0.6564610), 2.75),
)
PASSAGE_LINE_INVENTORIES = {
    "passage_revision": {
        "OII",
        "Hgamma",
        "Hbeta",
        "OIII",
        "Halpha",
        "NII",
        "SII",
        "[SIII]",
        "PaBeta",
        "PaAlpha",
    },
    "passage_core": {
        "OII",
        "Hbeta",
        "OIII",
        "Halpha",
        "[SIII]",
        "PaBeta",
        "PaAlpha",
    },
    "candidate_default": set(JWST_LINE_TABLE["line_name"]).union({"PaAlpha"}),
    "expanded_weak": set(JWST_LINE_TABLE["line_name"]).union(
        {"PaAlpha", "NeIII", "Hdelta", "PaGamma"}
    ),
}
PASSAGE_REVISION_LINE_TABLE = pd.DataFrame(
    {
        "lab_wavelength": [
            0.3727092,
            0.3729875,
            0.4341684,
            0.4862683,
            0.4960295,
            0.5008240,
            0.6564610,
            0.6549850,
            0.6585280,
            0.6718290,
            0.6732670,
            0.9071100,
            0.9533200,
            1.2821600,
            1.8756100,
        ],
        "line_name": [
            "OII",
            "OII",
            "Hgamma",
            "Hbeta",
            "OIII",
            "OIII",
            "Halpha",
            "NII",
            "NII",
            "SII",
            "SII",
            "[SIII]",
            "[SIII]",
            "PaBeta",
            "PaAlpha",
        ],
    }
)
PASSAGE_ADDITIONAL_LINES = pd.DataFrame(
    {
        "lab_wavelength": [0.3868760, 0.4101734, 1.0941100],
        "line_name": ["NeIII", "Hdelta", "PaGamma"],
    }
)


def _fixed_ratio_feature_hyperparameters(
    total_location,
    total_scale,
    relative_intensities,
):
    weights = np.asarray(relative_intensities, dtype=float)
    if weights.ndim != 1 or weights.size == 0:
        raise ValueError("relative_intensities must be a nonempty vector")
    if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
        raise ValueError("relative_intensities must be finite and positive")
    weights = weights / weights.sum()
    return weights * float(total_location), weights * float(total_scale)


def _free_ratio_feature_hyperparameters(total_location, total_scale, ratio):
    weights = np.array([1.0, float(ratio)], dtype=float)
    weights /= weights.sum()
    locations = weights * float(total_location)
    scales = weights / np.linalg.norm(weights) * float(total_scale)
    return locations, scales

JWST_MISSING_INTERVALS = np.array(
    [
        [1.28, 1.33],
        [1.67, 1.78],
    ],
    dtype=float,
)
LEGACY_JWST_DELTA_GRID = np.array([1.0, 1.5, 2.0, 2.5, 3.0])
JWST_DELTA_GRID, JWST_DELTA_PRIOR_WEIGHTS = uniform_midpoint_rule(
    lower=1.0,
    upper=3.0,
    cells=5,
)
JWST_ZETA_RESOLUTION = 0.001
JWST_ZETA_GRID = np.round(np.arange(0.001, 4.0, JWST_ZETA_RESOLUTION), 3)
REVISION_ZETA_MAX = 4.0
REVISION_ZETA_GRID = JWST_ZETA_GRID.copy()
PASSAGE_REGIONAL_BACKGROUND_BASES = {
    "F115W": 4,
    "F150W": 5,
    "F200W": 7,
}


@dataclass(frozen=True)
class JWSTSetup:
    hyperparams: Hyperparams
    zeta_grid: np.ndarray
    delta_grid: np.ndarray
    delta_prior_weights: np.ndarray
    zeta_resolution: float


def _error_column(data):
    if "err" in data.columns:
        return "err"
    if "error" in data.columns:
        return "error"
    raise ValueError("JWST spectrum data must contain an 'err' or 'error' column")


def _coverage_from_observed_intervals(lambdas, observed_intervals):
    intervals = np.asarray(observed_intervals, dtype=float)
    if intervals.ndim != 2 or intervals.shape[1] != 2 or intervals.shape[0] == 0:
        raise ValueError("observed_intervals must be a nonempty sequence of (lower, upper) pairs")
    if not np.all(np.isfinite(intervals)):
        raise ValueError("observed_intervals must contain only finite values")
    if np.any(intervals[:, 0] >= intervals[:, 1]):
        raise ValueError("each observed interval must have lower < upper")
    if np.any(intervals[1:, 0] < intervals[:-1, 1]):
        raise ValueError("observed_intervals must be ordered and non-overlapping")

    covered = np.zeros(len(lambdas), dtype=bool)
    for lower, upper in intervals:
        interval_mask = (lower <= lambdas) & (lambdas <= upper)
        if not np.any(interval_mask):
            raise ValueError(
                f"observed interval ({lower}, {upper}) contains no spectrum wavelengths"
            )
        covered |= interval_mask
    if not np.all(covered):
        raise ValueError("spectrum wavelengths fall outside observed_intervals")

    missing_intervals = np.column_stack(
        [intervals[:-1, 1], intervals[1:, 0]]
    )
    return float(intervals[0, 0]), float(intervals[-1, 1]), missing_intervals


def build_legacy_jwst_setup(
    data,
    *,
    zeta_grid=None,
    delta_grid=None,
    delta_prior_weights=None,
    zeta_resolution=JWST_ZETA_RESOLUTION,
):
    """Build the model setup used for the originally submitted manuscript."""
    data = pd.DataFrame(data)
    required = {"wavelength", "flux"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"JWST spectrum data is missing required columns: {sorted(missing)}")
    err_col = _error_column(data)

    lambdas = data["wavelength"].to_numpy(float)
    flux = data["flux"].to_numpy(float)
    err = data[err_col].to_numpy(float)
    if not np.all(np.isfinite(lambdas)):
        raise ValueError("JWST spectrum wavelengths must be finite")
    if not np.all(np.isfinite(flux)):
        n_bad = int(np.sum(~np.isfinite(flux)))
        raise ValueError(f"JWST spectrum flux values must be finite; found {n_bad} invalid values")
    if not np.all(np.isfinite(err)):
        n_bad = int(np.sum(~np.isfinite(err)))
        raise ValueError(f"JWST spectrum error values must be finite; found {n_bad} invalid values")
    if np.any(err <= 0.0):
        n_bad = int(np.sum(err <= 0.0))
        raise ValueError(f"JWST spectrum error values must be positive; found {n_bad} non-positive values")
    line_table = JWST_LINE_TABLE.copy()
    line_priors = JWST_LINE_PRIORS.copy()
    eta_fac = line_table["eta_fac"].to_numpy(float)
    eta_parent_ind = line_table["eta_parent_ind"].to_numpy(int)

    hyperparams = Hyperparams(
        lambdas=lambdas,
        err=err,
        lab=line_table["lab_wavelength"].to_numpy(float),
        lines=line_table["line_name"].astype(str).tolist(),
        eta_fac=eta_fac,
        eta_parent_ind=eta_parent_ind,
        lab_free_ind=np.where(eta_parent_ind == 0)[0] + 1,
        lab_fix_ind=np.where(eta_parent_ind != 0)[0] + 1,
        n_bases=15,
        degree=3,
        zmin=0.0,
        zmax=4.0,
        lower=float(np.min(lambdas)),
        upper=float(np.max(lambdas)),
        missing_intervals=JWST_MISSING_INTERVALS.copy(),
        a0=5.0,
        b0=10.0,
        a1=0.0,
        b1=30.0,
        a4=3.0,
        b4=3.0,
        a2_vec=line_priors["a2"].to_numpy(float),
        b2_vec=line_priors["b2"].to_numpy(float),
        minimum_ratio_constraints=SUBMITTED_MINIMUM_RATIO_CONSTRAINTS,
    )
    resolved_delta_grid = np.asarray(
        LEGACY_JWST_DELTA_GRID if delta_grid is None else delta_grid,
        dtype=float,
    )
    resolved_delta_weights = validated_quadrature_weights(
        resolved_delta_grid,
        delta_prior_weights,
    )
    return JWSTSetup(
        hyperparams=hyperparams,
        zeta_grid=np.asarray(JWST_ZETA_GRID if zeta_grid is None else zeta_grid, dtype=float),
        delta_grid=resolved_delta_grid,
        delta_prior_weights=resolved_delta_weights,
        zeta_resolution=float(zeta_resolution),
    )


def _build_configurable_jwst_setup(
    data,
    *,
    observed_intervals,
    line_inventory="passage_revision",
    weak_location=PASSAGE_WEAK_LOCATION,
    weak_scale=PASSAGE_WEAK_SCALE,
    strong_location=PASSAGE_STRONG_LOCATION,
    strong_scale=PASSAGE_STRONG_SCALE,
    background_bases_by_filter=None,
    boundary_knot_cells=5,
    extra_interior_knots_by_filter=None,
    zeta_grid=None,
    delta_grid=None,
    delta_prior_weights=None,
    zeta_resolution=JWST_ZETA_RESOLUTION,
):
    """Build the PASSAGE-informed prior-sensitivity specification."""
    if delta_grid is None:
        delta_grid = JWST_DELTA_GRID
        if delta_prior_weights is None:
            delta_prior_weights = JWST_DELTA_PRIOR_WEIGHTS
    setup = build_legacy_jwst_setup(
        data,
        zeta_grid=REVISION_ZETA_GRID if zeta_grid is None else zeta_grid,
        delta_grid=delta_grid,
        delta_prior_weights=delta_prior_weights,
        zeta_resolution=zeta_resolution,
    )
    if line_inventory not in PASSAGE_LINE_INVENTORIES:
        choices = ", ".join(sorted(PASSAGE_LINE_INVENTORIES))
        raise ValueError(f"line_inventory must be one of: {choices}")
    if weak_location < 0.0 or strong_location < 0.0:
        raise ValueError("weak_location and strong_location must be nonnegative")
    if weak_scale <= 0.0 or strong_scale <= 0.0:
        raise ValueError("weak_scale and strong_scale must be positive")

    hp = setup.hyperparams
    lower, upper, missing_intervals = _coverage_from_observed_intervals(
        hp.lambdas,
        observed_intervals,
    )
    line_table = pd.concat(
        [PASSAGE_REVISION_LINE_TABLE, PASSAGE_ADDITIONAL_LINES],
        ignore_index=True,
    )
    line_table = line_table.loc[
        line_table["line_name"].isin(PASSAGE_LINE_INVENTORIES[line_inventory])
    ].reset_index(drop=True)

    lines = line_table["line_name"].astype(str).tolist()
    lab = line_table["lab_wavelength"].to_numpy(float)
    eta_fac = np.zeros(len(line_table), dtype=float)
    eta_parent_ind = np.zeros(len(line_table), dtype=int)
    a2_vec = np.full(len(line_table), weak_location, dtype=float)
    b2_vec = np.full(len(line_table), weak_scale, dtype=float)

    def line_index(name, wavelength):
        matches = np.where(
            (line_table["line_name"].to_numpy() == name)
            & np.isclose(lab, wavelength, rtol=0.0, atol=5.0e-8)
        )[0]
        return int(matches[0]) if matches.size else None

    oii_blue = line_index("OII", 0.3727092)
    oii_red = line_index("OII", 0.3729875)
    oiii_blue = line_index("OIII", 0.4960295)
    oiii_red = line_index("OIII", 0.5008240)
    halpha = line_index("Halpha", 0.6564610)
    nii_blue = line_index("NII", 0.6549850)
    nii_red = line_index("NII", 0.6585280)
    sii_blue = line_index("SII", 0.6718290)
    sii_red = line_index("SII", 0.6732670)
    siii_blue = line_index("[SIII]", 0.9071100)
    siii_red = line_index("[SIII]", 0.9533200)
    if oii_blue is not None and oii_red is not None:
        locations, scales = _free_ratio_feature_hyperparameters(
            weak_location,
            weak_scale,
            PASSAGE_OII_REFERENCE_RATIO,
        )
        a2_vec[[oii_blue, oii_red]] = locations
        b2_vec[[oii_blue, oii_red]] = scales
    if oiii_blue is not None and oiii_red is not None:
        eta_fac[oiii_red] = PASSAGE_OIII_EXACT_RATIO
        eta_parent_ind[oiii_red] = oiii_blue + 1
        locations, scales = _fixed_ratio_feature_hyperparameters(
            strong_location,
            strong_scale,
            (1.0, PASSAGE_OIII_EXACT_RATIO),
        )
        a2_vec[[oiii_blue, oiii_red]] = locations
        b2_vec[[oiii_blue, oiii_red]] = scales
    if halpha is not None and nii_blue is not None and nii_red is not None:
        eta_fac[nii_blue] = PASSAGE_HALPHA_NII_RELATIVE_INTENSITIES[1]
        eta_fac[nii_red] = PASSAGE_HALPHA_NII_RELATIVE_INTENSITIES[2]
        eta_parent_ind[[nii_blue, nii_red]] = halpha + 1
        locations, scales = _fixed_ratio_feature_hyperparameters(
            strong_location,
            strong_scale,
            PASSAGE_HALPHA_NII_RELATIVE_INTENSITIES,
        )
        a2_vec[[halpha, nii_blue, nii_red]] = locations
        b2_vec[[halpha, nii_blue, nii_red]] = scales
    elif halpha is not None:
        a2_vec[halpha] = strong_location
        b2_vec[halpha] = strong_scale
    if sii_blue is not None and sii_red is not None:
        locations, scales = _free_ratio_feature_hyperparameters(
            weak_location,
            weak_scale,
            PASSAGE_SII_REFERENCE_RATIO,
        )
        a2_vec[[sii_blue, sii_red]] = locations
        b2_vec[[sii_blue, sii_red]] = scales
    if siii_blue is not None and siii_red is not None:
        eta_fac[siii_red] = PASSAGE_SIII_EXACT_RATIO
        eta_parent_ind[siii_red] = siii_blue + 1
        locations, scales = _fixed_ratio_feature_hyperparameters(
            weak_location,
            weak_scale,
            (1.0, PASSAGE_SIII_EXACT_RATIO),
        )
        a2_vec[[siii_blue, siii_red]] = locations
        b2_vec[[siii_blue, siii_red]] = scales

    background_bases = PASSAGE_REGIONAL_BACKGROUND_BASES if background_bases_by_filter is None else background_bases_by_filter
    extra_knots = {} if extra_interior_knots_by_filter is None else extra_interior_knots_by_filter
    regional_knots = ()
    regional_labels = None
    regional_bases = ()
    regional_n_bases = hp.n_bases
    if "filter" in data.columns:
        filter_values = data["filter"].astype(str).to_numpy()
        present_filters = [
            name for name in background_bases
            if np.any(filter_values == name)
        ]
        unknown_filters = set(filter_values).difference(
            background_bases
        )
        if unknown_filters:
            raise ValueError(
                "no regional background basis configured for filters: "
                f"{sorted(unknown_filters)}"
            )
        regional_labels = np.empty(len(filter_values), dtype=int)
        for index, name in enumerate(present_filters):
            regional_labels[filter_values == name] = index
        regional_bases = tuple(
            background_bases[name] for name in present_filters
        )
        # Preserve the original interior knots, then add one near each boundary.
        knot_rows = []
        for name, count in zip(present_filters, regional_bases):
            wave = data.loc[data["filter"].astype(str) == name, "wavelength"].to_numpy(float)
            interior = np.quantile(wave, np.linspace(0., 1., count - hp.degree + 1)[1:-1])
            knots = interior
            if boundary_knot_cells is not None:
                cells = int(boundary_knot_cells)
                if cells < 1 or len(wave) <= cells + 1:
                    raise ValueError("boundary knot spacing must lie inside each observed region")
                knots = np.sort(np.r_[knots, wave[cells], wave[-cells-1]])
            for _ in range(int(extra_knots.get(name, 0))):
                if len(knots) < 2:
                    raise ValueError("additional interior knots require two existing interior knots")
                widths = np.diff(knots)
                i = np.flatnonzero(np.isclose(widths, widths.max(), atol=1e-12, rtol=1e-9))[0]
                knots = np.sort(np.r_[knots, (knots[i]+knots[i+1])/2])
            knot_rows.append(tuple(knots))
        regional_knots = tuple(knot_rows)
        regional_bases = tuple(len(knots) + hp.degree + 1 for knots in regional_knots)
        regional_n_bases = sum(regional_bases)

    hyperparams = replace(
        hp,
        lab=lab,
        lines=lines,
        eta_fac=eta_fac,
        eta_parent_ind=eta_parent_ind,
        lab_free_ind=np.where(eta_parent_ind == 0)[0] + 1,
        lab_fix_ind=np.where(eta_parent_ind != 0)[0] + 1,
        a2_vec=a2_vec,
        b2_vec=b2_vec,
        minimum_ratio_constraints=PASSAGE_MINIMUM_RATIO_CONSTRAINTS,
        ratio_constraints=PASSAGE_RATIO_CONSTRAINTS,
        a4=3.0,
        b4=3.0,
        zmin=0.0,
        zmax=REVISION_ZETA_MAX,
        lower=lower,
        upper=upper,
        missing_intervals=missing_intervals,
        n_bases=regional_n_bases,
        background_region_labels=regional_labels,
        background_bases_by_region=regional_bases,
        background_knots_by_region=regional_knots,
        a0=0.0,
    )
    return replace(setup, hyperparams=hyperparams)


def build_jwst_setup(
    data,
    *,
    observed_intervals=None,
    maximum_missing_cells=1,
    line_inventory="passage_revision",
    weak_location=PASSAGE_WEAK_LOCATION,
    weak_scale=PASSAGE_WEAK_SCALE,
    strong_location=PASSAGE_STRONG_LOCATION,
    strong_scale=PASSAGE_STRONG_SCALE,
    background_bases_by_filter=None,
    boundary_knot_cells=5,
    extra_interior_knots_by_filter=None,
    zeta_grid=None,
    delta_grid=None,
    delta_prior_weights=None,
    zeta_resolution=JWST_ZETA_RESOLUTION,
):
    """Build the finalized PASSAGE/JWST model setup.

    By default, one observable interval per filter is derived from its first
    and last retained wavelengths. Internal gaps containing more than
    ``maximum_missing_cells`` expected cells emit a data-quality warning but
    do not split line eligibility. Passing ``observed_intervals`` explicitly
    overrides this inference.
    """
    if observed_intervals is None:
        from meldz.io import observed_intervals_from_filters

        observed_intervals = observed_intervals_from_filters(
            data,
            maximum_missing_cells=maximum_missing_cells,
        )
    return _build_configurable_jwst_setup(
        data,
        observed_intervals=observed_intervals,
        line_inventory=line_inventory,
        weak_location=weak_location,
        weak_scale=weak_scale,
        strong_location=strong_location,
        strong_scale=strong_scale,
        background_bases_by_filter=background_bases_by_filter,
        boundary_knot_cells=boundary_knot_cells,
        extra_interior_knots_by_filter=extra_interior_knots_by_filter,
        zeta_grid=zeta_grid,
        delta_grid=delta_grid,
        delta_prior_weights=delta_prior_weights,
        zeta_resolution=zeta_resolution,
    )
