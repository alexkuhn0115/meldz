"""Load fixed inputs for numerical regression tests."""

import numpy as np
import pandas as pd

from meldz.model import Hyperparams
from meldz.presets import JWSTSetup, JWST_ZETA_GRID, JWST_ZETA_RESOLUTION, _error_column
from meldz.quadrature import validated_quadrature_weights


SUBMITTED_MINIMUM_RATIO_CONSTRAINTS = (
    (("Hgamma", 0.4341684), ("Hbeta", 0.4862683), 2.173913),
    (("Hbeta", 0.4862683), ("Halpha", 0.6564610), 2.86),
)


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




# Historical setup for numerical regression tests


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

JWST_MISSING_INTERVALS = np.array(
    [
        [1.28, 1.33],
        [1.67, 1.78],
    ],
    dtype=float,
)

LEGACY_JWST_DELTA_GRID = np.array([1.0, 1.5, 2.0, 2.5, 3.0])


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


