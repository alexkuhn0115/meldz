from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from meldz.model import Hyperparams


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
JWST_DELTA_GRID = np.array([1.0, 1.5, 2.0, 2.5, 3.0])
JWST_ZETA_RESOLUTION = 0.001
JWST_ZETA_GRID = np.round(np.arange(0.001, 4.0, JWST_ZETA_RESOLUTION), 3)


@dataclass(frozen=True)
class JWSTSetup:
    hyperparams: Hyperparams
    zeta_grid: np.ndarray
    delta_grid: np.ndarray
    zeta_resolution: float


def _error_column(data):
    if "err" in data.columns:
        return "err"
    if "error" in data.columns:
        return "error"
    raise ValueError("JWST spectrum data must contain an 'err' or 'error' column")


def build_jwst_setup(
    data,
    *,
    zeta_grid=None,
    delta_grid=None,
    zeta_resolution=JWST_ZETA_RESOLUTION,
):
    """Build the manuscript JWST model setup for one prepared spectrum table."""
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

    hyperparams = Hyperparams(
        lambdas=lambdas,
        err=err,
        lab=line_table["lab_wavelength"].to_numpy(float),
        lines=line_table["line_name"].astype(str).tolist(),
        eta_fac=eta_fac,
        lab_free_ind=np.where(eta_fac == 0.0)[0] + 1,
        lab_fix_ind=np.where(eta_fac != 0.0)[0] + 1,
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
    )
    return JWSTSetup(
        hyperparams=hyperparams,
        zeta_grid=np.asarray(JWST_ZETA_GRID if zeta_grid is None else zeta_grid, dtype=float),
        delta_grid=np.asarray(JWST_DELTA_GRID if delta_grid is None else delta_grid, dtype=float),
        zeta_resolution=float(zeta_resolution),
    )
