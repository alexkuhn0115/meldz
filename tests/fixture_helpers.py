"""Load fixed inputs for numerical regression tests."""

import numpy as np
import pandas as pd

from meldz.model import Hyperparams, SUBMITTED_MINIMUM_RATIO_CONSTRAINTS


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


