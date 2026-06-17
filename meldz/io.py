from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


JWST_DAT_PATTERN = re.compile(r"^Par028_(\d{5})\.specG115pG150pG200_1D\.dat$")


def object_id_from_jwst_dat(path):
    """Extract the five-digit object ID from a manuscript JWST .dat filename."""
    match = JWST_DAT_PATTERN.match(Path(path).name)
    if match is None:
        raise ValueError(f"could not parse object ID from filename: {Path(path).name}")
    return match.group(1)


def read_jwst_dat(path, object_id=None):
    """Read and scale one manuscript-format JWST .dat spectrum.

    The raw files are expected to contain comma-separated ``wave``, ``flux``,
    and ``error`` columns. Scaling follows the public R preprocessing script:
    Angstrom wavelengths are converted to microns, and flux/error are multiplied
    by ``1e20``.
    """
    path = Path(path)
    raw = pd.read_csv(path)
    required = {"wave", "flux", "error"}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    if object_id is None:
        object_id = object_id_from_jwst_dat(path)
    object_id = f"{int(object_id):05d}" if str(object_id).isdigit() else str(object_id)
    return pd.DataFrame(
        {
            "object_id": object_id,
            "wavelength": raw["wave"].to_numpy(float) / 10000.0,
            "flux": raw["flux"].to_numpy(float) * 1.0e20,
            "err": raw["error"].to_numpy(float) * 1.0e20,
        }
    )


def read_redshift_table(path):
    """Read optional redshift metadata and normalize object IDs to five digits."""
    redshifts = pd.read_csv(path)
    if "full_objid" not in redshifts.columns:
        raise ValueError("redshift table must contain a 'full_objid' column")
    redshifts = redshifts.copy()
    redshifts["object_id"] = redshifts["full_objid"].astype(int).map(lambda x: f"{x:05d}")
    return redshifts


def prepare_jwst_dat_batch(data_dir, redshifts=None):
    """Prepare all manuscript-format JWST .dat files in a directory."""
    data_dir = Path(data_dir)
    files = sorted(data_dir.glob("Par028_*.specG115pG150pG200_1D.dat"))
    if not files:
        raise FileNotFoundError(f"no manuscript-format .dat files found in {data_dir}")
    spectra = pd.concat([read_jwst_dat(path) for path in files], ignore_index=True)
    if redshifts is not None:
        redshift_table = read_redshift_table(redshifts)
        metadata_cols = [
            col for col in redshift_table.columns
            if col not in {"full_objid"}
        ]
        spectra = spectra.merge(
            redshift_table[metadata_cols],
            on="object_id",
            how="left",
        )
    return spectra


def load_prepared_spectrum(path, object_id):
    """Load one object from a prepared long-form spectrum CSV."""
    object_id = f"{int(object_id):05d}" if str(object_id).isdigit() else str(object_id)
    spectra = pd.read_csv(path, dtype={"object_id": str}, float_precision="round_trip")
    spectra["object_id"] = spectra["object_id"].map(
        lambda value: f"{int(value):05d}" if str(value).isdigit() else str(value)
    )
    out = spectra.loc[spectra["object_id"] == object_id].copy()
    if out.empty:
        raise KeyError(f"object_id {object_id} was not found in {path}")
    return out.reset_index(drop=True)
