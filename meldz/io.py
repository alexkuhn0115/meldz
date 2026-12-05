from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits


# Input conventions


JWST_DAT_PATTERN = re.compile(r"^Par028_(\d{5})\.specG115pG150pG200_1D\.dat$")
GRIZLI_SPEC1D_PATTERN = re.compile(r"^Par\d+_(\d{5})\.spec1D\.fits$")

PASSAGE_PAR028_FILTER_INTERVALS_UM = {
    "F115W": (1.013, 1.283),
    "F150W": (1.330, 1.671),
    "F200W": (1.751, 2.240),
}


# Grizli FITS input


def read_grizli_spec1d(
    path,
    *,
    observed_intervals=PASSAGE_PAR028_FILTER_INTERVALS_UM,
    subtract_contam=True,
    object_id=None,
):
    """Read the combined filter-level spectra from a Grizli ``spec1D.fits``.

    The default filter windows match the PASSAGE Par028 analysis. Extensions
    with an ``EXTVER`` value are orientation-specific and are not included in
    the primary combined spectrum.
    """
    path = Path(path)
    if object_id is None:
        object_id = _object_id_from_grizli_spec1d(path)
    object_id = f"{int(object_id):05d}" if str(object_id).isdigit() else str(object_id)
    interval_items = list(observed_intervals.items())
    frames = []
    with fits.open(path) as hdul:
        for filter_name, (lower, upper) in interval_items:
            candidates = [
                hdu
                for hdu in hdul[1:]
                if hdu.name == filter_name
                and hdu.header.get("EXTVER") is None
                and hasattr(hdu, "columns")
            ]
            if not candidates:
                continue
            if len(candidates) != 1:
                raise ValueError(
                    f"expected one combined unversioned {filter_name} HDU in {path}; "
                    f"found {len(candidates)}"
                )
            table = candidates[0].data
            required = {"wave", "flux", "ferr", "contam", "npix"}
            missing = required.difference(table.names)
            if missing:
                raise ValueError(
                    f"{path} {filter_name} HDU is missing columns: {sorted(missing)}"
                )
            wavelength = np.asarray(table["wave"], dtype=float) / 1.0e4
            raw_flux = np.asarray(table["flux"], dtype=float) * 1.0e20
            err = np.asarray(table["ferr"], dtype=float) * 1.0e20
            contam = np.asarray(table["contam"], dtype=float) * 1.0e20
            npix = np.asarray(table["npix"], dtype=int)
            keep = (
                np.isfinite(wavelength)
                & np.isfinite(raw_flux)
                & np.isfinite(err)
                & np.isfinite(contam)
                & (err > 0.0)
                & (npix > 0)
                & (wavelength > float(lower))
                & (wavelength < float(upper))
            )
            flux = raw_flux - contam if subtract_contam else raw_flux.copy()
            frames.append(
                pd.DataFrame(
                    {
                        "object_id": object_id,
                        "filter": filter_name,
                        "wavelength": wavelength[keep],
                        "flux": flux[keep],
                        "err": err[keep],
                        "raw_flux": raw_flux[keep],
                        "contam": contam[keep],
                        "npix": npix[keep],
                    }
                )
            )
    if not frames:
        raise ValueError(f"no usable combined filter-level spectra found in {path}")
    return pd.concat(frames, ignore_index=True)


def prepare_grizli_spec1d_batch(
    data_dir,
    *,
    observed_intervals=PASSAGE_PAR028_FILTER_INTERVALS_UM,
    subtract_contam=True,
):
    """Prepare all Par028 ``spec1D.fits`` spectra in a directory."""
    data_dir = Path(data_dir)
    files = sorted(data_dir.glob("Par028_*.spec1D.fits"))
    if not files:
        raise FileNotFoundError(f"no Grizli spec1D FITS files found in {data_dir}")
    return pd.concat(
        [
            read_grizli_spec1d(
                path,
                observed_intervals=observed_intervals,
                subtract_contam=subtract_contam,
            )
            for path in files
        ],
        ignore_index=True,
    )


def observed_intervals_from_filters(
    data,
    filter_intervals=PASSAGE_PAR028_FILTER_INTERVALS_UM,
    maximum_missing_cells=1,
):
    """Return one actual outer-support interval for each filter in ``data``.

    Each interval uses the first and last observed wavelength in its filter.
    An internal gap containing more than ``maximum_missing_cells`` expected
    wavelength cells emits a warning but does not split the interval.
    """
    data = pd.DataFrame(data)
    required = {"filter", "wavelength"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(
            f"prepared spectrum is missing required columns: {sorted(missing)}"
        )
    if (
        not isinstance(maximum_missing_cells, (int, np.integer))
        or int(maximum_missing_cells) < 0
    ):
        raise ValueError("maximum_missing_cells must be a nonnegative integer")
    maximum_missing_cells = int(maximum_missing_cells)

    present = set(data["filter"].astype(str))
    unknown = present.difference(filter_intervals)
    if unknown:
        raise ValueError(f"no observed interval configured for filters: {sorted(unknown)}")

    segments = []
    for name, (nominal_lower, nominal_upper) in filter_intervals.items():
        if name not in present:
            continue
        wavelengths = np.sort(
            data.loc[data["filter"].astype(str) == name, "wavelength"]
            .to_numpy(float)
        )
        if not np.all(np.isfinite(wavelengths)):
            raise ValueError(f"{name} wavelengths must be finite")
        if wavelengths.size < 2:
            raise ValueError(f"{name} needs at least two observed wavelengths")
        if np.any(np.diff(wavelengths) <= 0.0):
            raise ValueError(f"{name} wavelengths must be strictly increasing")
        if wavelengths[0] < nominal_lower or wavelengths[-1] > nominal_upper:
            raise ValueError(f"{name} wavelengths fall outside its configured interval")

        gaps = np.diff(wavelengths)
        spacing = float(np.median(gaps))
        expected_missing = np.maximum(
            np.rint(gaps / spacing).astype(int) - 1,
            0,
        )
        large_gaps = expected_missing[expected_missing > maximum_missing_cells]
        if large_gaps.size:
            warnings.warn(
                f"{name} contains an internal gap with "
                f"{int(large_gaps.max())} expected cells missing; "
                "line eligibility still uses the filter's outer support",
                RuntimeWarning,
                stacklevel=2,
            )
        segments.append((float(wavelengths[0]), float(wavelengths[-1])))
    return segments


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


# Filename helper


def _object_id_from_grizli_spec1d(path):
    match = GRIZLI_SPEC1D_PATTERN.match(Path(path).name)
    if match is None:
        raise ValueError(f"could not parse object ID from filename: {Path(path).name}")
    return match.group(1)


# Older text-format input


def read_jwst_dat(path, object_id=None):
    """Read and scale one manuscript-format JWST .dat spectrum.

    The raw files are expected to contain comma-separated ``wave``, ``flux``,
    and ``error`` columns. Wavelengths are converted from angstroms to micrometers, and fluxes and
    errors are multiplied by ``1e20``.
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


def read_redshift_table(path):
    """Read optional redshift metadata and normalize object IDs to five digits."""
    redshifts = pd.read_csv(path)
    if "full_objid" not in redshifts.columns:
        raise ValueError("redshift table must contain a 'full_objid' column")
    redshifts = redshifts.copy()
    redshifts["object_id"] = redshifts["full_objid"].astype(int).map(lambda x: f"{x:05d}")
    return redshifts


def object_id_from_jwst_dat(path):
    """Extract the five-digit object ID from a manuscript JWST .dat filename."""
    match = JWST_DAT_PATTERN.match(Path(path).name)
    if match is None:
        raise ValueError(f"could not parse object ID from filename: {Path(path).name}")
    return match.group(1)
