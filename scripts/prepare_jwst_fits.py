#!/usr/bin/env python3
"""Prepare PASSAGE Par028 Grizli spec1D FITS files for MELDz."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import meldz


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare PASSAGE Par028 Grizli spec1D FITS spectra as one long CSV."
    )
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--keep-contamination",
        action="store_true",
        help="Use the raw flux instead of the default Grizli contamination-corrected flux.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    prepared = meldz.prepare_grizli_spec1d_batch(
        args.data_dir,
        subtract_contam=not args.keep_contamination,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    prepared.to_csv(args.output, index=False)
    n_spectra = prepared["object_id"].nunique()
    noun = "spectrum" if n_spectra == 1 else "spectra"
    print(f"prepared {n_spectra} {noun} ({len(prepared)} rows): {args.output}")


if __name__ == "__main__":
    main()
