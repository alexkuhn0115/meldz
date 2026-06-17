#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import meldz


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare manuscript-format JWST .dat spectra as one long CSV."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory containing Par028_*.specG115pG150pG200_1D.dat files.",
    )
    parser.add_argument(
        "--redshifts",
        type=Path,
        default=None,
        help="Optional redshifts.dat file with full_objid metadata.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Long-form CSV to write.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    prepared = meldz.prepare_jwst_dat_batch(args.data_dir, redshifts=args.redshifts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    prepared.to_csv(args.output, index=False, float_format="%.17g")
    n_objects = prepared["object_id"].nunique()
    print(f"Wrote {len(prepared)} rows for {n_objects} spectra to {args.output}")


if __name__ == "__main__":
    main()
