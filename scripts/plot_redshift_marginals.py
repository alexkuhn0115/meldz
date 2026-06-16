#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import sys
import tempfile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "emline_matplotlib"))


DEFAULT_SPECTRA = ["spec_00004", "spec_00033", "spec_02263"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot redshift marginal posterior spikes from a posterior CSV."
    )
    parser.add_argument(
        "--posterior-input",
        type=Path,
        default=ROOT / "outputs" / "python_full_grid_all_examples_posterior.csv",
        help="CSV with columns spectrum, zeta, and post_weight.",
    )
    parser.add_argument("--spectra", nargs="+", default=DEFAULT_SPECTRA)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "python_redshift_marginals.png",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=ROOT / "outputs" / "python_redshift_marginals.csv",
    )
    parser.add_argument(
        "--individual-dir",
        type=Path,
        default=ROOT / "outputs" / "redshift_marginals",
    )
    return parser.parse_args()


def prepare_redshift_marginals(posterior, spectra=None):
    required = {"spectrum", "zeta", "post_weight"}
    missing = required.difference(posterior.columns)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"posterior is missing required columns: {missing_text}")

    out = posterior.loc[:, ["spectrum", "zeta", "post_weight"]].copy()
    if spectra is not None:
        out = out[out["spectrum"].isin(spectra)]
    out["zeta"] = out["zeta"].astype(float)
    out["post_weight"] = out["post_weight"].astype(float)
    out = (
        out.groupby(["spectrum", "zeta"], as_index=False, sort=True)["post_weight"]
        .sum()
        .sort_values(["spectrum", "zeta"])
        .reset_index(drop=True)
    )

    totals = out.groupby("spectrum")["post_weight"].transform("sum")
    if np.any(totals <= 0.0):
        bad = sorted(out.loc[totals <= 0.0, "spectrum"].unique())
        raise ValueError(f"posterior weights must sum to a positive value for {bad}")
    out["post_weight"] = out["post_weight"] / totals
    return out


def _safe_filename(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("_") or "spectrum"


def _draw_one(ax, curr, title=None):
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.vlines(curr["zeta"], 0.0, curr["post_weight"], color="black", linewidth=1.2)
    ax.set_ylabel("Marginal posterior density")
    if title is not None:
        ax.set_title(title)
    ymax = float(curr["post_weight"].max())
    ax.set_ylim(bottom=-0.004 * max(1.0, ymax), top=max(0.01, ymax * 1.08))
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)


def write_redshift_plots(posterior, output, individual_dir=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    spectra = posterior["spectrum"].drop_duplicates().tolist()
    if not spectra:
        raise ValueError("no spectra available to plot")

    fig, axes = plt.subplots(
        len(spectra),
        1,
        figsize=(7.8, max(3.2, 2.6 * len(spectra))),
        sharex=True,
        squeeze=False,
    )
    for ax, spec_name in zip(axes.ravel(), spectra):
        curr = posterior[posterior["spectrum"] == spec_name].sort_values("zeta")
        _draw_one(ax, curr, title=spec_name)
    axes[-1, 0].set_xlabel("Redshift")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)

    if individual_dir is None:
        return

    individual_dir.mkdir(parents=True, exist_ok=True)
    for spec_name in spectra:
        curr = posterior[posterior["spectrum"] == spec_name].sort_values("zeta")
        fig, ax = plt.subplots(figsize=(7.8, 3.8))
        _draw_one(ax, curr)
        ax.set_xlabel("Redshift")
        fig.tight_layout()
        fig.savefig(individual_dir / f"{_safe_filename(spec_name)}.png", dpi=180)
        plt.close(fig)


def main():
    args = parse_args()
    posterior = pd.read_csv(args.posterior_input)
    marginals = prepare_redshift_marginals(posterior, spectra=args.spectra)
    if marginals.empty:
        raise ValueError("no posterior rows remain after filtering by --spectra")

    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    marginals.to_csv(args.summary_output, index=False)
    write_redshift_plots(marginals, args.output, individual_dir=args.individual_dir)

    print(f"Wrote redshift marginal summary to {args.summary_output}")
    print(f"Wrote combined redshift marginal plot to {args.output}")
    print(f"Wrote individual redshift marginal plots to {args.individual_dir}")


if __name__ == "__main__":
    main()
