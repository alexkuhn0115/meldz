"""Shared synthetic inputs from the public walkthrough."""

from pathlib import Path

import meldz


EXAMPLE_DIR = Path(__file__).resolve().parents[1] / "examples" / "data"
EXAMPLE_NAMES = ("synthetic_clear", "synthetic_ambiguous", "synthetic_feature")


def load_example_spectrum(name="synthetic_clear"):
    return meldz.read_grizli_spec1d(EXAMPLE_DIR / f"{name}.spec1D.fits", object_id=name)


def example_model_inputs():
    data = load_example_spectrum()
    setup = meldz.build_jwst_setup(data)
    return data.flux.to_numpy(float), setup.hyperparams
