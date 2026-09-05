import unittest

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

import meldz


class ModelSpecificVarianceTests(unittest.TestCase):
    def test_fitted_spectrum_uses_alternative_background_context(self):
        wavelengths = np.array([1.0, 1.1, 1.2])
        hyperparams = meldz.Hyperparams(
            lambdas=wavelengths,
            err=np.ones(3),
            lab=np.array([0.5]),
            lines=["Line"],
            eta_fac=np.array([0.0]),
            eta_parent_ind=np.array([0]),
            lab_free_ind=np.array([1]),
            lab_fix_ind=np.array([], dtype=int),
            n_bases=1,
            degree=0,
            zmin=0.0,
            zmax=1.0,
            lower=1.0,
            upper=1.2,
            missing_intervals=np.empty((0, 2)),
            a0=0.0,
            b0=1.0,
            a1=0.0,
            b1=1.0,
            a4=1.0,
            b4=1.0,
            a2_vec=np.array([0.1]),
            b2_vec=np.array([0.1]),
            minimum_ratio_constraints=tuple(),
        )
        context = {
            "X_perp": np.ones((3, 1)),
            "M_X_perp": np.eye(3),
            "M_ones": np.eye(3),
        }
        fit = {
            "zeta_hat": 0.0,
            "delta_hat": 1.0,
            "eta_fit": np.array([0.0]),
            "alpha_hat": 1.0,
            "beta_hat": np.array([2.0]),
            "W": np.zeros((3, 1)),
            "alt_model": context,
            "null_model": {**context, "X_perp": np.zeros((3, 1))},
        }
        data = pd.DataFrame({"wavelength": wavelengths, "flux": np.zeros(3)})

        fig, ax = meldz.plot_fitted_spectrum(
            data,
            fit,
            hyperparams,
            show_line_labels=False,
        )

        background = next(line for line in ax.lines if line.get_label() == "_background")
        np.testing.assert_allclose(background.get_ydata(), 3.0)
        matplotlib.pyplot.close(fig)


if __name__ == "__main__":
    unittest.main()
