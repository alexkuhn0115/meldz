import unittest

import numpy as np

import meldz
from meldz.model import get_active


class ActiveLineIntensitiesTest(unittest.TestCase):
    def test_expands_fixed_companion_intensities_without_changing_get_active(self):
        hyperparams = meldz.Hyperparams(
            lambdas=np.array([1.0, 1.1, 1.2]),
            err=np.ones(3),
            lab=np.array([1.0, 1.05]),
            lines=["Parent", "Companion"],
            eta_fac=np.array([0.0, 0.5]),
            eta_parent_ind=np.array([0, 1]),
            lab_free_ind=np.array([1]),
            lab_fix_ind=np.array([2]),
            n_bases=1,
            degree=0,
            zmin=0.0,
            zmax=1.0,
            lower=0.0,
            upper=10.0,
            missing_intervals=np.empty((0, 2)),
            a0=1.0,
            b0=1.0,
            a1=1.0,
            b1=1.0,
            a4=1.0,
            b4=1.0,
            a2_vec=np.ones(2),
            b2_vec=np.ones(2),
        )

        table = meldz.active_line_intensities(
            hyperparams,
            zeta=0.0,
            eta_free=np.array([4.0]),
        )

        self.assertEqual(table["line"].tolist(), ["Parent", "Companion"])
        np.testing.assert_allclose(table["intensity"], [4.0, 2.0])
        self.assertEqual(table["intensity_source"].tolist(), ["estimated", "fixed_ratio"])
        self.assertEqual(table["parent_line"].tolist(), ["Parent", "Parent"])
        np.testing.assert_allclose(table["eta_fac"], [0.0, 0.5])

        active = get_active(hyperparams.lambdas, np.array([0.0]), hyperparams)
        self.assertEqual(active["active"].ravel().tolist(), [1, 0])

    def test_rejects_wrong_number_of_free_intensities(self):
        hyperparams = meldz.Hyperparams(
            lambdas=np.array([1.0, 1.1]),
            err=np.ones(2),
            lab=np.array([1.0, 1.5]),
            lines=["A", "B"],
            eta_fac=np.array([0.0, 0.0]),
            eta_parent_ind=np.array([0, 0]),
            lab_free_ind=np.array([1, 2]),
            lab_fix_ind=np.array([]),
            n_bases=1,
            degree=0,
            zmin=0.0,
            zmax=1.0,
            lower=0.0,
            upper=10.0,
            missing_intervals=np.empty((0, 2)),
            a0=1.0,
            b0=1.0,
            a1=1.0,
            b1=1.0,
            a4=1.0,
            b4=1.0,
            a2_vec=np.ones(2),
            b2_vec=np.ones(2),
        )

        with self.assertRaisesRegex(ValueError, "eta_free has length"):
            meldz.active_line_intensities(hyperparams, zeta=0.0, eta_free=np.array([1.0]))


if __name__ == "__main__":
    unittest.main()
