import unittest

import numpy as np

import meldz
from meldz.model import compute_phi_matrix, get_active, normal_pdf


class ActiveLineIntensitiesTest(unittest.TestCase):
    def make_shared_parent_hyperparams(
        self,
        *,
        lower=0.45,
        upper=0.95,
        missing_intervals=None,
    ):
        if missing_intervals is None:
            missing_intervals = np.empty((0, 2))
        return meldz.Hyperparams(
            lambdas=np.linspace(0.45, 0.95, 101),
            err=np.full(101, 0.1),
            lab=np.array([0.50, 0.90, 0.49, 0.51]),
            lines=["Parent", "Other", "ChildA", "ChildB"],
            eta_fac=np.array([0.0, 0.0, 1.0 / 30.0, 1.0 / 10.0]),
            eta_parent_ind=np.array([0, 0, 1, 1]),
            lab_free_ind=np.array([1, 2]),
            lab_fix_ind=np.array([3, 4]),
            n_bases=4,
            degree=1,
            zmin=0.0,
            zmax=1.0,
            lower=lower,
            upper=upper,
            missing_intervals=np.asarray(missing_intervals, dtype=float),
            a0=0.0,
            b0=1.0,
            a1=0.0,
            b1=1.0,
            a4=1.0,
            b4=1.0,
            a2_vec=np.array([0.3, 0.1, 0.01, 0.03]),
            b2_vec=np.array([0.1, 0.1, 0.01, 0.01]),
            minimum_ratio_constraints=tuple(),
        )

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
            minimum_ratio_constraints=tuple(),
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

    def test_nonadjacent_children_share_the_declared_parent_column(self):
        hp = self.make_shared_parent_hyperparams()
        active = get_active(hp.lambdas, np.array([0.0]), hp)
        self.assertEqual(active["active"].ravel().tolist(), [1, 1, 0, 0])

        delta = 2.0
        width = np.median(np.diff(hp.lambdas)) * delta
        phi = compute_phi_matrix(0.0, delta, hp)
        expected_parent = (
            normal_pdf(hp.lambdas, 0.50, width)
            + normal_pdf(hp.lambdas, 0.49, width) / 30.0
            + normal_pdf(hp.lambdas, 0.51, width) / 10.0
        )
        expected_other = normal_pdf(hp.lambdas, 0.90, width)
        np.testing.assert_allclose(phi[:, 0], expected_parent)
        np.testing.assert_allclose(phi[:, 1], expected_other)

        table = meldz.active_line_intensities(
            hp,
            zeta=0.0,
            eta_free=np.array([3.0, 2.0]),
        ).set_index("line")
        self.assertAlmostEqual(table.loc["ChildA", "intensity"], 0.1)
        self.assertAlmostEqual(table.loc["ChildB", "intensity"], 0.3)
        self.assertEqual(table.loc["ChildA", "parent_line"], "Parent")
        self.assertEqual(table.loc["ChildB", "parent_line"], "Parent")

    def test_exact_children_are_free_when_the_declared_parent_is_unobservable(self):
        cases = [
            ((0.485, 0.505), [1, 0, 0, 0]),
            ((0.495, 0.515), [1, 0, 0, 0]),
            ((0.495, 0.505), [1, 0, 0, 0]),
            ((0.505, 0.515), [0, 0, 0, 1]),
        ]
        for (lower, upper), expected in cases:
            with self.subTest(lower=lower, upper=upper):
                hp = self.make_shared_parent_hyperparams(lower=lower, upper=upper)
                active = get_active(hp.lambdas, np.array([0.0]), hp)
                self.assertEqual(active["active"].ravel().tolist(), expected)

        hp = self.make_shared_parent_hyperparams(
            missing_intervals=np.array([[0.495, 0.505]])
        )
        active = get_active(hp.lambdas, np.array([0.0]), hp)
        self.assertEqual(active["active"].ravel().tolist(), [0, 1, 1, 1])

    def test_posterior_draws_expand_both_nonadjacent_children(self):
        hp = self.make_shared_parent_hyperparams()
        width = np.median(np.diff(hp.lambdas)) * 2.0
        y = 0.3 * normal_pdf(hp.lambdas, 0.50, width)
        fit = meldz.fit(
            y,
            hp,
            np.array([0.0]),
            np.array([2.0]),
            sigma2=0.01,
            zeta_resolution=0.001,
            n_jobs=1,
        )
        draws = meldz.sample_posterior_parameters(
            y,
            hp,
            fit,
            n=8,
            seed=4,
            include_fixed_companions=True,
        )
        np.testing.assert_allclose(
            draws["eta:ChildA"], draws["eta:Parent"] / 30.0
        )
        np.testing.assert_allclose(
            draws["eta:ChildB"], draws["eta:Parent"] / 10.0
        )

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
            minimum_ratio_constraints=tuple(),
        )

        with self.assertRaisesRegex(ValueError, "eta_free has length"):
            meldz.active_line_intensities(hyperparams, zeta=0.0, eta_free=np.array([1.0]))


if __name__ == "__main__":
    unittest.main()
