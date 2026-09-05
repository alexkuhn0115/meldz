import unittest

import numpy as np

import meldz


def make_hyperparams(**updates):
    values = dict(
        lambdas=np.array([1.0, 1.1]),
        err=np.ones(2),
        lab=np.array([0.5, 0.6]),
        lines=["Parent", "Child"],
        eta_fac=np.array([0.0, 0.5]),
        eta_parent_ind=np.array([0, 1]),
        lab_free_ind=np.array([1]),
        lab_fix_ind=np.array([2]),
        n_bases=1,
        degree=0,
        zmin=0.0,
        zmax=1.0,
        lower=0.0,
        upper=2.0,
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
    values.update(updates)
    return meldz.Hyperparams(**values)


class HyperparamsValidationTests(unittest.TestCase):
    def test_rejects_inconsistent_regional_background_metadata(self):
        with self.assertRaisesRegex(ValueError, "one entry per wavelength"):
            make_hyperparams(
                background_region_labels=np.array(["F115W"]),
                background_bases_by_region=(4,),
                n_bases=4,
                degree=3,
            )

    def test_accepts_nonadjacent_children_with_a_shared_free_parent(self):
        hp = make_hyperparams(
            lab=np.array([0.5, 0.8, 0.49, 0.51]),
            lines=["Parent", "Other", "ChildA", "ChildB"],
            eta_fac=np.array([0.0, 0.0, 1.0 / 30.0, 1.0 / 10.0]),
            eta_parent_ind=np.array([0, 0, 1, 1]),
            lab_free_ind=np.array([1, 2]),
            lab_fix_ind=np.array([3, 4]),
            a2_vec=np.ones(4),
            b2_vec=np.ones(4),
        )

        np.testing.assert_array_equal(hp.eta_parent_ind, [0, 0, 1, 1])

    def test_rejects_line_metadata_with_unequal_lengths(self):
        with self.assertRaisesRegex(ValueError, "same length"):
            make_hyperparams(eta_parent_ind=np.array([0]))

    def test_rejects_free_line_with_nonzero_factor(self):
        with self.assertRaisesRegex(ValueError, "free lines must have zero eta_fac"):
            make_hyperparams(
                eta_fac=np.array([0.25, 0.5]),
                eta_parent_ind=np.array([0, 1]),
            )

    def test_rejects_child_without_positive_finite_factor(self):
        for factor in (0.0, -1.0, np.nan):
            with self.subTest(factor=factor):
                with self.assertRaisesRegex(ValueError, "finite positive eta_fac"):
                    make_hyperparams(eta_fac=np.array([0.0, factor]))

    def test_rejects_parent_outside_line_table(self):
        with self.assertRaisesRegex(ValueError, "valid one-based line index"):
            make_hyperparams(eta_parent_ind=np.array([0, 3]))

    def test_rejects_self_parent(self):
        with self.assertRaisesRegex(ValueError, "cannot be its own parent"):
            make_hyperparams(eta_parent_ind=np.array([0, 2]))

    def test_rejects_constrained_parent(self):
        with self.assertRaisesRegex(ValueError, "parent must be a free line"):
            make_hyperparams(
                lab=np.array([0.5, 0.6, 0.7]),
                lines=["A", "B", "C"],
                eta_fac=np.array([0.0, 0.5, 0.5]),
                eta_parent_ind=np.array([0, 1, 2]),
                lab_free_ind=np.array([1]),
                lab_fix_ind=np.array([2, 3]),
                a2_vec=np.ones(3),
                b2_vec=np.ones(3),
            )

    def test_rejects_parent_cycle(self):
        with self.assertRaisesRegex(ValueError, "cycle|parent must be a free line"):
            make_hyperparams(
                eta_fac=np.array([0.5, 0.5]),
                eta_parent_ind=np.array([2, 1]),
                lab_free_ind=np.array([], dtype=int),
                lab_fix_ind=np.array([1, 2]),
            )

    def test_rejects_inconsistent_free_and_fixed_indices(self):
        with self.assertRaisesRegex(ValueError, "lab_free_ind is inconsistent"):
            make_hyperparams(
                lab_free_ind=np.array([1, 2]),
                lab_fix_ind=np.array([], dtype=int),
            )
        with self.assertRaisesRegex(ValueError, "lab_fix_ind is inconsistent"):
            make_hyperparams(lab_fix_ind=np.array([1]))


if __name__ == "__main__":
    unittest.main()
