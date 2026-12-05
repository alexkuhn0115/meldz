from fixture_helpers import build_legacy_jwst_setup

from dataclasses import replace
import unittest

import numpy as np
import pandas as pd

import meldz
from meldz.model import get_constraints


class LineConstraintTests(unittest.TestCase):
    def setUp(self):
        data = pd.DataFrame(
            {
                "wavelength": [1.0, 1.1, 1.2],
                "flux": [0.0, 1.0, 0.0],
                "err": [0.2, 0.2, 0.2],
            }
        )
        self.hyperparams = build_legacy_jwst_setup(data).hyperparams

    def _subset(self, indices):
        hp = self.hyperparams
        indices = np.asarray(indices, dtype=int)
        eta_fac = hp.eta_fac[indices]
        old_to_new = {
            int(old_index): new_index + 1
            for new_index, old_index in enumerate(indices)
        }
        eta_parent_ind = np.zeros(len(indices), dtype=int)
        for new_index, old_index in enumerate(indices):
            old_parent = int(hp.eta_parent_ind[old_index])
            if old_parent != 0 and old_parent - 1 in old_to_new:
                eta_parent_ind[new_index] = old_to_new[old_parent - 1]
            else:
                eta_fac[new_index] = 0.0
        return replace(
            hp,
            lab=hp.lab[indices],
            lines=[hp.lines[index] for index in indices],
            eta_fac=eta_fac,
            eta_parent_ind=eta_parent_ind,
            lab_free_ind=np.where(eta_parent_ind == 0)[0] + 1,
            lab_fix_ind=np.where(eta_parent_ind != 0)[0] + 1,
            a2_vec=hp.a2_vec[indices],
            b2_vec=hp.b2_vec[indices],
        )

    def assertHasRow(self, matrix, expected):
        self.assertTrue(
            any(np.allclose(row, expected) for row in matrix),
            msg=f"expected row {expected} in\n{matrix}",
        )

    def test_full_catalog_balmer_constraints_use_physical_lines(self):
        active_idx = np.array([3, 4, 7])
        D, d = get_constraints(active_idx, self.hyperparams)

        self.assertHasRow(D, [-2.173913, 1.0, 0.0])
        self.assertHasRow(D, [0.0, -2.86, 1.0])
        self.assertEqual(D.shape, (3, 3))
        np.testing.assert_array_equal(d, np.zeros(3))

    def test_passage_subset_retains_only_hbeta_halpha_constraint(self):
        # OII doublet, Hbeta, OIII doublet, Halpha, SIII doublet, PaBeta.
        hp = self._subset([0, 1, 3, 4, 5, 6, 10, 11, 12])
        active_idx = np.arange(1, len(hp.lab) + 1)
        D, d = get_constraints(active_idx, hp)

        hbeta = hp.lines.index("Hbeta")
        halpha = hp.lines.index("Halpha")
        expected = np.zeros(len(active_idx))
        expected[hbeta] = -2.86
        expected[halpha] = 1.0
        self.assertHasRow(D, expected)
        self.assertEqual(D.shape, (len(active_idx), len(active_idx)))
        self.assertFalse(np.any(np.isclose(D, -2.173913)))
        np.testing.assert_array_equal(d, np.zeros(len(active_idx)))

    def test_reordering_does_not_change_physical_constraint_targets(self):
        hp = self._subset([6, 2, 3])  # Halpha, Hgamma, Hbeta
        D, _ = get_constraints(np.array([1, 2, 3]), hp)

        self.assertHasRow(D, [0.0, -2.173913, 1.0])
        self.assertHasRow(D, [1.0, 0.0, -2.86])
        self.assertEqual(D.shape, (3, 3))

    def test_revision_setup_uses_conservative_balmer_bounds(self):
        data = pd.DataFrame(
            {
                "wavelength": [1.0, 1.1, 1.2],
                "flux": [0.0, 1.0, 0.0],
                "err": [0.2, 0.2, 0.2],
            }
        )
        hp = meldz.build_jwst_setup(
            data,
            observed_intervals=[(1.0, 1.2)],
        ).hyperparams
        indices = np.array(
            [hp.lines.index("Hgamma"), hp.lines.index("Hbeta"), hp.lines.index("Halpha")]
        )
        active_idx = indices + 1
        D, _ = get_constraints(active_idx, hp)

        self.assertHasRow(D, [-2.10, 1.0, 0.0])
        self.assertHasRow(D, [0.0, -2.75, 1.0])

if __name__ == "__main__":
    unittest.main()
