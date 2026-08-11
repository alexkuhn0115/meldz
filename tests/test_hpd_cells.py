import unittest

import numpy as np

from meldz import hpd_grid_multimodal


class HPDCellTests(unittest.TestCase):
    def test_single_selected_grid_point_has_one_cell_width(self):
        result = hpd_grid_multimodal(
            np.array([0.1, 0.2, 0.3]),
            np.array([0.1, 0.8, 0.1]),
            cred_mass=0.5,
        )

        self.assertEqual(len(result), 1)
        row = result.iloc[0]
        self.assertAlmostEqual(row["grid_lower"], 0.2)
        self.assertAlmostEqual(row["grid_upper"], 0.2)
        self.assertAlmostEqual(row["lower"], 0.15)
        self.assertAlmostEqual(row["upper"], 0.25)
        self.assertAlmostEqual(row["width"], 0.1)
        self.assertEqual(row["n_grid_points"], 1)
        self.assertAlmostEqual(row["mass"], 0.8)

    def test_nonuniform_grid_uses_neighbor_midpoints(self):
        result = hpd_grid_multimodal(
            np.array([0.1, 0.2, 0.5]),
            np.array([0.1, 0.8, 0.1]),
            cred_mass=0.5,
        )

        row = result.iloc[0]
        self.assertAlmostEqual(row["lower"], 0.15)
        self.assertAlmostEqual(row["upper"], 0.35)
        self.assertAlmostEqual(row["width"], 0.2)


if __name__ == "__main__":
    unittest.main()
