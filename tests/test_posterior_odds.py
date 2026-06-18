import math
import unittest
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import meldz


class PosteriorOddsTests(unittest.TestCase):
    def test_posterior_odds_summary_uses_prior_odds_offset(self):
        summary = meldz.posterior_odds_summary(math.log(9.0), prior_prob_alt=0.1)

        self.assertAlmostEqual(summary["prior_prob_alt"], 0.1)
        self.assertAlmostEqual(summary["prior_prob_null"], 0.9)
        self.assertAlmostEqual(summary["log_prior_odds_alt_vs_null"], -math.log(9.0))
        self.assertAlmostEqual(summary["log_BF_detection_threshold"], math.log(9.0))
        self.assertAlmostEqual(summary["log_posterior_odds"], 0.0)
        self.assertAlmostEqual(summary["posterior_prob_alt"], 0.5)
        self.assertAlmostEqual(summary["posterior_prob_null"], 0.5)
        self.assertFalse(summary["detected"])

    def test_posterior_odds_summary_validates_prior_probability(self):
        with self.assertRaisesRegex(ValueError, "prior_prob_alt must be between 0 and 1"):
            meldz.posterior_odds_summary(1.0, prior_prob_alt=0.0)

        with self.assertRaisesRegex(ValueError, "prior_prob_alt must be between 0 and 1"):
            meldz.posterior_odds_summary(1.0, prior_prob_alt=1.0)

    def test_posterior_odds_sensitivity_marks_detection_region(self):
        table = meldz.posterior_odds_sensitivity(
            log_BF=math.log(9.0),
            prior_prob_alt_grid=[0.05, 0.1, 0.2],
        )

        np.testing.assert_allclose(table["prior_prob_alt"], [0.05, 0.1, 0.2])
        np.testing.assert_allclose(
            table["log_BF_detection_threshold"],
            [math.log(19.0), math.log(9.0), math.log(4.0)],
        )
        self.assertEqual(table["detected"].tolist(), [False, False, True])

    def test_plot_posterior_odds_sensitivity_returns_figure(self):
        table = meldz.posterior_odds_sensitivity(
            log_BF=2.5,
            prior_prob_alt_grid=[0.05, 0.1, 0.2],
        )

        fig, ax = meldz.plot_posterior_odds_sensitivity(table, default_prior_prob_alt=0.1)

        self.assertEqual(ax.get_xlabel(), "Prior probability of signal")
        self.assertIn("log BF", ax.get_ylabel())
        fig.clf()


if __name__ == "__main__":
    unittest.main()
