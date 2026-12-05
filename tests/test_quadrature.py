import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import meldz
from meldz.model import estimate_delta_at_zeta, evaluate_param_grid_rows
from meldz.quadrature import validated_quadrature_weights
from meldz.presets import build_jwst_setup


class UniformGaussLegendreRuleTest(unittest.TestCase):
    def test_normalized_rule_integrates_uniform_moments(self):
        nodes, weights = meldz.uniform_gauss_legendre_rule(
            lower=1.0,
            upper=3.0,
            order=5,
        )

        self.assertEqual(nodes.shape, (5,))
        self.assertEqual(weights.shape, (5,))
        self.assertTrue(np.all(np.diff(nodes) > 0.0))
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=14)
        for degree in range(10):
            expected = (3.0 ** (degree + 1) - 1.0 ** (degree + 1)) / (
                (degree + 1) * (3.0 - 1.0)
            )
            actual = float(np.sum(weights * nodes**degree))
            self.assertAlmostEqual(actual, expected, places=12)

    def test_rule_rejects_invalid_arguments(self):
        for keywords in (
            {"lower": 1.0, "upper": 1.0, "order": 5},
            {"lower": 3.0, "upper": 1.0, "order": 5},
            {"lower": 1.0, "upper": 3.0, "order": 0},
            {"lower": np.nan, "upper": 3.0, "order": 5},
        ):
            with self.subTest(keywords=keywords):
                with self.assertRaises(ValueError):
                    meldz.uniform_gauss_legendre_rule(**keywords)


    def test_rule_rejects_noninteger_and_nonfinite_orders(self):
        for order in (2.5, True, np.bool_(True), np.nan, np.inf):
            with self.subTest(order=order):
                with self.assertRaises(ValueError):
                    meldz.uniform_gauss_legendre_rule(lower=1.0, upper=3.0, order=order)


class UniformMidpointRuleTest(unittest.TestCase):
    def test_five_cell_rule_matches_uniform_cell_midpoints(self):
        nodes, weights = meldz.uniform_midpoint_rule(
            lower=1.0,
            upper=3.0,
            cells=5,
        )

        np.testing.assert_allclose(nodes, [1.2, 1.6, 2.0, 2.4, 2.8])
        np.testing.assert_allclose(weights, np.full(5, 0.2))

    def test_rule_rejects_invalid_arguments(self):
        for keywords in (
            {"lower": 1.0, "upper": 1.0, "cells": 5},
            {"lower": 3.0, "upper": 1.0, "cells": 5},
            {"lower": 1.0, "upper": 3.0, "cells": 0},
            {"lower": 1.0, "upper": 3.0, "cells": 2.5},
            {"lower": np.nan, "upper": 3.0, "cells": 5},
        ):
            with self.subTest(keywords=keywords):
                with self.assertRaises(ValueError):
                    meldz.uniform_midpoint_rule(**keywords)

    def test_weight_validation_rejects_invalid_rules(self):
        nodes = np.array([1.0, 2.0])
        for weights in (
            np.array([1.0]),
            np.array([0.0, 1.0]),
            np.array([0.4, 0.4]),
            np.array([np.nan, np.nan]),
        ):
            with self.subTest(weights=weights):
                with self.assertRaises(ValueError):
                    validated_quadrature_weights(nodes, weights)


def toy_setup():
    frames = []
    for name, lower, upper in (
        ("F115W", 1.013, 1.283),
        ("F150W", 1.330, 1.671),
        ("F200W", 1.751, 2.240),
    ):
        wavelength = np.linspace(lower + 0.001, upper - 0.001, 8)
        frames.append(
            pd.DataFrame(
                {
                    "filter": name,
                    "wavelength": wavelength,
                    "flux": np.zeros(8),
                    "err": np.ones(8),
                }
            )
        )
    return build_jwst_setup(
        pd.concat(frames, ignore_index=True),
        zeta_grid=np.array([0.5]),
        delta_grid=np.array([1.0, 2.0]),
    )


class WeightedDeltaIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.setup = toy_setup()
        self.y = np.zeros(self.setup.hyperparams.lambdas.size)

    def test_grid_rows_use_node_specific_delta_weights(self):
        grid = pd.DataFrame(
            {
                "zeta": [0.5, 0.5],
                "delta": [1.0, 2.0],
            }
        )

        with patch(
            "meldz.model.make_alt_context", return_value={"frozen": True}
        ), patch(
            "meldz.model.compute_alt_loge_point",
            return_value={"loge": 0.0},
        ):
            evaluated = evaluate_param_grid_rows(
                self.y,
                self.setup.hyperparams,
                grid,
                null_model={},
                sigma2=0.5,
                zeta_resolution=0.001,
                delta_prior_values=np.array([1.0, 2.0]),
                delta_prior_weights=np.array([0.8, 0.2]),
            )

        np.testing.assert_allclose(
            evaluated["log_prior_delta"],
            np.log([0.8, 0.2]),
        )

    def test_delta_posterior_mean_includes_quadrature_weights(self):
        with patch(
            "meldz.model.compute_alt_loge_point",
            return_value={"loge": 0.0},
        ):
            summary = estimate_delta_at_zeta(
                self.y,
                self.setup.hyperparams,
                zeta=0.5,
                delta_grid=np.array([1.0, 2.0]),
                delta_prior_weights=np.array([0.8, 0.2]),
                null_model={},
                sigma2=0.5,
            )

        np.testing.assert_allclose(summary["delta_weights"], [0.8, 0.2])
        self.assertAlmostEqual(summary["delta_hat"], 1.2)


if __name__ == "__main__":
    unittest.main()
