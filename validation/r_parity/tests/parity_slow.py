import inspect
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from meldz.model import (
    compute_null_model,
    compute_alt_loge_point,
    make_alt_context,
    estimate_delta_at_zeta,
    estimate_eta_at_zeta,
    evaluate_param_grid_rows,
    fit_linedet_grid,
    load_hyperparams_from_fixture,
)
from validation.r_parity.scripts.run_reproducible_examples import write_posterior_plot


FIXTURE_ROOT = ROOT / "validation" / "r_parity" / "fixtures"
SPEC_NAMES = ["spec_00004", "spec_00033", "spec_02263"]
DELTA_GRID = np.array([1.0, 1.5, 2.0, 2.5, 3.0])


def rpy2_tmvtnorm_unavailable_reason():
    try:
        import rpy2.robjects  # noqa: F401
        from rpy2.robjects.packages import importr

        importr("tmvtnorm")
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


class SlowParityTests(unittest.TestCase):
    def test_alt_selected_point_loge_matches_r_fixture(self):
        for spec_name in SPEC_NAMES:
            with self.subTest(spec=spec_name):
                spec_dir = FIXTURE_ROOT / spec_name
                hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
                data = pd.read_csv(spec_dir / "data.csv")
                y = data["flux"].to_numpy(float)
                summary = pd.read_csv(spec_dir / "summary.csv").iloc[0]
                sigma2 = float(summary["sigma2"])
                null_model = compute_null_model(y, hyperparams, sigma2=sigma2, cov_case=1)
                alt_summary = pd.read_csv(spec_dir / "alt_points_summary.csv")
                finite = alt_summary[np.isfinite(alt_summary["loge"])]
                for row in finite.itertuples(index=False):
                    got = compute_alt_loge_point(
                        y,
                        hyperparams,
                        zeta=float(row.zeta),
                        delta=float(row.delta),
                        null_model=null_model,
                        sigma2=sigma2,
                    )
                    self.assertLess(abs(got["loge"] - float(row.loge)), 1.0e-3)

    def test_alt_mode_point_loge_matches_r_fixture(self):
        for spec_name in SPEC_NAMES:
            with self.subTest(spec=spec_name):
                spec_dir = FIXTURE_ROOT / spec_name
                hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
                data = pd.read_csv(spec_dir / "data.csv")
                y = data["flux"].to_numpy(float)
                summary = pd.read_csv(spec_dir / "summary.csv").iloc[0]
                sigma2 = float(summary["sigma2"])
                null_model = compute_null_model(y, hyperparams, sigma2=sigma2, cov_case=1)
                alt_summary = pd.read_csv(spec_dir / "mode_alt_points_summary.csv")
                finite = alt_summary[np.isfinite(alt_summary["loge"])]
                for row in finite.itertuples(index=False):
                    got = compute_alt_loge_point(
                        y,
                        hyperparams,
                        zeta=float(row.zeta),
                        delta=float(row.delta),
                        null_model=null_model,
                        sigma2=sigma2,
                    )
                    self.assertLess(abs(got["loge"] - float(row.loge)), 1.0e-3)

    def test_alt_context_matches_point_evaluation_with_r_like_cdf_defaults(self):
        spec_dir = FIXTURE_ROOT / "spec_00004"
        hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
        data = pd.read_csv(spec_dir / "data.csv")
        y = data["flux"].to_numpy(float)
        summary = pd.read_csv(spec_dir / "summary.csv").iloc[0]
        sigma2 = float(summary["sigma2"])
        null_model = compute_null_model(y, hyperparams, sigma2=sigma2, cov_case=1)
        alt_context = make_alt_context(y, hyperparams, null_model, sigma2=sigma2)
        mode_grid = pd.read_csv(spec_dir / "mode_grid.csv")
        row = mode_grid[np.isfinite(mode_grid["log_joint"])].iloc[0]

        direct = compute_alt_loge_point(
            y,
            hyperparams,
            zeta=float(row["zeta"]),
            delta=float(row["delta"]),
            null_model=null_model,
            sigma2=sigma2,
            mvn_cdf_options={"maxpts": 25000, "abseps": 1.0e-3, "releps": 0.0},
        )
        optimized = compute_alt_loge_point(
            y,
            hyperparams,
            zeta=float(row["zeta"]),
            delta=float(row["delta"]),
            null_model=null_model,
            sigma2=sigma2,
            alt_context=alt_context,
            mvn_cdf_options={"maxpts": 25000, "abseps": 1.0e-3, "releps": 0.0},
        )

        self.assertAlmostEqual(optimized["loge"], direct["loge"], places=10)
        np.testing.assert_allclose(optimized["W"], direct["W"], rtol=0.0, atol=1.0e-12)

    def test_delta_hat_matches_r_fixture_at_zeta_hat(self):
        for spec_name in SPEC_NAMES:
            with self.subTest(spec=spec_name):
                spec_dir = FIXTURE_ROOT / spec_name
                hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
                data = pd.read_csv(spec_dir / "data.csv")
                y = data["flux"].to_numpy(float)
                summary = pd.read_csv(spec_dir / "summary.csv").iloc[0]
                sigma2 = float(summary["sigma2"])
                null_model = compute_null_model(y, hyperparams, sigma2=sigma2, cov_case=1)

                got = estimate_delta_at_zeta(
                    y,
                    hyperparams,
                    zeta=float(summary["zeta_hat"]),
                    delta_grid=DELTA_GRID,
                    null_model=null_model,
                    sigma2=sigma2,
                )

                self.assertLess(abs(got["delta_hat"] - float(summary["delta_hat"])), 1.0e-3)
                self.assertAlmostEqual(got["delta_weights"].sum(), 1.0, places=12)

    def test_fit_grid_recomputed_w_and_eta_ls_match_r_fixture(self):
        for spec_name in SPEC_NAMES:
            with self.subTest(spec=spec_name):
                spec_dir = FIXTURE_ROOT / spec_name
                hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
                data = pd.read_csv(spec_dir / "data.csv")
                y = data["flux"].to_numpy(float)
                summary = pd.read_csv(spec_dir / "summary.csv").iloc[0]
                mode_grid = pd.read_csv(spec_dir / "mode_grid.csv")
                null_model = compute_null_model(
                    y,
                    hyperparams,
                    sigma2=float(summary["sigma2"]),
                    cov_case=1,
                )

                got = fit_linedet_grid(
                    y,
                    hyperparams,
                    zeta_grid=mode_grid["zeta"].drop_duplicates().to_numpy(float),
                    delta_grid=DELTA_GRID,
                    sigma2=float(summary["sigma2"]),
                    zeta_resolution=0.001,
                    cov_case=1,
                )
                expected_eta_ls = pd.read_csv(spec_dir / "eta_ls.csv")["eta_ls"].to_numpy(float)
                expected_eta_hat = pd.read_csv(spec_dir / "eta_hat.csv")["eta_hat"].to_numpy(float)
                expected_W = pd.read_csv(spec_dir / "fit_W.csv").to_numpy(float)
                expected_fit_point = compute_alt_loge_point(
                    y,
                    hyperparams,
                    zeta=float(summary["zeta_hat"]),
                    delta=float(summary["delta_hat"]),
                    null_model=null_model,
                    sigma2=float(summary["sigma2"]),
                )

                np.testing.assert_allclose(got["eta_ls"], expected_eta_ls, rtol=1.0e-6, atol=1.0e-6)
                np.testing.assert_allclose(got["eta_hat"], expected_eta_hat, rtol=1.0e-3, atol=1.0e-3)
                np.testing.assert_allclose(
                    expected_fit_point["W"],
                    expected_W,
                    rtol=1.0e-6,
                    atol=5.0e-4,
                )

    def test_eta_hat_matches_r_fixture_at_zeta_hat(self):
        for spec_name in SPEC_NAMES:
            with self.subTest(spec=spec_name):
                spec_dir = FIXTURE_ROOT / spec_name
                hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
                data = pd.read_csv(spec_dir / "data.csv")
                y = data["flux"].to_numpy(float)
                summary = pd.read_csv(spec_dir / "summary.csv").iloc[0]
                sigma2 = float(summary["sigma2"])
                null_model = compute_null_model(y, hyperparams, sigma2=sigma2, cov_case=1)

                got = estimate_eta_at_zeta(
                    y,
                    hyperparams,
                    zeta=float(summary["zeta_hat"]),
                    delta_grid=DELTA_GRID,
                    null_model=null_model,
                    sigma2=sigma2,
                    eta_moment_backend="finite-difference",
                )
                expected_eta_hat = pd.read_csv(spec_dir / "eta_hat.csv")["eta_hat"].to_numpy(float)
                expected_by_delta = pd.read_csv(spec_dir / "eta_means_by_delta.csv")

                np.testing.assert_allclose(got["eta_hat"], expected_eta_hat, rtol=1.0e-3, atol=1.0e-3)
                self.assertEqual(got["eta_moment_backend"], "finite-difference")
                for delta, group in expected_by_delta.groupby("delta"):
                    eta_mean = got["eta_means_by_delta"][float(delta)]
                    np.testing.assert_allclose(
                        eta_mean,
                        group.sort_values("eta_index")["eta_mean"].to_numpy(float),
                        rtol=1.0e-3,
                        atol=1.0e-3,
                    )

    def test_eta_moment_backend_selection_is_explicit(self):
        spec_dir = FIXTURE_ROOT / "spec_00004"
        hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
        data = pd.read_csv(spec_dir / "data.csv")
        y = data["flux"].to_numpy(float)
        summary = pd.read_csv(spec_dir / "summary.csv").iloc[0]
        sigma2 = float(summary["sigma2"])
        null_model = compute_null_model(y, hyperparams, sigma2=sigma2, cov_case=1)

        finite = estimate_eta_at_zeta(
            y,
            hyperparams,
            zeta=float(summary["zeta_hat"]),
            delta_grid=np.array([1.0]),
            null_model=null_model,
            sigma2=sigma2,
            eta_moment_backend="finite-difference",
        )
        self.assertEqual(finite["eta_moment_backend"], "finite-difference")

        try:
            r_backend = estimate_eta_at_zeta(
                y,
                hyperparams,
                zeta=float(summary["zeta_hat"]),
                delta_grid=np.array([1.0]),
                null_model=null_model,
                sigma2=sigma2,
                eta_moment_backend="rpy2-tmvtnorm",
            )
        except RuntimeError as exc:
            self.assertIn("rpy2-tmvtnorm", str(exc))
        else:
            self.assertEqual(r_backend["eta_moment_backend"], "rpy2-tmvtnorm")

    def test_eta_moment_auto_prefers_truncnorm_package(self):
        spec_dir = FIXTURE_ROOT / "spec_00004"
        hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
        data = pd.read_csv(spec_dir / "data.csv")
        y = data["flux"].to_numpy(float)
        summary = pd.read_csv(spec_dir / "summary.csv").iloc[0]
        sigma2 = float(summary["sigma2"])
        null_model = compute_null_model(y, hyperparams, sigma2=sigma2, cov_case=1)

        got = estimate_eta_at_zeta(
            y,
            hyperparams,
            zeta=float(summary["zeta_hat"]),
            delta_grid=np.array([1.0]),
            null_model=null_model,
            sigma2=sigma2,
            eta_moment_backend="auto",
        )
        self.assertEqual(got["eta_moment_backend"], "truncnorm-package")

    def test_rpy2_tmvtnorm_eta_matches_r_fixture_when_available(self):
        reason = rpy2_tmvtnorm_unavailable_reason()
        if reason is not None:
            self.skipTest(f"rpy2-tmvtnorm unavailable: {reason}")

        for spec_name in SPEC_NAMES:
            with self.subTest(spec=spec_name):
                spec_dir = FIXTURE_ROOT / spec_name
                hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
                data = pd.read_csv(spec_dir / "data.csv")
                y = data["flux"].to_numpy(float)
                summary = pd.read_csv(spec_dir / "summary.csv").iloc[0]
                sigma2 = float(summary["sigma2"])
                null_model = compute_null_model(y, hyperparams, sigma2=sigma2, cov_case=1)

                got = estimate_eta_at_zeta(
                    y,
                    hyperparams,
                    zeta=float(summary["zeta_hat"]),
                    delta_grid=DELTA_GRID,
                    null_model=null_model,
                    sigma2=sigma2,
                    eta_moment_backend="rpy2-tmvtnorm",
                )
                expected_eta_hat = pd.read_csv(spec_dir / "eta_hat.csv")["eta_hat"].to_numpy(float)
                expected_by_delta = pd.read_csv(spec_dir / "eta_means_by_delta.csv")

                self.assertEqual(got["eta_moment_backend"], "rpy2-tmvtnorm")
                np.testing.assert_allclose(got["eta_hat"], expected_eta_hat, rtol=5.0e-5, atol=5.0e-5)
                for delta, group in expected_by_delta.groupby("delta"):
                    eta_mean = got["eta_means_by_delta"][float(delta)]
                    np.testing.assert_allclose(
                        eta_mean,
                        group.sort_values("eta_index")["eta_mean"].to_numpy(float),
                        rtol=5.0e-5,
                        atol=5.0e-5,
                    )

    def test_analytic_gradient_eta_matches_r_fixture(self):
        for spec_name in SPEC_NAMES:
            with self.subTest(spec=spec_name):
                spec_dir = FIXTURE_ROOT / spec_name
                hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
                data = pd.read_csv(spec_dir / "data.csv")
                y = data["flux"].to_numpy(float)
                summary = pd.read_csv(spec_dir / "summary.csv").iloc[0]
                sigma2 = float(summary["sigma2"])
                null_model = compute_null_model(y, hyperparams, sigma2=sigma2, cov_case=1)

                got = estimate_eta_at_zeta(
                    y,
                    hyperparams,
                    zeta=float(summary["zeta_hat"]),
                    delta_grid=DELTA_GRID,
                    null_model=null_model,
                    sigma2=sigma2,
                    eta_moment_backend="analytic-gradient",
                )
                expected_eta_hat = pd.read_csv(spec_dir / "eta_hat.csv")["eta_hat"].to_numpy(float)
                expected_by_delta = pd.read_csv(spec_dir / "eta_means_by_delta.csv")

                self.assertEqual(got["eta_moment_backend"], "analytic-gradient")
                np.testing.assert_allclose(got["eta_hat"], expected_eta_hat, rtol=5.0e-5, atol=5.0e-5)
                for delta, group in expected_by_delta.groupby("delta"):
                    eta_mean = got["eta_means_by_delta"][float(delta)]
                    np.testing.assert_allclose(
                        eta_mean,
                        group.sort_values("eta_index")["eta_mean"].to_numpy(float),
                        rtol=5.0e-5,
                        atol=5.0e-5,
                    )

    def test_truncnorm_package_eta_matches_r_fixture(self):
        for spec_name in SPEC_NAMES:
            with self.subTest(spec=spec_name):
                spec_dir = FIXTURE_ROOT / spec_name
                hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
                data = pd.read_csv(spec_dir / "data.csv")
                y = data["flux"].to_numpy(float)
                summary = pd.read_csv(spec_dir / "summary.csv").iloc[0]
                sigma2 = float(summary["sigma2"])
                null_model = compute_null_model(y, hyperparams, sigma2=sigma2, cov_case=1)

                got = estimate_eta_at_zeta(
                    y,
                    hyperparams,
                    zeta=float(summary["zeta_hat"]),
                    delta_grid=DELTA_GRID,
                    null_model=null_model,
                    sigma2=sigma2,
                    eta_moment_backend="truncnorm-package",
                )
                expected_eta_hat = pd.read_csv(spec_dir / "eta_hat.csv")["eta_hat"].to_numpy(float)
                expected_by_delta = pd.read_csv(spec_dir / "eta_means_by_delta.csv")

                self.assertEqual(got["eta_moment_backend"], "truncnorm-package")
                np.testing.assert_allclose(got["eta_hat"], expected_eta_hat, rtol=5.0e-5, atol=5.0e-5)
                for delta, group in expected_by_delta.groupby("delta"):
                    eta_mean = got["eta_means_by_delta"][float(delta)]
                    np.testing.assert_allclose(
                        eta_mean,
                        group.sort_values("eta_index")["eta_mean"].to_numpy(float),
                        rtol=5.0e-5,
                        atol=5.0e-5,
                    )

    def test_python_grid_rows_match_r_mode_grid_log_joint(self):
        for spec_name in SPEC_NAMES:
            with self.subTest(spec=spec_name):
                spec_dir = FIXTURE_ROOT / spec_name
                hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
                data = pd.read_csv(spec_dir / "data.csv")
                y = data["flux"].to_numpy(float)
                summary = pd.read_csv(spec_dir / "summary.csv").iloc[0]
                sigma2 = float(summary["sigma2"])
                null_model = compute_null_model(y, hyperparams, sigma2=sigma2, cov_case=1)
                mode_grid = pd.read_csv(spec_dir / "mode_grid.csv")

                got = evaluate_param_grid_rows(
                    y,
                    hyperparams,
                    mode_grid[["zeta", "delta"]],
                    null_model=null_model,
                    sigma2=sigma2,
                    zeta_resolution=0.001,
                    delta_prior_values=DELTA_GRID,
                    mvn_cdf_options={"maxpts": 25000, "abseps": 1.0e-3, "releps": 0.0},
                )

                np.testing.assert_allclose(
                    got["loge"].to_numpy(float),
                    mode_grid["log_joint"].to_numpy(float)
                    - got["log_prior_zeta"].to_numpy(float)
                    - got["log_prior_delta"].to_numpy(float)
                    - np.log(0.001),
                    rtol=0.0,
                    atol=1.0e-3,
                )
                np.testing.assert_allclose(
                    got["log_joint"].to_numpy(float),
                    mode_grid["log_joint"].to_numpy(float),
                    rtol=0.0,
                    atol=1.0e-3,
                )

    def test_parallel_grid_rows_match_serial_mode_grid(self):
        spec_dir = FIXTURE_ROOT / "spec_00004"
        hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
        data = pd.read_csv(spec_dir / "data.csv")
        y = data["flux"].to_numpy(float)
        summary = pd.read_csv(spec_dir / "summary.csv").iloc[0]
        sigma2 = float(summary["sigma2"])
        null_model = compute_null_model(y, hyperparams, sigma2=sigma2, cov_case=1)
        mode_grid = pd.read_csv(spec_dir / "mode_grid.csv")[["zeta", "delta"]]

        serial = evaluate_param_grid_rows(
            y,
            hyperparams,
            mode_grid,
            null_model=null_model,
            sigma2=sigma2,
            zeta_resolution=0.001,
            delta_prior_values=DELTA_GRID,
            n_jobs=1,
        )
        parallel = evaluate_param_grid_rows(
            y,
            hyperparams,
            mode_grid,
            null_model=null_model,
            sigma2=sigma2,
            zeta_resolution=0.001,
            delta_prior_values=DELTA_GRID,
            n_jobs=2,
            chunk_size=3,
        )

        pd.testing.assert_frame_equal(parallel, serial)

    def test_python_grid_fit_matches_r_mode_grid_subset(self):
        for spec_name in SPEC_NAMES:
            with self.subTest(spec=spec_name):
                spec_dir = FIXTURE_ROOT / spec_name
                hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
                data = pd.read_csv(spec_dir / "data.csv")
                y = data["flux"].to_numpy(float)
                summary = pd.read_csv(spec_dir / "summary.csv").iloc[0]
                mode_grid = pd.read_csv(spec_dir / "mode_grid.csv")

                got = fit_linedet_grid(
                    y,
                    hyperparams,
                    zeta_grid=mode_grid["zeta"].drop_duplicates().to_numpy(float),
                    delta_grid=DELTA_GRID,
                    sigma2=float(summary["sigma2"]),
                    zeta_resolution=0.001,
                    cov_case=1,
                )

                expected_grid = mode_grid.merge(
                    got["param_grid"][["zeta", "delta", "log_joint"]],
                    on=["zeta", "delta"],
                    suffixes=("_r", "_py"),
                )
                np.testing.assert_allclose(
                    expected_grid["log_joint_py"].to_numpy(float),
                    expected_grid["log_joint_r"].to_numpy(float),
                    rtol=0.0,
                    atol=1.0e-3,
                )
                self.assertAlmostEqual(
                    got["log_BF"],
                    got["log_evidence_alt"] - got["log_evidence_null"],
                    places=12,
                )
                self.assertAlmostEqual(got["zeta_posterior"]["post_weight"].sum(), 1.0, places=12)
                self.assertIn("delta_hat", got)

    def test_reproducible_example_runner_writes_comparison_csv(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "comparison.csv"
            posterior_path = Path(tmpdir) / "posterior.csv"
            plot_path = Path(tmpdir) / "posterior.png"
            agreement_path = Path(tmpdir) / "agreement.csv"
            completed = subprocess.run(
                [
                    sys.executable,
                    str(
                        ROOT
                        / "validation"
                        / "r_parity"
                        / "scripts"
                        / "run_reproducible_examples.py"
                    ),
                    "--spectra",
                    "spec_02263",
                    "--grid",
                    "mode",
                    "--eta-moment-backend",
                    "finite-difference",
                    "--n-jobs",
                    "2",
                    "--output",
                    str(output_path),
                    "--posterior-output",
                    str(posterior_path),
                    "--posterior-plot",
                    str(plot_path),
                    "--agreement-output",
                    str(agreement_path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            self.assertIn("spec_02263", completed.stdout)
            got = pd.read_csv(output_path)
            self.assertEqual(got["spectrum"].tolist(), ["spec_02263"])
            self.assertEqual(got["n_jobs"].tolist(), [2])
            self.assertEqual(got["blas_threads"].tolist(), [1])
            self.assertEqual(got["mvn_cdf_preset"].tolist(), ["r-default"])
            for column in [
                "python_log_BF",
                "python_log_evidence_alt",
                "python_zeta_hat",
                "r_log_BF",
                "n_grid_rows",
                "max_mode_finite_log_joint_abs_diff",
                "mode_finite_overlap_rows",
                "mode_python_finite_r_nonfinite_rows",
            ]:
                self.assertIn(column, got.columns)
            posterior = pd.read_csv(posterior_path)
            self.assertIn("post_weight", posterior.columns)
            agreement = pd.read_csv(agreement_path)
            self.assertIn("posterior_l1_diff", agreement.columns)
            self.assertIn("log_BF_abs_diff", agreement.columns)
            self.assertTrue(plot_path.exists())
            self.assertGreater(plot_path.stat().st_size, 0)

    def test_reproducible_example_posterior_plot_is_discrete(self):
        source = inspect.getsource(write_posterior_plot)
        self.assertNotIn(".plot(", source)
        self.assertIn(".vlines(", source)
        self.assertIn(".scatter(", source)


if __name__ == "__main__":
    unittest.main()
