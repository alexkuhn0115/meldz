import unittest
import inspect
import math
import subprocess
import tempfile
from unittest.mock import patch
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from pandas.errors import EmptyDataError


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from meldz.model import (
    R_MVN_CDF_OPTIONS,
    THREE_SIGMA_CRED_MASS,
    compute_background_posterior,
    compute_alt_loge_point,
    compute_null_model,
    estimate_sigma2,
    fit_linedet_grid,
    get_active,
    get_constraints,
    compute_phi_matrix,
    load_hyperparams_from_fixture,
    make_background_basis,
    hpd_grid_multimodal,
    posterior_predictive_summary,
    sample_posterior_parameters,
    sample_posterior_predictive,
    summarize_param_grid,
)
from validation.r_parity.scripts.run_reproducible_examples import (
    ETA_MOMENT_BACKENDS,
    build_agreement_report,
    grid_from_fixture,
)
from validation.r_parity.scripts.plot_redshift_marginals import (
    prepare_redshift_marginals,
    write_redshift_plots,
)
from validation.r_parity.scripts.benchmark_parallel_grid import build_sample_grid


VALIDATION_FIXTURE_ROOT = ROOT / "validation" / "r_parity" / "fixtures"
FIXTURE_ROOT = VALIDATION_FIXTURE_ROOT
SPEC_NAMES = ["spec_00004", "spec_00033", "spec_02263"]


class StructuralParityTests(unittest.TestCase):
    def test_model_module_imports(self):
        import meldz.model

        self.assertTrue(hasattr(meldz.model, "lab_to_shift"))

    def test_meldz_public_api_exports_fit(self):
        import meldz

        self.assertTrue(hasattr(meldz, "fit"))
        self.assertTrue(callable(meldz.fit))
        self.assertIn("fit", meldz.__all__)

    def test_frozen_parity_fixtures_are_packaged(self):
        for spec_name in SPEC_NAMES:
            with self.subTest(spec=spec_name):
                self.assertTrue((FIXTURE_ROOT / spec_name / "summary.csv").exists())
                self.assertTrue((FIXTURE_ROOT / spec_name / "data.csv").exists())
                self.assertTrue((FIXTURE_ROOT / spec_name / "param_grid.csv").exists())

    def test_validation_fixture_root_is_canonical(self):
        self.assertEqual(FIXTURE_ROOT, VALIDATION_FIXTURE_ROOT)
        self.assertTrue(
            (VALIDATION_FIXTURE_ROOT / "summary_all.csv").exists(),
            "R parity fixtures should live under validation/r_parity/fixtures",
        )

    def test_package_public_api_exports_stable_entry_points(self):
        import meldz

        expected = [
            "Hyperparams",
            "JWSTSetup",
            "PASSAGE_PAR028_FILTER_INTERVALS_UM",
            "R_MVN_CDF_OPTIONS",
            "STRICT_MVN_CDF_OPTIONS",
            "THREE_SIGMA_CRED_MASS",
            "active_line_intensities",
            "compute_alt_loge_point",
            "compute_background_posterior",
            "compute_null_model",
            "build_jwst_setup",
            "build_legacy_jwst_setup",
            "estimate_delta_at_zeta",
            "estimate_eta_at_zeta",
            "estimate_null_sigma2",
            "estimate_sigma2",
            "evaluate_param_grid_rows",
            "fit",
            "fit_and_check",
            "fit_linedet_grid",
            "hpd_grid_multimodal",
            "load_prepared_spectrum",
            "make_alt_context",
            "object_id_from_jwst_dat",
            "observed_intervals_from_filters",
            "plot_eta_activation",
            "plot_fitted_spectrum",
            "plot_mode_corners",
            "plot_posterior_corner",
            "plot_posterior_odds_sensitivity",
            "plot_posterior_predictive",
            "plot_posterior_predictive_diagnostics",
            "plot_redshift_posterior",
            "plot_redshift_eta_summary",
            "plot_spectrum",
            "posterior_odds_sensitivity",
            "posterior_odds_summary",
            "posterior_predictive_check",
            "posterior_predictive_summary",
            "prepare_grizli_spec1d_batch",
            "prepare_jwst_dat_batch",
            "read_jwst_dat",
            "read_grizli_spec1d",
            "read_redshift_table",
            "residual_discrepancies",
            "sample_posterior_parameters",
            "sample_posterior_predictive",
            "summarize_param_grid",
            "summarize_posterior_predictive",
            "truncated_mvn_mean",
        ]
        self.assertEqual(meldz.__all__, expected)
        for name in expected:
            self.assertTrue(hasattr(meldz, name), name)

    def test_active_lines_match_r_fixture(self):
        for spec_name in SPEC_NAMES:
            with self.subTest(spec=spec_name):
                spec_dir = FIXTURE_ROOT / spec_name
                hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
                active_fixture = pd.read_csv(spec_dir / "active_lines.csv")

                for zeta, group in active_fixture.groupby("zeta"):
                    got = get_active(hyperparams.lambdas, np.array([zeta]), hyperparams)
                    np.testing.assert_allclose(
                        got["shift"].ravel(),
                        group["shifted_wavelength"].to_numpy(),
                    )
                    np.testing.assert_array_equal(
                        got["active_star"].ravel(),
                        group["active_star"].to_numpy(int),
                    )
                    np.testing.assert_array_equal(
                        got["active"].ravel(),
                        group["active"].to_numpy(int),
                    )

    def test_constraints_match_r_fixture(self):
        for spec_name in SPEC_NAMES:
            with self.subTest(spec=spec_name):
                spec_dir = FIXTURE_ROOT / spec_name
                hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
                selected_grid = pd.read_csv(spec_dir / "selected_grid.csv")
                constraints_dir = spec_dir / "constraints_csv"

                for row in selected_grid.itertuples(index=False):
                    key = f"zeta_{row.zeta:g}_delta_{row.delta:g}"
                    matrix_path = constraints_dir / f"{key}_matrix.csv"
                    if not matrix_path.exists():
                        continue
                    active = get_active(
                        hyperparams.lambdas,
                        np.array([row.zeta]),
                        hyperparams,
                    )["active"].ravel()
                    active_idx = np.where(active == 1)[0] + 1
                    got_D, got_d = get_constraints(active_idx, hyperparams)
                    expected_D = pd.read_csv(matrix_path).to_numpy(float)
                    expected_d = pd.read_csv(constraints_dir / f"{key}_offset.csv")["d"].to_numpy(float)
                    np.testing.assert_allclose(got_D, expected_D)
                    np.testing.assert_allclose(got_d, expected_d)

    def test_jwst_dat_reader_matches_r_preprocessing_scales(self):
        import meldz

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Par028_00476.specG115pG150pG200_1D.dat"
            path.write_text(
                "wave,flux,error\n"
                "10000,1e-20,2e-20\n"
                "12500,-3e-20,4e-20\n"
            )

            got = meldz.read_jwst_dat(path)

        self.assertEqual(got["object_id"].unique().tolist(), ["00476"])
        np.testing.assert_allclose(got["wavelength"], [1.0, 1.25])
        np.testing.assert_allclose(got["flux"], [1.0, -3.0])
        np.testing.assert_allclose(got["err"], [2.0, 4.0])

    def test_jwst_batch_preparation_merges_redshift_metadata(self):
        import meldz

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Par028_00004.specG115pG150pG200_1D.dat").write_text(
                "wave,flux,error\n10000,1e-20,2e-20\n"
            )
            (root / "Par028_00476.specG115pG150pG200_1D.dat").write_text(
                "wave,flux,error\n11000,3e-20,4e-20\n"
            )
            redshifts = root / "redshifts.dat"
            redshifts.write_text("full_objid,redshift\n4,1.23\n")

            batch = meldz.prepare_jwst_dat_batch(root, redshifts=redshifts)
            out = root / "prepared.csv"
            batch.to_csv(out, index=False)
            one = meldz.load_prepared_spectrum(out, "00004")

        self.assertEqual(batch["object_id"].tolist(), ["00004", "00476"])
        self.assertAlmostEqual(float(one.iloc[0]["redshift"]), 1.23)
        self.assertTrue(np.isnan(batch.loc[batch["object_id"] == "00476", "redshift"]).iloc[0])

    def test_background_basis_matches_r_fixture(self):
        for spec_name in SPEC_NAMES:
            with self.subTest(spec=spec_name):
                spec_dir = FIXTURE_ROOT / spec_name
                hyperparams, expected_bg = load_hyperparams_from_fixture(spec_dir)
                got_bg = make_background_basis(
                    hyperparams.lambdas,
                    hyperparams.n_bases,
                    hyperparams.degree,
                )
                np.testing.assert_allclose(got_bg, expected_bg, rtol=1e-10, atol=1e-10)

    def test_phi_matrices_match_r_fixture(self):
        for spec_name in SPEC_NAMES:
            with self.subTest(spec=spec_name):
                spec_dir = FIXTURE_ROOT / spec_name
                hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
                selected_grid = pd.read_csv(spec_dir / "selected_grid.csv")
                phi_dir = spec_dir / "phi_matrices_csv"

                for row in selected_grid.itertuples(index=False):
                    key = f"zeta_{row.zeta:g}_delta_{row.delta:g}"
                    phi_path = phi_dir / f"{key}.csv"
                    if phi_path.stat().st_size == 0:
                        expected = np.zeros((hyperparams.lambdas.size, 0))
                    else:
                        try:
                            expected = pd.read_csv(phi_path).to_numpy(float)
                        except EmptyDataError:
                            expected = np.zeros((hyperparams.lambdas.size, 0))
                    got = compute_phi_matrix(row.zeta, row.delta, hyperparams)
                    np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-10)

    def test_null_log_evidence_matches_r_fixture(self):
        for spec_name in SPEC_NAMES:
            with self.subTest(spec=spec_name):
                spec_dir = FIXTURE_ROOT / spec_name
                hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
                data = pd.read_csv(spec_dir / "data.csv")
                summary = pd.read_csv(spec_dir / "summary.csv").iloc[0]
                expected = pd.read_csv(spec_dir / "null_summary.csv").iloc[0]
                got = compute_null_model(
                    data["flux"].to_numpy(float),
                    hyperparams,
                    sigma2=float(summary["sigma2"]),
                    cov_case=1,
                )
                self.assertAlmostEqual(
                    got["log_evidence_null"],
                    float(expected["log_evidence_null"]),
                    places=8,
                )

    def test_sigma2_estimate_uses_corrected_multistart_gls_profile(self):
        corrected_sigma2 = {
            "spec_00004": 0.2823667407554442,
            "spec_00033": 0.831449982096346,
            "spec_02263": 1.2365446893223029,
        }
        for spec_name in SPEC_NAMES:
            with self.subTest(spec=spec_name):
                spec_dir = FIXTURE_ROOT / spec_name
                hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
                data = pd.read_csv(spec_dir / "data.csv")
                summary = pd.read_csv(spec_dir / "summary.csv").iloc[0]
                got = estimate_sigma2(
                    data["flux"].to_numpy(float),
                    hyperparams,
                    cov_case=1,
                )
                self.assertAlmostEqual(got, corrected_sigma2[spec_name], places=5)
                self.assertGreater(abs(got - float(summary["sigma2"])), 1.0e-3)

    def test_fit_estimates_sigma2_under_shared_legacy_convention(self):
        spec_dir = FIXTURE_ROOT / "spec_00033"
        hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
        y = pd.read_csv(spec_dir / "data.csv")["flux"].to_numpy(float)
        zeta_grid = pd.read_csv(spec_dir / "mode_grid.csv")["zeta"].drop_duplicates().to_numpy(float)[:3]
        delta_grid = np.array([1.0, 1.5])

        expected_sigma2 = estimate_sigma2(y, hyperparams, cov_case=1)
        default_fit = fit_linedet_grid(
            y,
            hyperparams,
            zeta_grid=zeta_grid,
            delta_grid=delta_grid,
            zeta_resolution=0.001,
            eta_moment_backend="truncnorm-package",
            sigma2_convention="shared_m1",
        )
        explicit_fit = fit_linedet_grid(
            y,
            hyperparams,
            zeta_grid=zeta_grid,
            delta_grid=delta_grid,
            sigma2=expected_sigma2,
            zeta_resolution=0.001,
            eta_moment_backend="truncnorm-package",
        )

        self.assertAlmostEqual(default_fit["sigma2"], expected_sigma2, places=12)
        self.assertEqual(default_fit["sigma2_source"], "estimated")
        self.assertEqual(default_fit["sigma2_convention"], "shared_m1")
        self.assertEqual(explicit_fit["sigma2_source"], "provided")
        self.assertLess(abs(default_fit["log_BF"] - explicit_fit["log_BF"]), 1.0e-3)

    def test_parallel_fit_defaults_to_one_blas_thread_per_worker(self):
        spec_dir = FIXTURE_ROOT / "spec_00004"
        hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
        y = pd.read_csv(spec_dir / "data.csv")["flux"].to_numpy(float)
        zeta_grid = np.array([1.0])
        delta_grid = np.array([1.0])

        def fake_evaluate(*args, **kwargs):
            return pd.DataFrame(
                {
                    "zeta": zeta_grid,
                    "delta": delta_grid,
                    "log_joint": [0.0],
                }
            )

        with patch("meldz.model.evaluate_param_grid_rows", side_effect=fake_evaluate) as mocked:
            fit_linedet_grid(
                y,
                hyperparams,
                zeta_grid=zeta_grid,
                delta_grid=delta_grid,
                sigma2=1.0,
                n_jobs=2,
            )

        self.assertEqual(mocked.call_args.kwargs["blas_threads"], 1)

    def test_parallel_fit_warns_on_explicit_blas_thread_override(self):
        spec_dir = FIXTURE_ROOT / "spec_00004"
        hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
        y = pd.read_csv(spec_dir / "data.csv")["flux"].to_numpy(float)
        zeta_grid = np.array([1.0])
        delta_grid = np.array([1.0])

        def fake_evaluate(*args, **kwargs):
            return pd.DataFrame(
                {
                    "zeta": zeta_grid,
                    "delta": delta_grid,
                    "log_joint": [0.0],
                }
            )

        with patch("meldz.model.evaluate_param_grid_rows", side_effect=fake_evaluate):
            with self.assertWarnsRegex(RuntimeWarning, "BLAS"):
                fit_linedet_grid(
                    y,
                    hyperparams,
                    zeta_grid=zeta_grid,
                    delta_grid=delta_grid,
                    sigma2=1.0,
                    n_jobs=2,
                    blas_threads=2,
                )

    def test_fit_returns_constrained_eta_for_fitted_spectrum(self):
        spec_dir = FIXTURE_ROOT / "spec_00004"
        hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
        y = pd.read_csv(spec_dir / "data.csv")["flux"].to_numpy(float)
        summary = pd.read_csv(spec_dir / "summary.csv").iloc[0]
        mode_grid = pd.read_csv(spec_dir / "mode_grid.csv")

        fit = fit_linedet_grid(
            y,
            hyperparams,
            zeta_grid=mode_grid["zeta"].drop_duplicates().to_numpy(float)[:3],
            delta_grid=np.array([1.0, 1.5, 2.0]),
            sigma2=float(summary["sigma2"]),
            zeta_resolution=0.001,
            eta_moment_backend="truncnorm-package",
        )

        self.assertIn("eta_fit", fit)
        self.assertEqual(fit["eta_fit"].shape, fit["eta_ls"].shape)
        self.assertGreater(np.linalg.norm(fit["eta_fit"] - fit["eta_ls"]), 1.0e-6)

    def test_grid_aggregation_matches_r_fixture(self):
        for spec_name in SPEC_NAMES:
            with self.subTest(spec=spec_name):
                spec_dir = FIXTURE_ROOT / spec_name
                summary = pd.read_csv(spec_dir / "summary.csv").iloc[0]
                expected_post = pd.read_csv(spec_dir / "zeta_posterior.csv")
                got = summarize_param_grid(pd.read_csv(spec_dir / "param_grid.csv"))

                self.assertAlmostEqual(
                    got["log_evidence_alt"],
                    float(summary["log_evidence_alt"]),
                    places=8,
                )
                self.assertAlmostEqual(
                    got["zeta_hat"],
                    float(summary["zeta_hat"]),
                    places=12,
                )
                self.assertAlmostEqual(
                    got["zeta_post_mean"],
                    float(summary["zeta_post_mean"]),
                    places=10,
                )
                np.testing.assert_allclose(
                    got["zeta_posterior"]["zeta"].to_numpy(float),
                    expected_post["zeta"].to_numpy(float),
                    rtol=0.0,
                    atol=1.0e-12,
                )
                np.testing.assert_allclose(
                    got["zeta_posterior"]["post_weight"].to_numpy(float),
                    expected_post["post_weight"].to_numpy(float),
                    rtol=1.0e-10,
                    atol=1.0e-12,
                )

    def test_hpd_set_matches_r_fixture(self):
        for spec_name in SPEC_NAMES:
            with self.subTest(spec=spec_name):
                spec_dir = FIXTURE_ROOT / spec_name
                zeta_posterior = pd.read_csv(spec_dir / "zeta_posterior.csv")
                got = hpd_grid_multimodal(
                    zeta_posterior["zeta"].to_numpy(float),
                    zeta_posterior["post_weight"].to_numpy(float),
                    cred_mass=0.9986501,
                )
                expected = pd.read_csv(spec_dir / "hpd_set.csv")
                np.testing.assert_allclose(
                    got[["grid_lower", "grid_upper", "mass"]].to_numpy(float),
                    expected[["lower", "upper", "mass"]].to_numpy(float),
                    rtol=1.0e-12,
                    atol=1.0e-12,
                )

    def test_fit_default_hpd_mass_uses_two_sided_three_sigma_convention(self):
        expected = math.erf(3.0 / math.sqrt(2.0))

        self.assertAlmostEqual(THREE_SIGMA_CRED_MASS, expected, places=15)
        signature = inspect.signature(fit_linedet_grid)
        self.assertAlmostEqual(
            signature.parameters["cred_mass"].default,
            expected,
            places=15,
        )

    def test_background_posterior_matches_r_fixture(self):
        for spec_name in SPEC_NAMES:
            with self.subTest(spec=spec_name):
                spec_dir = FIXTURE_ROOT / spec_name
                hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
                data = pd.read_csv(spec_dir / "data.csv")
                y = data["flux"].to_numpy(float)
                summary = pd.read_csv(spec_dir / "summary.csv").iloc[0]
                null_model = compute_null_model(
                    y,
                    hyperparams,
                    sigma2=float(summary["sigma2"]),
                    cov_case=1,
                )

                got = compute_background_posterior(hyperparams, null_model)
                expected_param = pd.read_csv(spec_dir / "parameter_summary.csv").iloc[0]
                expected_beta_hat = pd.read_csv(spec_dir / "beta_hat.csv")["beta_hat"].to_numpy(float)
                expected_beta_var = pd.read_csv(spec_dir / "beta_var.csv").to_numpy(float)

                self.assertAlmostEqual(
                    got["alpha_hat"],
                    float(expected_param["alpha_hat"]),
                    places=8,
                )
                self.assertAlmostEqual(
                    got["alpha_var"],
                    float(expected_param["alpha_var"]),
                    places=8,
                )
                np.testing.assert_allclose(got["beta_hat"], expected_beta_hat, rtol=1.0e-8, atol=1.0e-8)
                np.testing.assert_allclose(got["beta_var"], expected_beta_var, rtol=1.0e-8, atol=1.0e-8)

    def test_runner_full_grid_uses_exported_r_grid(self):
        spec_dir = FIXTURE_ROOT / "spec_00004"
        zeta_grid, delta_grid = grid_from_fixture(spec_dir, "full")
        r_grid = pd.read_csv(spec_dir / "param_grid.csv")

        self.assertEqual(len(zeta_grid) * len(delta_grid), len(r_grid))
        np.testing.assert_allclose(
            zeta_grid,
            r_grid["zeta"].drop_duplicates().to_numpy(float),
            rtol=0.0,
            atol=1.0e-12,
        )
        np.testing.assert_allclose(
            delta_grid,
            r_grid["delta"].drop_duplicates().to_numpy(float),
            rtol=0.0,
            atol=1.0e-12,
        )
        self.assertIn("truncnorm-package", ETA_MOMENT_BACKENDS)

    def test_parallel_benchmark_sample_grid_includes_mode_rows(self):
        spec_dir = FIXTURE_ROOT / "spec_00004"
        full_grid = pd.read_csv(spec_dir / "param_grid.csv")
        mode_grid = pd.read_csv(spec_dir / "mode_grid.csv")[["zeta", "delta"]]

        got = build_sample_grid(full_grid, mode_grid, n_sample=20)
        merged = mode_grid.merge(got, on=["zeta", "delta"])

        self.assertEqual(len(merged), len(mode_grid))
        self.assertGreaterEqual(len(got), 20)

    def test_reproducible_example_agreement_report_has_public_columns(self):
        comparison_path = ROOT / "outputs" / "python_full_grid_spec_00004.csv"
        posterior_path = ROOT / "outputs" / "python_full_grid_spec_00004_posterior.csv"
        if not comparison_path.exists() or not posterior_path.exists():
            self.skipTest("requires generated full-grid Python comparison outputs")
        comparison = pd.read_csv(comparison_path)
        posterior = pd.read_csv(posterior_path)

        report = build_agreement_report(comparison, posterior, FIXTURE_ROOT)

        expected_columns = [
            "spectrum",
            "grid",
            "python_log_BF",
            "r_log_BF",
            "log_BF_abs_diff",
            "python_zeta_hat",
            "r_zeta_hat",
            "zeta_hat_abs_diff",
            "python_zeta_post_mean",
            "r_zeta_post_mean",
            "zeta_post_mean_abs_diff",
            "python_delta_hat",
            "r_delta_hat",
            "delta_hat_abs_diff",
            "posterior_l1_diff",
            "posterior_max_abs_diff",
            "runtime_seconds",
            "n_jobs",
            "blas_threads",
            "mvn_cdf_preset",
            "eta_moment_backend",
        ]
        self.assertEqual(report.columns.tolist(), expected_columns)
        self.assertLess(float(report.loc[0, "log_BF_abs_diff"]), 1.0e-3)
        self.assertLess(float(report.loc[0, "posterior_l1_diff"]), 1.0e-3)

    def test_posterior_predictive_sampling_returns_expected_shapes(self):
        from meldz.model import fit_linedet_grid

        spec_dir = FIXTURE_ROOT / "spec_00004"
        hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
        data = pd.read_csv(spec_dir / "data.csv")
        y = data["flux"].to_numpy(float)
        summary = pd.read_csv(spec_dir / "summary.csv").iloc[0]
        mode_grid = pd.read_csv(spec_dir / "mode_grid.csv")
        fit = fit_linedet_grid(
            y,
            hyperparams,
            zeta_grid=mode_grid["zeta"].drop_duplicates().to_numpy(float),
            delta_grid=np.array([1.0, 1.5, 2.0, 2.5, 3.0]),
            sigma2=float(summary["sigma2"]),
            zeta_resolution=0.001,
            cov_case=1,
        )

        draws = sample_posterior_predictive(y, hyperparams, fit, n=8, seed=123)
        self.assertEqual(draws["y_tilde"].shape, (8, y.size))
        self.assertEqual(draws["m"].shape, (8, y.size))
        self.assertEqual(draws["zeta"].shape, (8,))
        pred = posterior_predictive_summary(data, draws)
        self.assertEqual(len(pred), y.size)
        for column in ["wavelength", "flux", "median", "lower", "upper", "segment"]:
            self.assertIn(column, pred.columns)

    def test_posterior_parameter_sampling_returns_grid_and_eta_draws(self):
        spec_dir = FIXTURE_ROOT / "spec_00004"
        hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
        data = pd.read_csv(spec_dir / "data.csv")
        y = data["flux"].to_numpy(float)
        summary = pd.read_csv(spec_dir / "summary.csv").iloc[0]
        mode_grid = pd.read_csv(spec_dir / "mode_grid.csv")
        fit = fit_linedet_grid(
            y,
            hyperparams,
            zeta_grid=mode_grid["zeta"].drop_duplicates().to_numpy(float)[:3],
            delta_grid=np.array([1.0, 1.5]),
            sigma2=float(summary["sigma2"]),
            zeta_resolution=0.001,
            eta_moment_backend="truncnorm-package",
        )

        draws = sample_posterior_parameters(y, hyperparams, fit, n=12, seed=123)
        global_draws = sample_posterior_parameters(
            y,
            hyperparams,
            fit,
            n=12,
            seed=123,
            inactive_value=0.0,
            include_fixed_companions=True,
        )

        self.assertEqual(len(draws), 12)
        self.assertIn("zeta", draws.columns)
        self.assertIn("delta", draws.columns)
        self.assertGreater(len([col for col in draws.columns if col.startswith("eta:")]), 0)
        eta_cols = [col for col in global_draws.columns if col.startswith("eta:")]
        self.assertGreater(len(eta_cols), 0)
        self.assertFalse(global_draws[eta_cols].isna().any().any())
        self.assertIn("eta:OII#2", global_draws.columns)
        np.testing.assert_allclose(global_draws["eta:OII#2"], global_draws["eta:OII"])

    def test_public_plotting_helpers_return_matplotlib_objects(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import meldz

        spec_dir = FIXTURE_ROOT / "spec_00004"
        data = pd.read_csv(spec_dir / "data.csv")
        posterior = pd.DataFrame(
            {
                "zeta": [0.1, 0.2, 0.3],
                "post_weight": [0.2, 0.7, 0.1],
            }
        )
        predictive = pd.DataFrame(
            {
                "wavelength": data["wavelength"].iloc[:5],
                "flux": data["flux"].iloc[:5],
                "median": data["flux"].iloc[:5],
                "lower": data["flux"].iloc[:5] - 1.0,
                "upper": data["flux"].iloc[:5] + 1.0,
                "segment": [0, 0, 0, 0, 0],
            }
        )

        fig1, ax1 = meldz.plot_spectrum(data)
        fig2, ax2 = meldz.plot_redshift_posterior(posterior)
        fig3, ax3 = meldz.plot_posterior_predictive(predictive)

        self.assertGreaterEqual(len(ax1.lines), 3)
        self.assertEqual(ax1.get_xlabel(), "Observed wavelength (um)")
        self.assertEqual(ax1.get_ylabel(), "Flux")
        self.assertGreaterEqual(len(ax2.lines), 1)
        self.assertEqual(ax2.get_xlabel(), "Redshift")
        self.assertGreaterEqual(len(ax3.collections), 2)
        self.assertEqual(ax3.get_xlabel(), "Observed wavelength (um)")
        plt.close(fig1)
        plt.close(fig2)
        plt.close(fig3)

    def test_end_to_end_example_script_has_help(self):
        completed = subprocess.run(
            [
                sys.executable,
                str(ROOT / "validation" / "r_parity" / "scripts" / "fit_and_plot_fixture.py"),
                "--help",
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        self.assertIn("end-to-end MELDz fit", completed.stdout)
        self.assertIn("--grid", completed.stdout)
        self.assertIn("full", completed.stdout)
        self.assertIn("smoke", completed.stdout)

    def test_posterior_predictive_plot_defaults_to_greyscale_with_color_override(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import meldz

        predictive = pd.DataFrame(
            {
                "wavelength": [1.0, 1.1, 1.2],
                "flux": [0.0, 1.0, 0.5],
                "median": [0.1, 0.8, 0.4],
                "lower": [-0.5, 0.2, -0.1],
                "upper": [0.6, 1.4, 1.0],
                "segment": [0, 0, 0],
            }
        )

        fig, ax = meldz.plot_posterior_predictive(predictive)
        self.assertEqual(ax.lines[0].get_color(), "0.15")
        self.assertAlmostEqual(ax.collections[-1].get_alpha(), 0.38)
        self.assertEqual(len(ax.collections[-1].get_edgecolors()), 0)
        plt.close(fig)

        fig, ax = meldz.plot_posterior_predictive(
            predictive,
            interval_color="skyblue",
            median_color="blue",
        )
        self.assertEqual(ax.lines[0].get_color(), "blue")
        plt.close(fig)

    def test_posterior_predictive_plot_can_show_observed_flux_as_steps(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import meldz

        predictive = pd.DataFrame(
            {
                "wavelength": [1.0, 1.1, 1.5, 1.6],
                "flux": [0.0, 1.0, 0.5, 0.8],
                "median": [0.1, 0.8, 0.4, 0.7],
                "lower": [-0.5, 0.2, -0.1, 0.1],
                "upper": [0.6, 1.4, 1.0, 1.2],
                "segment": [0, 0, 1, 1],
            }
        )

        fig, ax = meldz.plot_posterior_predictive(predictive, observed_style="step")

        self.assertEqual(len(ax.collections), 2)
        self.assertGreaterEqual(len(ax.lines), 4)
        self.assertEqual(ax.lines[-1].get_color(), "black")
        plt.close(fig)

    def test_global_posterior_corner_plot_accepts_selected_variables(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import meldz

        draws = pd.DataFrame(
            {
                "zeta": [1.0, 1.1, 3.8, 3.9],
                "delta": [1.0, 1.5, 1.0, 1.5],
                "eta:OII": [0.0, 0.0, 0.04, 0.05],
                "eta:Halpha": [0.10, 0.12, 0.0, 0.0],
            }
        )

        fig, axes = meldz.plot_posterior_corner(
            draws,
            variables=["zeta", "eta:OII", "eta:Halpha"],
        )

        self.assertEqual(axes.shape, (3, 3))
        plt.close(fig)

    def test_global_posterior_corner_omits_delta_by_default(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import meldz

        draws = pd.DataFrame(
            {
                "zeta": [1.0, 1.1, 3.8, 3.9],
                "delta": [1.0, 1.5, 1.0, 1.5],
                "eta:OII": [0.0, 0.0, 0.04, 0.05],
                "eta:Halpha": [0.10, 0.12, 0.0, 0.0],
            }
        )

        fig, axes = meldz.plot_posterior_corner(draws)

        self.assertEqual(axes.shape, (3, 3))
        self.assertNotEqual(axes[-1, 0].get_ylabel(), "delta")
        plt.close(fig)

    def test_eta_activation_plot_accepts_parameter_draws(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import meldz

        draws = pd.DataFrame(
            {
                "zeta": [1.0, 1.1, 3.8, 3.9],
                "eta:OII": [0.0, 0.0, 0.04, 0.05],
                "eta:Halpha": [0.10, 0.12, 0.0, 0.0],
            }
        )

        fig, ax = meldz.plot_eta_activation(draws)

        self.assertEqual(ax.get_xlabel(), "Redshift")
        self.assertEqual(ax.get_ylabel(), "Emission line")
        self.assertEqual(len(ax.get_yticks()), 2)
        plt.close(fig)

    def test_eta_activation_plot_can_group_by_hpd_regions(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import meldz

        draws = pd.DataFrame(
            {
                "zeta": [1.0, 1.01, 3.8, 3.81],
                "eta:OII": [0.0, 0.0, 0.04, 0.05],
                "eta:Halpha": [0.10, 0.12, 0.0, 0.0],
            }
        )
        fit = {
            "hpd_set": pd.DataFrame(
                {
                    "lower": [0.99, 3.79],
                    "upper": [1.02, 3.82],
                    "mass": [0.4, 0.6],
                }
            )
        }

        fig, ax = meldz.plot_eta_activation(draws, fit_result=fit, group_by="hpd")

        self.assertEqual(ax.get_xlabel(), "HPD redshift region")
        self.assertEqual(len(ax.get_xticks()), 2)
        plt.close(fig)

    def test_redshift_eta_summary_plot_aligns_posterior_and_activation_axes(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import meldz

        draws = pd.DataFrame(
            {
                "zeta": [1.0, 1.01, 3.8, 3.81],
                "eta:OII": [0.0, 0.0, 0.04, 0.05],
                "eta:Halpha": [0.10, 0.12, 0.0, 0.0],
            }
        )
        fit = {
            "zeta_posterior": pd.DataFrame(
                {
                    "zeta": [1.0, 1.01, 3.8, 3.81],
                    "post_weight": [0.2, 0.2, 0.3, 0.3],
                }
            ),
            "hpd_set": pd.DataFrame(
                {
                    "lower": [0.99, 3.79],
                    "upper": [1.02, 3.82],
                    "mass": [0.4, 0.6],
                }
            ),
        }

        fig, axes = meldz.plot_redshift_eta_summary(draws, fit)

        self.assertEqual(len(axes), 2)
        self.assertEqual(axes[0].get_ylabel(), "Posterior\ndensity")
        self.assertEqual(axes[1].get_xlabel(), "Redshift")
        self.assertEqual(axes[1].get_ylabel(), "Emission line")
        plt.close(fig)

    def test_redshift_eta_summary_uses_fixed_bubble_size_by_default(self):
        import inspect
        import meldz

        signature = inspect.signature(meldz.plot_redshift_eta_summary)

        self.assertEqual(signature.parameters["size_by"].default, "fixed")

    def test_redshift_eta_summary_supports_log_probability_and_greyscale(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import meldz

        draws = pd.DataFrame(
            {
                "zeta": [1.03, 1.04, 1.09, 1.10, 3.78, 3.79],
                "eta:OII": [0.0, 0.0, 0.03, 0.03, 0.04, 0.05],
                "eta:Halpha": [0.10, 0.12, 0.0, 0.0, 0.0, 0.0],
            }
        )
        fit = {
            "zeta_posterior": pd.DataFrame(
                {
                    "zeta": [1.03, 1.04, 1.09, 1.10, 3.78, 3.79],
                    "post_weight": [0.01, 0.01, 0.02, 0.02, 0.47, 0.47],
                }
            ),
            "hpd_set": pd.DataFrame(
                {
                    "lower": [1.02, 1.08, 3.77],
                    "upper": [1.05, 1.11, 3.80],
                    "mass": [0.02, 0.04, 0.94],
                }
            ),
        }

        fig, axes = meldz.plot_redshift_eta_summary(
            draws,
            fit,
            prob_scale="log",
            cmap="gray_r",
            colorbar_location="right",
        )

        self.assertEqual(axes[0].get_yscale(), "log")
        self.assertEqual(axes[0].get_ylabel(), "Posterior\ndensity")
        self.assertEqual(axes[0].lines[0].get_drawstyle(), "steps-mid")
        self.assertEqual(fig.axes[-1].get_ylabel(), "eta")
        self.assertGreater(len(axes[1].collections), 0)
        self.assertGreater(axes[1].collections[-1].get_linewidths()[0], 0.0)
        self.assertGreaterEqual(fig.axes[-1].get_position().y0, axes[1].get_position().y0)
        fig.canvas.draw()
        tick_labels = [
            label.get_text()
            for label in axes[1].get_xticklabels()
            if label.get_text()
        ]
        self.assertIn("1.030", tick_labels)
        self.assertIn("1.090", tick_labels)
        self.assertIn("3.780", tick_labels)
        self.assertNotIn("1.0", tick_labels)
        close_label = next(label for label in axes[1].get_xticklabels() if label.get_text() == "1.090")
        self.assertEqual(close_label.get_ha(), "right")
        self.assertAlmostEqual(close_label.get_rotation(), 55.0)
        peak_labels = [
            text.get_text()
            for text in axes[1].texts
            if text.get_gid() == "hpd-peak-label"
        ]
        self.assertEqual(peak_labels, [])
        plt.close(fig)

    def test_redshift_eta_summary_marks_hpd_regions_without_draws(self):
        import warnings
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import meldz

        draws = pd.DataFrame(
            {
                "zeta": [1.0, 1.01, 3.8, 3.81],
                "eta:OII": [0.0, 0.0, 0.04, 0.05],
                "eta:Halpha": [0.10, 0.12, 0.0, 0.0],
            }
        )
        fit = {
            "zeta_posterior": pd.DataFrame(
                {
                    "zeta": [1.0, 1.01, 2.0, 3.8, 3.81],
                    "post_weight": [0.01, 0.01, 0.001, 0.4895, 0.4895],
                }
            ),
            "hpd_set": pd.DataFrame(
                {
                    "lower": [0.99, 1.99, 3.79],
                    "upper": [1.02, 2.01, 3.82],
                    "mass": [0.02, 0.001, 0.979],
                }
            ),
        }

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fig, axes = meldz.plot_redshift_eta_summary(draws, fit)

        empty_collections = [
            collection
            for collection in axes[1].collections
            if collection.get_gid() == "unsampled-hpd-region"
        ]
        self.assertEqual(len(empty_collections), 1)
        offsets = empty_collections[0].get_offsets()
        self.assertEqual(len(offsets), 2)
        self.assertTrue(np.allclose(offsets[:, 0], 2.0))
        messages = [str(warning.message) for warning in caught]
        self.assertTrue(any("HPD regions" in message and "no parameter draws" in message for message in messages))
        plt.close(fig)

    def test_mode_corner_plot_returns_mode_specific_figures(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import meldz

        spec_dir = FIXTURE_ROOT / "spec_00004"
        hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
        data = pd.read_csv(spec_dir / "data.csv")
        y = data["flux"].to_numpy(float)
        summary = pd.read_csv(spec_dir / "summary.csv").iloc[0]
        mode_grid = pd.read_csv(spec_dir / "mode_grid.csv")
        fit = fit_linedet_grid(
            y,
            hyperparams,
            zeta_grid=mode_grid["zeta"].drop_duplicates().to_numpy(float)[:3],
            delta_grid=np.array([1.0, 1.5]),
            sigma2=float(summary["sigma2"]),
            zeta_resolution=0.001,
            eta_moment_backend="truncnorm-package",
        )
        draws = meldz.sample_posterior_parameters(y, hyperparams, fit, n=20, seed=321)
        fit["hpd_set"] = pd.DataFrame(
            {
                "lower": [float(draws["zeta"].min()) - 0.001],
                "upper": [float(draws["zeta"].max()) + 0.001],
                "mass": [0.9],
            }
        )

        mode_figs = meldz.plot_mode_corners(draws, fit, n_modes=1, max_eta=2)

        self.assertEqual(len(mode_figs), 1)
        self.assertIn("fig", mode_figs[0])
        self.assertIn("zeta_lower", mode_figs[0])
        self.assertAlmostEqual(mode_figs[0]["mode_mass"], 0.9)
        self.assertGreater(len(mode_figs[0]["fig"].axes), 0)
        plt.close(mode_figs[0]["fig"])

    def test_fitted_spectrum_plot_uses_constrained_fit_and_line_labels(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import meldz

        spec_dir = FIXTURE_ROOT / "spec_00004"
        hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
        data = pd.read_csv(spec_dir / "data.csv")
        y = data["flux"].to_numpy(float)
        summary = pd.read_csv(spec_dir / "summary.csv").iloc[0]
        mode_grid = pd.read_csv(spec_dir / "mode_grid.csv")
        fit = fit_linedet_grid(
            y,
            hyperparams,
            zeta_grid=mode_grid["zeta"].drop_duplicates().to_numpy(float)[:3],
            delta_grid=np.array([1.0, 1.5, 2.0]),
            sigma2=float(summary["sigma2"]),
            zeta_resolution=0.001,
            eta_moment_backend="truncnorm-package",
        )

        fig, ax = meldz.plot_fitted_spectrum(data, fit, hyperparams)

        self.assertGreaterEqual(len(ax.lines), 5)
        self.assertGreater(len(ax.texts), 0)
        self.assertEqual(ax.get_xlabel(), "Observed wavelength (um)")
        self.assertEqual(ax.get_ylabel(), "Flux")
        plt.close(fig)

    def test_fitted_spectrum_plot_hides_error_envelope_by_default(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import meldz

        spec_dir = FIXTURE_ROOT / "spec_00004"
        hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
        data = pd.read_csv(spec_dir / "data.csv")
        y = data["flux"].to_numpy(float)
        summary = pd.read_csv(spec_dir / "summary.csv").iloc[0]
        mode_grid = pd.read_csv(spec_dir / "mode_grid.csv")
        fit = fit_linedet_grid(
            y,
            hyperparams,
            zeta_grid=mode_grid["zeta"].drop_duplicates().to_numpy(float)[:3],
            delta_grid=np.array([1.0, 1.5, 2.0]),
            sigma2=float(summary["sigma2"]),
            zeta_resolution=0.001,
            eta_moment_backend="truncnorm-package",
        )

        fig, ax = meldz.plot_fitted_spectrum(data, fit, hyperparams)
        grey_error_lines = [
            line for line in ax.lines
            if line.get_color() == "0.45" and abs(line.get_linewidth() - 0.9) < 1.0e-12
        ]

        self.assertEqual(grey_error_lines, [])
        plt.close(fig)

    def test_fitted_spectrum_plot_uses_projected_model_basis(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import meldz

        spec_dir = FIXTURE_ROOT / "spec_00004"
        hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
        data = pd.read_csv(spec_dir / "data.csv")
        y = data["flux"].to_numpy(float)
        summary = pd.read_csv(spec_dir / "summary.csv").iloc[0]
        mode_grid = pd.read_csv(spec_dir / "mode_grid.csv")
        fit = fit_linedet_grid(
            y,
            hyperparams,
            zeta_grid=mode_grid["zeta"].drop_duplicates().to_numpy(float)[:3],
            delta_grid=np.array([1.0, 1.5, 2.0]),
            sigma2=float(summary["sigma2"]),
            zeta_resolution=0.001,
            eta_moment_backend="truncnorm-package",
        )

        background = (
            float(fit["alpha_hat"])
            + fit["null_model"]["X_perp"] @ np.asarray(fit["beta_hat"], dtype=float)
        )
        expected_total = background + fit["W"] @ np.asarray(fit["eta_fit"], dtype=float)

        fig, ax = meldz.plot_fitted_spectrum(data, fit, hyperparams)
        blue_lines = [line for line in ax.lines if line.get_color() == "blue"]
        plotted_y = np.concatenate([line.get_ydata() for line in blue_lines])

        self.assertGreater(len(blue_lines), 0)
        self.assertAlmostEqual(float(np.max(plotted_y)), float(np.max(expected_total)), places=8)
        plt.close(fig)

    def test_fitted_spectrum_plot_marks_fixed_line_companions(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import meldz

        spec_dir = FIXTURE_ROOT / "spec_00033"
        hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
        data = pd.read_csv(spec_dir / "data.csv")
        y = data["flux"].to_numpy(float)
        summary = pd.read_csv(spec_dir / "summary.csv").iloc[0]
        mode_grid = pd.read_csv(spec_dir / "mode_grid.csv")
        fit = fit_linedet_grid(
            y,
            hyperparams,
            zeta_grid=mode_grid["zeta"].drop_duplicates().to_numpy(float)[:3],
            delta_grid=np.array([1.0, 1.5]),
            sigma2=float(summary["sigma2"]),
            zeta_resolution=0.001,
            eta_moment_backend="truncnorm-package",
        )

        fig, ax = meldz.plot_fitted_spectrum(data, fit, hyperparams)
        labels = [text.get_text() for text in ax.texts]

        self.assertEqual(labels.count("OIII"), 1)
        plt.close(fig)

    def test_fitted_spectrum_plot_groups_close_line_labels(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import meldz

        spec_dir = FIXTURE_ROOT / "spec_02263"
        hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
        data = pd.read_csv(spec_dir / "data.csv")
        y = data["flux"].to_numpy(float)
        summary = pd.read_csv(spec_dir / "summary.csv").iloc[0]
        mode_grid = pd.read_csv(spec_dir / "mode_grid.csv")
        fit = fit_linedet_grid(
            y,
            hyperparams,
            zeta_grid=mode_grid["zeta"].drop_duplicates().to_numpy(float)[:3],
            delta_grid=np.array([1.0, 1.5]),
            sigma2=float(summary["sigma2"]),
            zeta_resolution=0.001,
            eta_moment_backend="truncnorm-package",
        )

        fig, ax = meldz.plot_fitted_spectrum(data, fit, hyperparams)
        labels = [text.get_text() for text in ax.texts]

        self.assertIn("Halpha/NII", labels)
        self.assertNotIn("Halpha", labels)
        self.assertNotIn("NII", labels)
        plt.close(fig)

    def test_fitted_spectrum_plot_offsets_labels_left_of_full_height_markers(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import meldz

        spec_dir = FIXTURE_ROOT / "spec_00033"
        hyperparams, _bg_basis = load_hyperparams_from_fixture(spec_dir)
        data = pd.read_csv(spec_dir / "data.csv")
        y = data["flux"].to_numpy(float)
        summary = pd.read_csv(spec_dir / "summary.csv").iloc[0]
        mode_grid = pd.read_csv(spec_dir / "mode_grid.csv")
        fit = fit_linedet_grid(
            y,
            hyperparams,
            zeta_grid=mode_grid["zeta"].drop_duplicates().to_numpy(float)[:3],
            delta_grid=np.array([1.0, 1.5]),
            sigma2=float(summary["sigma2"]),
            zeta_resolution=0.001,
            eta_moment_backend="truncnorm-package",
        )

        fig, ax = meldz.plot_fitted_spectrum(data, fit, hyperparams)
        marker_lines = [
            line for line in ax.lines
            if line.get_color() == "#8c4b3f"
        ]

        self.assertGreater(len(marker_lines), 0)
        self.assertTrue(all(float(np.max(line.get_ydata())) == 1.0 for line in marker_lines))
        self.assertTrue(all(text.get_ha() == "right" for text in ax.texts))
        plt.close(fig)

    def test_redshift_marginal_plot_input_matches_r_fixture(self):
        posterior_path = ROOT / "outputs" / "python_full_grid_all_examples_posterior.csv"
        if not posterior_path.exists():
            self.skipTest("requires generated all-example posterior output")
        posterior = pd.read_csv(posterior_path)
        got = prepare_redshift_marginals(posterior)
        curr = got[got["spectrum"] == "spec_00004"].reset_index(drop=True)
        expected = pd.read_csv(FIXTURE_ROOT / "spec_00004" / "zeta_posterior.csv")

        np.testing.assert_allclose(
            curr["zeta"].to_numpy(float),
            expected["zeta"].to_numpy(float),
            rtol=0.0,
            atol=1.0e-12,
        )
        post_abs_diff = np.abs(
            curr["post_weight"].to_numpy(float)
            - expected["post_weight"].to_numpy(float)
        )
        self.assertLess(float(post_abs_diff.max()), 1.0e-5)
        self.assertLess(float(post_abs_diff.sum()), 1.0e-3)
        self.assertAlmostEqual(curr["post_weight"].sum(), 1.0, places=10)

    def test_redshift_marginal_plot_writer_creates_files(self):
        import tempfile

        posterior = pd.DataFrame(
            {
                "spectrum": ["spec_a", "spec_a", "spec_b"],
                "zeta": [0.1, 0.2, 0.1],
                "post_weight": [0.25, 0.75, 1.0],
            }
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "combined.png"
            individual_dir = Path(tmpdir) / "individual"
            write_redshift_plots(posterior, output, individual_dir=individual_dir)
            self.assertTrue(output.exists())
            self.assertGreater(output.stat().st_size, 0)
            self.assertTrue((individual_dir / "spec_a.png").exists())
            self.assertTrue((individual_dir / "spec_b.png").exists())


if __name__ == "__main__":
    unittest.main()
