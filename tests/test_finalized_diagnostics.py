import unittest
from dataclasses import replace
import numpy as np
import meldz
from meldz import model
from test_finalized_defaults import spectrum

class FinalizedDiagnosticsTests(unittest.TestCase):
    def test_cell_averages_are_gaussian_integrals(self):
        from scipy.special import ndtr
        hp=meldz.build_jwst_setup(spectrum()).hyperparams
        hp=model.average_line_profiles_over_cells(hp)
        from meldz.model_comparison import make_nuisance_hyperparams
        feature=make_nuisance_hyperparams(hp,location=1.15,amplitude_location=.1,amplitude_scale=.05)
        actual=model.compute_phi_matrix(0.,2.,feature)[:,0]
        sd=np.median(np.diff(hp.lambdas))*2
        expected=(ndtr((hp.profile_cell_upper-1.15)/sd)-ndtr((hp.profile_cell_lower-1.15)/sd))/(hp.profile_cell_upper-hp.profile_cell_lower)
        np.testing.assert_allclose(actual,expected,atol=1e-12)

    def test_background_layout_can_disable_boundary_knots(self):
        hp=meldz.build_jwst_setup(spectrum(),boundary_knot_cells=None).hyperparams
        self.assertEqual(hp.background_bases_by_region,(4,5,7))
        self.assertEqual(model._background_basis_from_hyperparams(hp).shape,(245,15))

    def test_invalid_gibbs_start_is_repaired_without_changing_constraints(self):
        rng=np.random.default_rng(1)
        sample=model.sample_truncated_mvn_linear(rng,np.zeros(2),np.eye(2),np.eye(2),np.ones(2),
            n=10,max_draws=0,fallback_initial=np.zeros(2),gibbs_burnin=20)
        self.assertTrue(np.all(sample>=1.))

if __name__=='__main__':unittest.main()

class FourModelContractTests(unittest.TestCase):
    def test_explicit_null_variance_cannot_break_shared_variance(self):
        data=spectrum();setup=meldz.build_jwst_setup(data)
        with self.assertRaisesRegex(ValueError,'sigma2_null'):
            meldz.fit(data.flux.to_numpy(),setup.hyperparams,np.array([.5]),setup.delta_grid,
                sigma2=1.,sigma2_null=4.,nuisance_location_step_um=.1)

    def test_predictive_covariance_is_never_silently_changed(self):
        data=spectrum();setup=meldz.build_jwst_setup(data)
        fit=meldz.fit(data.flux.to_numpy(),setup.hyperparams,np.array([.5]),setup.delta_grid,
            sigma2=2.,cov_case=2,nuisance_location_step_um=.1)
        self.assertEqual(fit['cov_case'],2)
        with self.assertRaisesRegex(ValueError,'cov_case=1'):
            meldz.sample_four_model_predictive(data.flux.to_numpy(),setup.hyperparams,fit,
                component='MB',n_draws=10,minimum_effective_draws=0)
