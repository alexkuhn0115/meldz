"""Contracts for the finalized paper model, independent of revision adapters."""
import unittest
import numpy as np
import pandas as pd
from patsy import dmatrix
from scipy.linalg import helmert
import meldz
from meldz import model


def spectrum():
    return pd.concat([pd.DataFrame({'filter':f,'wavelength':np.linspace(a,b,n),'flux':0.,'err':1.})
        for f,a,b,n in [('F115W',1.014,1.28,60),('F150W',1.331,1.67,76),('F200W',1.752,2.239,109)]],ignore_index=True)


class FinalizedDefaultsTests(unittest.TestCase):
    def test_default_feature_allocation_preserves_total_mean_and_variance(self):
        hp=meldz.build_jwst_setup(spectrum()).hyperparams
        for name,ratio in [('OII',1.5),('SII',1/1.4)]:
            idx=np.flatnonzero(np.array(hp.lines)==name)
            self.assertAlmostEqual(hp.a2_vec[idx[1]]/hp.a2_vec[idx[0]],ratio)
            self.assertAlmostEqual(hp.a2_vec[idx].sum(),.05)
            self.assertAlmostEqual(np.linalg.norm(hp.b2_vec[idx]),.025)
        self.assertEqual((hp.a0,hp.b0,hp.b1),(0.,10.,30.))

    def test_default_basis_matches_explicit_preserved_interior_construction(self):
        data=spectrum();hp=meldz.build_jwst_setup(data).hyperparams
        self.assertEqual(hp.background_bases_by_region,(6,7,9))
        blocks=[]
        for r,(_,g) in enumerate(data.groupby('filter',sort=False)):
            wave=g.wavelength.to_numpy();original=[4,5,7][r]
            knots=np.sort(np.r_[np.quantile(wave,np.linspace(0,1,original-2)[1:-1]),wave[5],wave[-6]])
            local=np.asarray(dmatrix('bs(x,knots=knots,degree=3,include_intercept=True)-1',{'x':wave,'knots':knots}))
            block=np.zeros((len(data),local.shape[1]));block[hp.background_region_labels==r]=local;blocks.append(block)
        expected=np.column_stack(blocks)@helmert(22,full=False).T
        actual=model._background_basis_from_hyperparams(hp)
        np.testing.assert_allclose(actual,expected,atol=1e-12)

    def test_public_fit_includes_four_models_and_one_shared_variance(self):
        data=spectrum();setup=meldz.build_jwst_setup(data)
        result=meldz.fit(data.flux.to_numpy(),setup.hyperparams,np.array([.5,1.,2.]),setup.delta_grid,
            sigma2=1.,n_jobs=1,nuisance_location_step_um=.1)
        self.assertEqual(set(result['model_probabilities']),{'MB','MF','MD','MZ'})
        self.assertAlmostEqual(sum(result['model_probabilities'].values()),1.)
        self.assertEqual(result['sigma2'],1.)
        np.testing.assert_allclose([result['model_priors'][k] for k in ['MB','MF','MD','MZ']],[.7,.1,.1,.1])
        self.assertAlmostEqual(result['log_evidences']['MF'],result['log_evidences']['MD'],places=7)

    def test_four_model_predictive_draws_include_negative_features(self):
        data=spectrum();setup=meldz.build_jwst_setup(data)
        result=meldz.fit(data.flux.to_numpy(),setup.hyperparams,np.array([.5,1.,2.]),setup.delta_grid,
            sigma2=1.,n_jobs=1,nuisance_location_step_um=.1)
        means={}
        for component in ['MB','MF','MD','MZ']:
            draws=meldz.sample_four_model_predictive(data.flux.to_numpy(),setup.hyperparams,result,
                component=component,delta_grid=setup.delta_grid,delta_prior_weights=setup.delta_prior_weights,
                n_draws=20,seed=12,minimum_effective_draws=0)
            self.assertEqual(draws['m'].shape,(20,len(data)))
            self.assertTrue(np.isfinite(draws['m']).all())
            means[component]=draws['m']
        np.testing.assert_allclose(means['MF'],-means['MD'],atol=1e-10)

if __name__=='__main__':unittest.main()

