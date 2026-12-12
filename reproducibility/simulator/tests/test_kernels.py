"""Numerical regressions for statistical kernels; no production data needed."""
import copy
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.stats import norm
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rwg_stage1 import core, pca, simulation
from rwg_stage1.metrics_field import crps_ensemble_1d


def example_pack():
    T, K = 30, 2
    X = np.zeros((T, 1)); X[:11] = 2.
    pack = dict(
        varx={'p': 1, 'K': 2, 'q': 1, 'beta': np.array([[0.,0.],[0.,0.],[0.,0.],[1.,2.]]), 'exog_mode':'t-1'},
        eps_all=np.zeros((T,K)), mean_hat=np.zeros((T,K)), scale_hat=np.ones((T,K)), X=X,
        u_all=np.random.default_rng(1).normal(size=(T,K)), sig_ew_all=np.ones((T,K)),
        gamma_ew=np.ones(K), Lcorr_ew=np.eye(K), train_idx=np.arange(10),test_idx=np.arange(10,T),
        doy=np.arange(1,T+1), u_train_chol=np.eye(K), u_train_std=np.ones(K))
    def forecast_mean_scale(origin, targets):
        value = pack['X'][origin,0]
        return np.full((len(targets),K), value), np.ones((len(targets),K))
    pack['forecast_mean_scale'] = forecast_mean_scale
    cfg = types.SimpleNamespace(H_max=5,n_mc=8,innovation_floor_enable=False,shock_dist='gaussian',
        sigma_floor=1e-6,strict_origin_covariates=True,fail_on_m3_fallback=True,
        torch_sim_device='cpu',torch_device='cpu')
    return pack,cfg


class KernelTests(unittest.TestCase):
    def test_crps_matches_pairwise_identity(self):
        for x,y in [(np.array([0.,2.]),1.), (np.array([-3.,.2,.2,4.]), 2.)]:
            expected = np.mean(abs(x-y)) - .5*np.mean(abs(x[:,None]-x[None,:]))
            self.assertAlmostEqual(crps_ensemble_1d(x,y), expected, places=12)
        self.assertEqual(crps_ensemble_1d(np.array([0.,2.]),1.), .5)

    def test_gamma_absolute_quantile_central_coverage(self):
        x = norm.ppf((np.arange(100000)+.5)/100000).reshape(-1,1)
        gamma = core.calibrate_gamma_by_coverage(x,np.ones_like(x),level=.9)
        self.assertAlmostEqual(float(gamma[0]),1.,places=4)
        achieved = np.mean(abs(x[:,0]) <= norm.ppf(.95)*gamma[0])
        self.assertAlmostEqual(achieved,.9,places=4)

    def test_lag_schedule_has_named_legacy(self):
        np.testing.assert_array_equal(core._target_max_lag_schedule(5,4,True,'descending'),[5,4,3,2])
        np.testing.assert_array_equal(core._target_max_lag_schedule(5,4,True,'pc1_only'),[5,1,1,1])
        np.testing.assert_array_equal(core._target_max_lag_schedule(2,4,True,'descending'),[2,1,1,1])

    def test_companion_stability_contracts_roots(self):
        # Previous common-coefficient shrink left this AR2 unstable.
        beta = np.array([[2.],[0.],[1.21],[.8]],dtype=np.float32)
        model={'p':2,'K':1,'q':1,'beta':beta}
        result = core.enforce_var_stability(model,.97)
        self.assertLessEqual(result['stability_rho_post'],.97)
        self.assertAlmostEqual(result['stability_rho_pre'],1.1,places=6)
        self.assertEqual(result['beta'][0,0],beta[0,0]); self.assertEqual(result['beta'][-1,0],beta[-1,0])
        np.testing.assert_array_equal(model['beta'],beta)

    def test_pca_true_trace_survives_truncation(self):
        data=np.random.default_rng(4).normal(size=(100,8)).astype(np.float32)
        mu,Vt,sv,trace=pca.fit_train_pca_full_covariance(data,device='cpu',return_trace=True)
        truth=float(np.sum((data.astype(float)-mu)**2)/(len(data)-1))
        self.assertAlmostEqual(trace,truth,places=6)
        _,ratio,cum=pca.explained_variance_from_svals(sv[:2],len(data))
        self.assertLess(cum[-1],.8)
        np.testing.assert_allclose(ratio, np.asarray(sv[:2],float)**2/((len(data)-1)*trace))
        _,info=pca.choose_K_train_explained_variance(np.asarray(sv[:2]),len(data),.95,2,[1,2],total_variance=trace)
        self.assertFalse(info['threshold_met'])
        self.assertAlmostEqual(info['total_variance'],trace)

    def test_mean_model_c_names_and_screen_metadata(self):
        cfg=types.SimpleNamespace(n_harm=1,drift_enable=True,drift_kind='theilsen_linear',drift_pcs=None,
            drift_require_significant=False,drift_force_if_significant=False,mean_models=['C'],ridge_mean=.001,
            ridge_scale=.001,min_scale=.005,mean_select_criterion='ts_ar1_mse',drift_screen_max_points=20)
        T=100; t=np.arange(T)/365.; y=(3*t+np.sin(np.arange(T))).reshape(-1,1)
        *_,info,coefs,sc=core.seasonal_eps_with_ABCD_and_drift(y,np.arange(T)%366+1,t,np.arange(T),cfg,Xcov=np.ones((T,2)))
        self.assertIn('drift',coefs.term.tolist()); self.assertFalse(any(x.startswith('cov') for x in coefs.term))
        self.assertEqual(info.drift_screen_n.iloc[0],20); self.assertEqual(info.mean_regression_n.iloc[0],T)

    def test_numpy_future_input_invariance(self):
        pack,cfg=example_pack()
        np.random.seed(123); a=simulation.simulate_paths_models(pack,cfg,[10],['M1'])['pcs_paths']['M1']
        pack['X'][11:]=1e4; pack['mean_hat'][11:]=1e5; pack['scale_hat'][11:]=1e5
        pack['eps_all'][11:]=1e6; pack['u_all'][11:]=1e6
        np.random.seed(123); b=simulation.simulate_paths_models(pack,cfg,[10],['M1'])['pcs_paths']['M1']
        np.testing.assert_array_equal(a,b)
        pack['X'][10]=3
        np.random.seed(123); c=simulation.simulate_paths_models(pack,cfg,[10],['M1'])['pcs_paths']['M1']
        self.assertFalse(np.array_equal(a,c))

    def test_missing_callback_and_gru_fail(self):
        pack,cfg=example_pack(); del pack['forecast_mean_scale']
        with self.assertRaisesRegex(ValueError,'forecast_mean_scale'):
            simulation.simulate_paths_models(pack,cfg,[10],['M1'])
        with self.assertRaisesRegex(ValueError,'trained GRU'):
            simulation.simulate_paths_models(pack,cfg,[10],['M3'])

    def test_m2_recursion_uses_actual_residual_and_caps(self):
        pack,cfg=example_pack(); cfg.ewma_lambda=.5; cfg.H_max=3; cfg.n_mc=1
        pack['gamma_ew']=np.full(2,2.); pack['sigma_cap_m2']=np.full(2,1.5)
        # Unit shock -> u1=2; next sigma=min(sqrt(.5*1+.5*4),1.5)=1.5 -> u2=3.
        with patch.object(simulation,'_sample_whitened_numpy',return_value=np.ones(2)):
            result=simulation.simulate_paths_models(pack,cfg,[10],['M2'])['u_paths']['M2'][0,0]
        np.testing.assert_allclose(result,[[2,2],[3,3],[3,3]])

    def test_ewma_initialization_uses_raw_state_before_emission_floor(self):
        pack,cfg=example_pack(); cfg.ewma_lambda=.5; cfg.H_max=2; cfg.n_mc=1
        cfg.innovation_floor_enable=True; cfg.innovation_floor_frac_m2=.5
        pack['sig_ew_state_all']=np.full_like(pack['sig_ew_all'],.1)
        pack['sig_ew_all'][:]=.5
        with patch.object(simulation,'_sample_whitened_numpy',return_value=np.full(2,2.)):
            result=simulation.simulate_paths_models(pack,cfg,[10],['M2'])['u_paths']['M2'][0,0]
        expected=2*np.sqrt(.5*.1**2+.5*1.**2)
        np.testing.assert_allclose(result,[[1.,1.],[expected,expected]],rtol=1e-6)

    def test_m1_scale_floor_does_not_clip_shock_realizations(self):
        pack,cfg=example_pack(); cfg.innovation_floor_enable=True
        cfg.innovation_floor_frac_m1=.8
        with patch.object(simulation,'_sample_whitened_numpy',return_value=np.zeros(2)):
            result=simulation.simulate_paths_models(pack,cfg,[10],['M1'])['u_paths']['M1']
        np.testing.assert_array_equal(result,0.)

    @unittest.skipUnless(core.TORCH_OK,'Optional torch is not installed')
    def test_m3_both_backends_cap_and_future_invariance(self):
        import torch
        pack,cfg=example_pack(); cfg.gru_L=3; cfg.gru_sigma_independent=True
        gru=core.GRUVol(2,4,F=0)
        with torch.no_grad():
            for parameter in gru.parameters(): parameter.zero_()
            gru.head[-1].bias.fill_(np.log(10.))
        gru._train_scale=torch.ones(2); gru._doy_n_harm=0
        pack.update(gru=gru,gamma_gru_m3=np.full(2,2.),Lcorr_gru_m3=np.eye(2),sigma_cap_m3=np.full(2,.5))
        with patch.object(simulation,'_sample_whitened_numpy',return_value=np.ones(2)):
            output=simulation.simulate_paths_models(pack,cfg,[10],['M3'])
        np.testing.assert_allclose(output['u_paths']['M3'],1.,atol=1e-6)
        def unit_gaussian(shape,**kwargs): return torch.ones(shape,**kwargs)
        with patch.object(torch,'randn',side_effect=unit_gaussian):
            output_t=simulation.simulate_paths_models_torch_mc_batched(pack,cfg,[10],['M3'])
        np.testing.assert_allclose(output_t['u_paths']['M3'],1.,atol=1e-6)
        torch.manual_seed(456); before=simulation.simulate_paths_models_torch_mc_batched(pack,cfg,[10],['M3'])['pcs_paths']['M3']
        pack['X'][11:]=1e5; pack['u_all'][11:]=1e6; pack['eps_all'][11:]=1e7
        torch.manual_seed(456); after=simulation.simulate_paths_models_torch_mc_batched(pack,cfg,[10],['M3'])['pcs_paths']['M3']
        np.testing.assert_array_equal(before,after)

    @unittest.skipUnless(core.TORCH_OK,'Optional torch is not installed')
    def test_torch_future_input_invariance(self):
        import torch
        pack,cfg=example_pack()
        torch.manual_seed(123); a=simulation.simulate_paths_models_torch_mc_batched(pack,cfg,[10],['M1'])['pcs_paths']['M1']
        pack['X'][11:]=1e4; pack['mean_hat'][11:]=1e5; pack['scale_hat'][11:]=1e5
        pack['eps_all'][11:]=1e6; pack['u_all'][11:]=1e6
        torch.manual_seed(123); b=simulation.simulate_paths_models_torch_mc_batched(pack,cfg,[10],['M1'])['pcs_paths']['M1']
        np.testing.assert_array_equal(a,b)


if __name__=='__main__':
    unittest.main()
