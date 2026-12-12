import json
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from rwg_stage1.config import CFG
from rwg_stage1.simulation import simulate_paths_models
from rwg_revision.covariates import load_covariates, standardize_training_covariates
from rwg_revision.fitting import fit_fold, load_fitted_fold, calibrate_gamma_matching_shocks


def example():
    rng = np.random.default_rng(38)
    dates = pd.date_range('2000-01-01', periods=430)
    doy = dates.dayofyear.to_numpy()
    X = rng.normal(size=(430, 2))
    Y = (rng.normal(size=(430, 6)) + 8*np.sin(2*np.pi*doy[:,None]/366) + X[:,0,None]).astype('float32')
    data = dict(Y=Y, dates=dates.to_numpy(), doy=doy, t_years=np.arange(430)/365.25,
                H=2, W=3, D=6, covariates=X, covariate_names=['ONI', 'CO2'])
    cfg = CFG(pca_device='cpu', torch_device='cpu', torch_sim_device='cpu', use_torch_sim=False,
              K_max=5, n_harm=2, drift_enable=False, var_lags_grid=[1,2],
              m2_lambda_tune_enable=False, gru_tune_enable=False, innovation_floor_enable=False,
              short_horizon_inflate_enable=False, gamma_bounds=(.1,5.), m1_gamma_bounds=(.1,5.),
              m2_gamma_bounds=(.1,5.), base_models=['M1','M2'])
    spec = dict(id='test', pca_mode='anomaly', rank=4, cov_mode='both', lag_rule='descending',
                shock_dist='gaussian', base_models=['M1','M2'])
    return data, cfg, spec


def test_publication_alignment_and_training_only_imputation(tmp_path):
    path = tmp_path / 'cov.csv'
    pd.DataFrame({'date':['2000-01-01','2000-02-01'],
                  'available_date':['2000-02-10','2000-03-10'], 'ONI':[1.,9.]}).to_csv(path,index=False)
    raw,names,meta = load_covariates(path, ['2000-01-15','2000-02-15','2000-03-15'])
    assert np.isnan(raw[0,0]) and raw[1,0] == 1. and raw[2,0] == 9.
    assert meta['availability_column'] == 'available_date'
    s, ns, fit = standardize_training_covariates(raw,np.array([0,1]),names)
    assert fit['mean'] == [1.]
    assert ns == ['ONI','ONI__missing']
    # Covariate constant on train cannot suddenly acquire predictive scaling.
    np.testing.assert_array_equal(s[:,0],0.)
    assert np.isfinite(s).all()


def test_gaussian_central_coverage_quantile():
    cfg = CFG(shock_dist='gaussian', m2_gamma_mode='coverage', m2_gamma_level=.90,
              m2_gamma_bounds=(.1,5.))
    u = norm.ppf((np.arange(20000)+.5)/20000)[:,None]
    gamma, info = calibrate_gamma_matching_shocks(u,np.ones_like(u),np.ones(len(u)),np.eye(1),cfg)
    assert abs(float(gamma[0])-1.) < .001
    assert abs(np.mean(np.abs(u/gamma) <= norm.ppf(.95))-.90) < .001
    assert info['reference_draws'] == 0


def test_fitted_origin_callbacks_and_reload(tmp_path):
    data,cfg,spec = example()
    pack = fit_fold(data,np.arange(350),cfg,spec,tmp_path)
    # Exact coefficients reproduce ordinary fitted rows when target=origin.
    for i in [350,351,366]:
        mean,scale = pack['forecast_mean_scale'](i,[i])
        np.testing.assert_allclose(mean[0],pack['mean_hat'][i],rtol=2e-5,atol=2e-5)
        np.testing.assert_allclose(scale[0],pack['scale_hat'][i],rtol=2e-5,atol=2e-5)
    assert pack['train_grid_mean']([1,2],cells=[0,3]).shape == (2,2)
    reloaded = load_fitted_fold(tmp_path,data=data)
    m,s = reloaded['forecast_mean_scale'](352,[353,360])
    m0,s0 = pack['forecast_mean_scale'](352,[353,360])
    np.testing.assert_array_equal(m,m0)
    np.testing.assert_array_equal(s,s0)
    for model in ['M1','M2']:
        np.random.seed(93)
        a=simulate_paths_models(pack,pack['cfg'],origins=[351],model_names=[model],Hmax_override=3,n_mc_override=4)
        np.random.seed(93)
        b=simulate_paths_models(reloaded,reloaded['cfg'],origins=[351],model_names=[model],Hmax_override=3,n_mc_override=4)
        np.testing.assert_allclose(a['pcs_paths'][model],b['pcs_paths'][model],rtol=1e-6,atol=1e-6)
    summary=json.loads((tmp_path/'pca_summary.json').read_text())
    assert 0. < sum(summary['explained_ratio']) <= 1.00001
    assert summary['train_reconstruction_rmse'] > 0.


def test_future_temperature_and_covariate_perturbation_invariance(tmp_path):
    data,cfg,spec = example()
    a=fit_fold(data,np.arange(350),cfg,spec,tmp_path/'a')
    other={**data,'Y':data['Y'].copy(),'covariates':data['covariates'].copy()}
    other['Y'][352:]+=700.
    other['covariates'][352:]+=10000.
    b=fit_fold(other,np.arange(350),cfg,spec,tmp_path/'b')
    for key in ['VtK','mu_tr','gamma_m1','gamma_ew','u_train_std']:
        np.testing.assert_array_equal(a[key],b[key])
    for model in ['M1','M2']:
        np.random.seed(813)
        fa=simulate_paths_models(a,a['cfg'],origins=[351],model_names=[model],Hmax_override=6,n_mc_override=5)
        np.random.seed(813)
        fb=simulate_paths_models(b,b['cfg'],origins=[351],model_names=[model],Hmax_override=6,n_mc_override=5)
        np.testing.assert_array_equal(fa['pcs_paths'][model],fb['pcs_paths'][model])


def test_frozen_choices_preserve_model_labels(tmp_path):
    data,cfg,spec=example()
    first=fit_fold(data,np.arange(300),cfg,spec,tmp_path/'first')
    second=fit_fold(data,np.arange(350),cfg,spec,tmp_path/'second',frozen_choices=first['choices'])
    assert first['choices'] == second['choices']


def test_m3_small_fit_and_reload(tmp_path):
    pytest.importorskip('torch')
    data,cfg,spec=example()
    cfg.gru_epochs=1
    cfg.gru_hidden=4
    cfg.gru_L=5
    cfg.gru_bs=128
    cfg.gru_doy_harm=2
    spec['base_models']=['M1','M2','M3']
    pack=fit_fold(data,np.arange(350),cfg,spec,tmp_path)
    reloaded=load_fitted_fold(tmp_path,data=data)
    assert reloaded['gru'] is not None
    np.random.seed(19)
    a=simulate_paths_models(pack,pack['cfg'],origins=[351],model_names=['M3'],Hmax_override=3,n_mc_override=2)
    np.random.seed(19)
    b=simulate_paths_models(reloaded,reloaded['cfg'],origins=[351],model_names=['M3'],Hmax_override=3,n_mc_override=2)
    np.testing.assert_allclose(a['pcs_paths']['M3'],b['pcs_paths']['M3'],rtol=1e-6,atol=1e-6)


def test_ewma_state_cap_is_causal():
    from rwg_revision.fitting import _causal_ewma
    u=np.array([[100.],[0.],[0.],[0.]])
    sig=_causal_ewma(u,.5,np.array([1.]),1e-5,cap=np.array([2.]))
    np.testing.assert_allclose(sig[:,0], [1.,2.,np.sqrt(2.),1.],rtol=1e-6)
    perturbed=u.copy();perturbed[2]=999.
    altered=_causal_ewma(perturbed,.5,np.array([1.]),1e-5,cap=np.array([2.]))
    np.testing.assert_array_equal(sig[:3],altered[:3])

def test_studentt_calibration_matches_mixed_marginals():
    cfg=CFG(shock_dist='studentt',m2_gamma_mode='coverage',m2_gamma_level=.9,m2_gamma_bounds=(.1,5.))
    cfg.gamma_reference_draws=50000
    rng=np.random.default_rng(290)
    dfs=np.array([5.,20.])
    z=rng.standard_t(dfs,size=(40000,2))*np.sqrt((dfs-2.)/dfs)
    L=np.array([[1.,0.],[.8,.6]])
    u=z@L.T
    gamma,_=calibrate_gamma_matching_shocks(u,np.ones_like(u),np.ones(len(u)),L,cfg,t_df=dfs)
    np.testing.assert_allclose(gamma,np.ones(2),rtol=.03)


def test_small_full_hyperparameter_grids(tmp_path):
    pytest.importorskip('torch')
    data,cfg,spec=example()
    cfg.innovation_tune_min_train_days=150
    cfg.innovation_tune_val_days=120
    cfg.m2_lambda_tune_enable=True
    cfg.m2_lambda_grid=(.8,.9)
    cfg.gru_tune_enable=True
    cfg.gru_L_grid=(3,5)
    cfg.gru_hidden_grid=(3,4)
    cfg.gru_tune_epochs=1
    cfg.gru_epochs=1
    cfg.gru_bs=128
    cfg.gru_doy_harm=1
    spec['base_models']=['M1','M2','M3']
    spec['shock_dist']='studentt'
    cfg.gamma_reference_draws=3000
    pack=fit_fold(data,np.arange(350),cfg,spec,tmp_path)
    assert pack['choices']['ewma_lambda'] in cfg.m2_lambda_grid
    assert pack['choices']['gru_L'] in cfg.gru_L_grid
    assert pack['choices']['gru_hidden'] in cfg.gru_hidden_grid
    assert len(pd.read_csv(tmp_path/'m2_lambda_tuning.csv'))==2
    assert len(pd.read_csv(tmp_path/'m3_gru_tuning.csv'))==4
