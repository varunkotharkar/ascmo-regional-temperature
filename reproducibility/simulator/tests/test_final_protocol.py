import json
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from rwg_revision.postprocessing import transform, residual_variance, projected_provider, factors
from rwg_revision.verification import empirical_crps
from rwg_revision.runner import final_inner_splits, read_config, task_list
from rwg_revision.reporting import paired_intervals


def test_positive_affine_retains_full_member_rank_matrix_and_identity():
    rng = np.random.default_rng(19)
    x = rng.normal(size=(31,17))
    params = dict(a=1.1,b=.7,bias=-.2,maximum=6.)
    y = transform(x,np.linspace(.1,2.,17),params)
    np.testing.assert_array_equal(rankdata(x,axis=0), rankdata(y,axis=0))
    np.testing.assert_allclose(y.mean(axis=0),x.mean(axis=0)-.2,atol=1e-12)
    np.testing.assert_allclose(transform(x,np.ones(17),dict(a=1.,b=0.,bias=0.,maximum=6.)),x,atol=1e-15)
    z=x-x.mean(0); pair=(2*np.arange(31)-30) @ np.sort(z,axis=0)/31**2
    scale=factors(x.var(0),np.linspace(.1,2.,17),1.1,.7)
    direct=empirical_crps(y,np.zeros(17))
    fast=np.abs(scale*z+x.mean(0)-.2).mean(0)-scale*pair
    np.testing.assert_allclose(direct,fast,atol=1e-14)


def test_pp_projects_complete_field_and_does_not_depend_on_request_chunks():
    rng=np.random.default_rng(3)
    V=np.linalg.qr(rng.normal(size=(9,3)))[0].T
    x=rng.normal(size=(11,9)); mu=rng.normal(size=9)
    gm=lambda ix,cells=None: np.broadcast_to(np.arange(9)*.1,(len(ix),9))[:,np.arange(9) if cells is None else cells]
    pack=dict(D=9,VtK=V,mu_tr=mu,train_grid_mean=gm)
    parent=lambda h,cells: x[:,cells]+h
    projected=projected_provider(parent,pack,origin=10,chunk=2)
    expected=(x+2-mu-gm([12])[0])@V.T@V+mu+gm([12])[0]
    np.testing.assert_allclose(projected(2,[0,3,8]),expected[:,[0,3,8]],atol=1e-14)
    np.testing.assert_allclose(projected(2,np.arange(9)),expected,atol=1e-14)


def test_residual_variance_ignores_all_future_observations():
    rng=np.random.default_rng(9); y=rng.normal(size=(25,5))
    V=np.eye(5)[:2]; mu=y[:20].mean(0); pcs=(y-mu)@V.T
    pack=dict(train_idx=np.arange(20),D=5,Y=y,mu_tr=mu,VtK=V,PCsK_all=pcs,
              train_grid_mean=lambda ix: np.zeros((len(ix),5)))
    first=residual_variance(pack)
    y[20:]+=99999
    np.testing.assert_array_equal(residual_variance(pack),first)
    np.testing.assert_allclose(first,(y[:20]-mu-pcs[:20]@V).var(0),atol=1e-14)


def test_tau_and_postprocessing_targets_have_disjoint_windows():
    dates=pd.date_range('1980-01-01',periods=8000).to_numpy()
    cfg=SimpleNamespace(H_max=120,hybrid_fit_stride=7)
    config=dict(postprocess_enable=True,postprocess_validation_days=1825,
                validation_days=1825,min_inner_train_days=2920,inner_origins_per_season=8)
    train=np.arange(7500)
    fit,val,tau,pp=final_inner_splits(dict(dates=dates),train,config,cfg,13)
    assert fit[-1] < tau.min()
    assert tau.max()+120 < pp.min()
    assert pp.max()+120 <= train[-1]
    assert len(tau)==32 and len(pp)==32


def test_rmse_intervals_use_pooled_mse_not_average_of_roots():
    pairs=pd.DataFrame(dict(g=['x']*4,origin_year=[2000,2001,2002,2003],
        mse_new=[1.,9.,1.,9.],mse_reference=[4.]*4,rmse_new=[1.,3.,1.,3.],rmse_reference=[2.]*4))
    table=paired_intervals(pairs,['rmse'],np.arange(2000,2004),np.ones((2,4)),['g'])
    assert abs(table.iloc[0].new_minus_reference-(np.sqrt(5)-2))<1e-12


def test_persistence_ratio_intervals_pool_numerators_and_denominators():
    pairs=pd.DataFrame(dict(g=['x']*4,origin_year=[2000,2001,2002,2003],
        persistence_mse_forecast_new=[1.,9.,1.,9.],persistence_mse_forecast_reference=[4.]*4,
        persistence_mse_baseline_new=[1.,9.,1.,9.],persistence_mse_baseline_reference=[1.,9.,1.,9.],
        persistence_ratio_new=[1.]*4,persistence_ratio_reference=[4.,4/9,4.,4/9]))
    table=paired_intervals(pairs,['persistence_ratio'],np.arange(2000,2004),np.ones((2,4)),['g'])
    assert abs(table.iloc[0].new_minus_reference-.2)<1e-12


def test_sbatch_pipeline_has_gpu_preflight_and_success_dependencies(tmp_path,monkeypatch):
    import sys
    from pathlib import Path
    import manage_final as manager
    source=Path(__file__).resolve().parents[1]
    package=tmp_path/'package'; package.mkdir(); (package/'configs').mkdir()
    config=package/'configs/final_amarel.json'
    config.write_bytes((source/'configs/final_amarel.json').read_bytes())
    data=tmp_path/'data'; data.mkdir()
    for name in ['chicago_temp_big.npz','LA_temp_big.npz','Houston_temp_big.npz','denver_temp_big.npz','NYC_temp_big.npz','covariates_monthly_merged.csv']:
        (data/name).touch()
    monkeypatch.setattr(manager,'ROOT',package)
    monkeypatch.setattr(manager.shutil,'which',lambda name:'/mock/sbatch')
    commands=[]
    def fake_submit(args,**kwargs):
        commands.append(args)
        return str(9000+len(commands))+'\n'
    monkeypatch.setattr(manager.subprocess,'check_output',fake_submit)
    out=tmp_path/'result'
    venv_python=tmp_path/'venv/bin/python'
    venv_python.parent.mkdir(parents=True)
    venv_python.symlink_to(sys.executable)
    monkeypatch.setattr(sys,'argv',['manage_final.py','submit','--config',str(config),'--data',str(data),
        '--output',str(out),'--python',str(venv_python)])
    manager.main()
    assert len(commands)==3
    assert '--array=1-199%24' in commands[1]
    assert '--dependency=afterok:9001' in commands[1]
    assert '--dependency=afterok:9002' in commands[2]
    assert '--kill-on-invalid-dep=yes' in commands[1]
    assert commands[0][-6]=='preflight'
    assert commands[0][-2]==str(venv_python)


def test_queue_filter_handles_finished_ids_and_unrelated_jobs(monkeypatch):
    import manage_final as manager
    monkeypatch.setattr(manager.subprocess,'check_output',lambda args,**kw:
        '9001_4|RUNNING|0:04|gpu001\n9999|RUNNING|1:00|gpu002\n')
    assert manager.active_jobs({'jobs':[{'id':'9000'},{'id':'9001'}]})=='9001_4|RUNNING|0:04|gpu001'
    assert manager.active_jobs({'jobs':[{'id':'9000'}]})==''


def test_full_design_has_200_tasks_and_high_rank_gru_and_ablation_pairing():
    from pathlib import Path
    c=read_config(Path(__file__).resolve().parents[1]/'configs/final_amarel.json')
    assert len(task_list(c))==200
    assert all('M3' in s['base_models'] for s in c['experiments'][:6])
    assert all(s['rank']==8 for s in c['experiments'][6:])
    assert c['postprocess_enable'] and c['strict_innovation_tuning']


def test_nested_upstream_fit_cannot_see_innovation_validation(tmp_path):
    from test_fitting import example
    from rwg_revision.fitting import fit_fold
    data,cfg,spec=example()
    cfg.strict_innovation_tuning=True
    cfg.m2_lambda_tune_enable=True
    cfg.m2_lambda_grid=[.9,.97]
    cfg.innovation_tune_val_days=120
    cfg.innovation_tune_min_train_days=100
    fit_fold(data,np.arange(350),cfg,spec,tmp_path/'a')
    changed={**data,'Y':data['Y'].copy()}
    changed['Y'][230:]+=5*np.sin(np.arange(200))[:,None]
    fit_fold(changed,np.arange(350),cfg,spec,tmp_path/'b')
    with np.load(tmp_path/'a/tuning_upstream/fitted_arrays.npz') as a, np.load(tmp_path/'b/tuning_upstream/fitted_arrays.npz') as b:
        np.testing.assert_array_equal(a['VtK'],b['VtK'])
        np.testing.assert_array_equal(a['mu_tr'],b['mu_tr'])
    meta=json.loads((tmp_path/'a/fitted_model.json').read_text())['innovation_tuning']
    assert meta['upstream_training_end'] < meta['validation_start']
    assert 'limitation' not in meta
