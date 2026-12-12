# rwg_stage1/config.py
from dataclasses import dataclass, asdict, field
from typing import List, Optional, Dict, Any
import json
import os


@dataclass
class CFG:
    # =========================================================
    # I/O
    # =========================================================
    data_root: str = os.environ.get("RWG_DATA_ROOT", "./data")
    out_root: str = os.environ.get("RWG_OUT_ROOT", "./runs")
    regions: List[str] = field(default_factory=lambda: ["chicago", "la", "houston", "denver", "nyc"])

    # =========================================================
    # Rolling CV
    # =========================================================
    cv_first_test_year: int = 2001
    cv_step_years: int = 5
    cv_test_years: int = 10
    cv_end_year: Optional[int] = None
    min_train: int = 365 * 20

    # =========================================================
    # External covariates CSV (optional)
    # =========================================================
    cov_csv_path: str = "./covariates_monthly_merged.csv"
    cov_date_col: str = "date"
    cov_region_col: str = ""          # if CSV has per-region covariates
    cov_lag_days: int = 1             # enforce "available at or before t"
    cov_fill_method: str = "ffill"    # {"ffill","nearest","none"}

    # =========================================================
    # PCA / latent structure
    # =========================================================
    pca_device: str = "cuda"
    K_max: int = 20
    K_grid: List[int] = field(default_factory=lambda: [2, 4, 6, 8, 10, 12, 14, 16, 18, 20])
    pca_ev_thresh: float = 0.95

    # =========================================================
    # External covariates usage
    # =========================================================
    cov_mode: str = "both"            # {"both","none","mean","varx"}

    # =========================================================
    # Mean / scale model in PC space
    # =========================================================
    mean_models: List[str] = field(default_factory=lambda: ["A", "B", "C", "D"])
    mean_select_enable: bool = True
    mean_select_criterion: str = "ts_ar1_mse"   # {"ts_ar1_mse","aic","bic"}

    n_harm: int = 6
    ridge_mean: float = 1e-3
    ridge_scale: float = 1e-3
    min_scale: float = 5e-3

    # Drift
    drift_enable: bool = True
    drift_kind: str = "theilsen_linear"         # {"theilsen_linear","ridge_linear"}
    drift_ridge: float = 1e-2
    drift_pcs: Optional[List[int]] = field(default_factory=lambda: [1, 2, 3])  # 1-indexed; None => all
    drift_ci_level: float = 0.95
    drift_require_significant: bool = True
    drift_force_if_significant: bool = True

    # =========================================================
    # VAR / VARX
    # =========================================================
    var_lags: int = 5
    var_lags_grid: List[int] = field(default_factory=lambda: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    var_lags_select: str = "bic"      # {"fixed","aic","bic"}

    ridge_varx: float = 2e-2
    ridge_varx_target_mode: str = "inv_var"   # {"flat","linear","inv_var"}
    ridge_varx_target_strength: float = 3.0
    varx_target_max_lag_enable: bool = True
    varx_target_max_lag_rule: str = "descending"   # {"flat","descending"}
    varx_target_max_lag_min: int = 1
    varx_exog_mode: str = "t-1"       # {"t","t-1"}

    var_seasonal: bool = True         # fit separate VARX by DJF/MAM/JJA/SON

    var_stability_enable: bool = True
    var_stability_target: float = 0.97

    # safety clamps
    eps_cap: float = 12.0
    pcs_cap: float = 50.0

    # =========================================================
    # Covariance / correlation modeling
    # =========================================================
    corr_mode: str = "seasonal"       # {"global","seasonal","smooth"}
    corr_seasonal: bool = True        # legacy-compatible flag; corr_mode should govern behavior
    corr_smooth_n_knots: int = 24
    corr_smooth_bandwidth: float = 25.0
    corr_smooth_min_eff_n: int = 250

    corr_shrink_enable: bool = True
    corr_shrink_method: str = "ledoit_wolf"   # {"none","ledoit_wolf"}
    corr_shrink_alpha_override: float = -1.0
    corr_jitter: float = 1e-6

    # =========================================================
    # Innovation distribution
    # =========================================================
    shock_dist: str = "studentt"       # {"gaussian","studentt","tcopula"}
    t_df_mode: str = "per_pc"         # {"shared","per_pc"}
    t_df_min: float = 2.5
    t_df_max: float = 80.0

    # =========================================================
    # EWMA / gamma calibration
    # =========================================================
    ewma_lambda: float = 0.9
    m2_lambda_tune_enable: bool = False
    m2_lambda_grid: tuple = (0.85, 0.90, 0.93, 0.95, 0.97, 0.98, 0.99)
    innovation_tune_val_days: int = 365 * 5
    innovation_tune_min_train_days: int = 365 * 8
    sigma_floor: float = 1e-5
    innovation_floor_enable: bool = True
    innovation_floor_frac_m1: float = 0.12
    innovation_floor_frac_m2: float = 0.10
    innovation_floor_frac_m3: float = 0.10

    # Use explicit quantile-level calibration by default
    gamma_mode: str = "levels"        # {"median","mean","coverage","levels"}
    gamma_level: float = 0.90
    gamma_levels: tuple = (0.50, 0.80, 0.90, 0.95, 0.99)

    gamma_seasonal_enable: bool = True
    gamma_seasonal_min_n: int = 180
    gamma_seasonal_shrink: float = 0.60
    gamma_bounds: tuple = (0.85, 1.20)
    m1_gamma_enable: bool = True
    m1_gamma_mode: str = "coverage"
    m1_gamma_level: float = 0.90
    m1_gamma_scalar: bool = True
    m1_gamma_bounds: tuple = (0.90, 1.50)
    m2_gamma_mode: str = "coverage"
    m2_gamma_level: float = 0.90
    m2_sigma_cap_enable: bool = True
    m2_sigma_cap_mult: float = 1.75
    m2_gamma_bounds: tuple = (0.85, 1.10)
    m3_sigma_cap_enable: bool = False
    m3_sigma_cap_mult: float = 3.0

    # =========================================================
    # Persistence correction in simulation
    # =========================================================
    persistence_blend_enable: bool = True
    persistence_blend_rho: float = 0.00
    # Optional PC-specific persistence blend. If non-empty, this overrides the scalar
    # persistence_blend_rho and is applied elementwise to the innovation carryover.
    persistence_blend_rho_vec: tuple = ()
    persistence_blend_models: List[str] = field(default_factory=lambda: ["M2", "M3"])

    # Short-horizon innovation inflation to relieve h=1..3 underdispersion
    short_horizon_inflate_enable: bool = True
    short_horizon_inflate_h1: float = 1.20
    short_horizon_inflate_h2: float = 1.10
    short_horizon_inflate_h3: float = 1.05
    short_horizon_inflate_models: List[str] = field(default_factory=lambda: ["M3"])
    
    # =========================================================
    # Diagnostics
    # =========================================================
    diagnostics_enable: bool = True
    spectrum_max_pc: int = 3
    persistence_diag_max_pc: int = 3

    # =========================================================
    # GRU models
    # =========================================================

    torch_device: str = "cuda"
    torch_sim_device: str = "cuda"
    torch_sim_dtype: str = "float32"
    use_torch_sim: bool = True

    seed: int = 123
    gru_L: int = 30
    gru_hidden: int = 128
    gru_epochs: int = 200
    gru_tune_enable: bool = False
    gru_L_grid: tuple = (15, 30, 45)
    gru_hidden_grid: tuple = (64, 128)
    gru_tune_epochs: int = 80
    gru_lr: float = 3e-4
    gru_wd: float = 5e-4
    gru_doy_harm: int = 6
    gru_bs: int = 256
    gru_pred_bs: int = 512

    # M3 sigma stabilization / calibration
    # IMPORTANT: GRU sigma produced by the model is PRE-GAMMA
    gru_sigma_clip: float = 4.0
    gru_sigma_blend: float = 0.65
    sigma_normalize_mode: str = "arith"
    gru_sigma_seasonal_calib: bool = True
    gru_sigma_independent: bool = False  # anchor GRU correction to EWMA for M3
    gru_sigma_seasonal_min_n: int = 200


    # Evaluation conditioning choice
    # Keep this True so evaluation respects the GRU conditioning length when M3 is active.
    respect_gru_L_in_eval: bool = True


    # =========================================================
    # Distinguish GRU-based dependence models
    # =========================================================
    m3_corr_mode: str = "seasonal"    # {"global","seasonal","smooth"}
    sigma_inflate_m3: float = 1.0

    # Innovation-level diagnostics
    innovation_diag_enable: bool = True
    innovation_score_levels: tuple = (0.80, 0.90, 0.95)
    innovation_portmanteau_lags: tuple = (1, 2, 5, 10)
    innovation_diag_by_season: bool = True

    # =========================================================
    # EOF stability diagnostics
    # =========================================================
    eof_stability_enable: bool = True
    eof_stability_K_list: List[int] = field(default_factory=lambda: [3, 4, 5, 6, 7, 8, 9, 10])
    eof_stability_block_years: int = 20
    eof_stability_step_years: int = 10

    # =========================================================
    # Covariate ablation experiments
    # =========================================================
    cov_ablation_enable: bool = False
    cov_ablation_modes: List[str] = field(default_factory=lambda: ["none", "mean", "both"])
    cov_ablation_train_all_models: bool = True

    # =========================================================
    # Bootstrap inference
    # =========================================================
    bootstrap_B: int = 200
    bootstrap_seed: int = 1234

    # =========================================================
    # Residual (grid-scale) add-on model
    # =========================================================
    resid_enable: bool = False
    resid_mode: str = "gauss_smooth"       # {"gauss_smooth","none"}
    resid_smooth_sigma_pix: float = -1.0
    resid_gp_kernel: str = "matern32"      # {"matern32","exp","rbf"}
    resid_gp_ell_default: float = 2.0
    resid_gp_est_n_days: int = 300
    resid_diag_enable: bool = False
    resid_sd_cap_q: float = 0.995
    obs_noise_enable: bool = True
    obs_noise_scale: float = 0.10

    # =========================================================
    # Evaluation / WG episodes
    # =========================================================
    pixel_subset: int = 512
    coverage_chunk: int = 512

    lb_lags: List[int] = field(default_factory=lambda: [1, 2, 5, 10, 15, 20, 30])
    arch_lags: List[int] = field(default_factory=lambda: [1, 2, 5, 10, 15, 20, 30])
    pass_alpha: float = 0.05

    episode_length: int = 90
    episode_stride: int = 90
    episode_jitter: int = 7

    H_max: int = 120
    horizons: List[int] = field(default_factory=lambda: [1, 3, 7, 14, 30, 60, 90, 120])
    n_mc: int = 100

    # Explicit base models to evaluate/simulate
    base_models: List[str] = field(default_factory=lambda: ["M1", "M2", "M3"])

    coverage_levels: tuple = (0.50, 0.80, 0.90, 0.95, 0.99)
    pc_cov_levels: tuple = (0.80, 0.90, 0.95, 0.99)

    # =========================================================
    # CLIM baseline
    # =========================================================
    clim_enable: bool = True
    clim_doy_window: int = 15
    clim_expand_step: int = 5
    clim_max_window: int = 60
    clim_min_pool: int = 250

    # =========================================================
    # Trajectory-branching hybrid
    # =========================================================
    hybrid_enable: bool = True
    hybrid_bases: List[str] = field(default_factory=lambda: ["M1", "M2", "M3"])
    hybrid_name_prefix: str = "Hybrid"

    # Legacy marginal-decay parameterization retained for tau fitting.
    # Final path generation uses state-conditioned branching rather than
    # horizon-wise ensemble mixing.
    hybrid_mode: str = "trajectory_branch_nn"
    hybrid_alpha_clip: tuple = (0.01, 0.99)
    hybrid_branch_min_lead: int = 5
    hybrid_branch_ramp: int = 7
    hybrid_branch_offset_decay: int = 20
    hybrid_state_match_topk: int = 5
    hybrid_state_match_temperature: float = 2.5
    hybrid_build_legacy_compare: bool = False
    hybrid_legacy_name_prefix: str = "HybridMarg"

    hybrid_fit_tau_enable: bool = True
    hybrid_tau_grid: tuple = (30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330, 360, 540, 720)
    hybrid_tau_default: float = 120.0

    hybrid_tau_mode: str = "doy_bins"   # {"seasonal","doy_harm","doy_bins"}
    hybrid_tau_harmonics: int = 3
    hybrid_tau_ridge: float = 5.0
    hybrid_tau_min: float = 30.0
    hybrid_tau_max: float = 720.0

    hybrid_tau_n_bins: int = 24
    hybrid_tau_smooth_lambda: float = 5.0
    hybrid_tau_default_ridge: float = 0.15
    hybrid_tau_interp: bool = True

    hybrid_tau_fit_space: str = "pc"    # {"pc","grid"}
    hybrid_tau_fit_pixel_subset: int = 1024
    hybrid_tau_obj_w_energy: float = 1.0
    hybrid_tau_obj_w_vario: float = 0.5
    hybrid_tau_horizon_weight: str = "sqrt"
    hybrid_tau_fit_h_min: int = 7

    hybrid_fit_tail_days: int = 60 * 10
    hybrid_fit_stride: int = 7
    hybrid_fit_origins_per_season: int = 40
    hybrid_fit_n_mc: int = 30

    # =========================================================
    # Extreme diagnostics
    # =========================================================
    extremes_enable: bool = True
    extreme_qs: tuple = (0.95, 0.99)

    # =========================================================
    # Plotting
    # =========================================================
    make_plots: bool = True
    plot_dpi: int = 160
    diagnostics_full_export: bool = False

    # =========================================================
    # K-sensitivity
    # =========================================================
    k_sensitivity_enable: bool = True
    k_sensitivity_thresholds: tuple = (0.90, 0.95, 0.97, 0.99)

    # =========================================================
    # Region-specific overrides
    # =========================================================
    region_overrides: Dict[str, Dict[str, Any]] = field(default_factory=lambda: {
        "chicago": {},
        "la": {},
        "houston": {},
        "denver": {},
        "nyc": {},
    })

    def to_dict(self):
        return asdict(self)

    def to_json(self, path: str):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)