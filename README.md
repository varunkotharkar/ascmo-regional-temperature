# Regional temperature field simulation

Python research code for simulating regional temperature maps **1–120 days ahead**. The study uses daily 2 m ERA5 temperatures from 1940–2025 across five U.S. regions. A low-rank state-space model tracks how four spatial patterns evolve in amplitude. Simulated paths can continue along historical weather sequences matched by season and temperature state.

**An Interpretable Low-Rank State-Space Model for Multi-Horizon Simulation of Large-Scale Regional Temperature Fields**  
Varun Kotharkar and Michael L. Stein · *Advances in Statistical Climatology, Meteorology and Oceanography*

[Read the preprint](https://arxiv.org/abs/2607.27160) · [Browse the simulator](reproducibility/simulator) · [Download the study archive](https://github.com/varunkotharkar/ascmo-regional-temperature/releases/download/v1.0.0/ASCMO_Regional_Temperature_v1.0.0.zip) · [Cite the software](https://doi.org/10.5281/zenodo.25113990)

![Day-one forecast skill at each grid cell in five regions. Blue indicates lower CRPS for the model, brown indicates lower CRPS for adjusted historical resampling, and white indicates little difference.](results/day-one-skill.png)

The maps show the four-mode model with time-varying volatility (M3), evaluated on the full 64 × 64 temperature grids. Skill is the percentage reduction in continuous ranked probability score (CRPS) at each grid cell. Geographic outlines are from Natural Earth.

## What the study found

- **Four spatial modes captured 95.80% of centered-field variance** on average across regions and fitting periods. This includes much of the annual cycle. Projecting deseasonalized temperatures onto those same four modes captured 82.96% of anomaly variance.
- **At day one, M3 reduced mean CRPS by 27.1%** against seasonally and trend-adjusted historical resampling. The constant-covariance model (M1) achieved a 26.4% reduction.
- **The advantage narrowed with lead time.** Gains were smaller at 3–14 days. At 30–120 days the evaluation did not establish a comparable advantage, and prediction intervals for the full field covered fewer observations than their nominal level.

## Explore the study

| To explore | Start here |
| --- | --- |
| How the simulator fits and generates temperature paths | [Model fitting](reproducibility/simulator/rwg_revision/fitting.py) · [Forecast simulation](reproducibility/simulator/rwg_revision/forecasting.py) |
| Which regions, periods and model variants were evaluated | [Study configuration](reproducibility/simulator/configs/final_amarel.json) |
| How forecast skill and interval coverage change with lead time | [Scores by forecast horizon](results/leadwise_raw_k4.csv) |
| How well the simulated paths preserve temporal structure | [Trajectory scores](results/main_trajectory_table_raw_k4.csv) · [Paired comparisons](results/trajectory_paired_raw_k4.csv) |
| Where to find manuscript figures, spatial arrays and table inputs | [Guide to the full archive](ARCHIVE.md) |

## Reproduce the checks

To inspect the 200 study fits (five regions, four evaluation periods and ten configurations), run the following from a clone of this repository with Python 3.10 or later.

```sh
python -m pip install -r reproducibility/simulator/requirements.txt
python reproducibility/simulator/run_revision.py list-tasks
```

For the optional shell launchers in a clone, invoke the scripts with `bash`.

To check the manuscript tables and spatial summaries against their numerical inputs, download the [v1.0.0 archive](https://github.com/varunkotharkar/ascmo-regional-temperature/releases/download/v1.0.0/ASCMO_Regional_Temperature_v1.0.0.zip) and run the commands below.

```sh
unzip ASCMO_Regional_Temperature_v1.0.0.zip
cd ascmo-regional-temperature
python -m pip install numpy pandas
python validation/check_tables.py
python reproducibility/scripts/validate_spatial_input.py
```

These checks use the data included in the archive. Fitting the models requires separately prepared ERA5 temperature grids and monthly climate covariates. M3 also requires PyTorch. The archive guide documents the inputs, figure builds and checksums. [ERA5 source data](https://doi.org/10.24381/cds.adbb2d47) · [Archive guide](ARCHIVE.md)

## Citation

Kotharkar, V. and Stein, M. L. (2026). *Regional temperature field simulation: code and numerical evidence for ASCMO-2026-37*, version 1.0.0. Zenodo. [doi:10.5281/zenodo.25113990](https://doi.org/10.5281/zenodo.25113990)
