# Guide to the v1.0.0 study archive

**An Interpretable Low-Rank State-Space Model for Multi-Horizon Simulation of Large-Scale Regional Temperature Fields**  
Varun Kotharkar and Michael L. Stein

Download and extract the [complete v1.0.0 study archive](https://github.com/varunkotharkar/ascmo-regional-temperature/releases/download/v1.0.0/ASCMO_Regional_Temperature_v1.0.0.zip) to use the paths in this guide. The archive includes the simulator source and configuration, numerical summaries of the 200 region–fold–configuration fits, selected numerical inputs for the spatial and seasonal diagnostics, and the manuscript source and figures. The calculations below can be checked directly against the retained tables and arrays.

The complete ZIP has SHA-256 `6fe9f3c40868a687d49df31860e05fd4e4f50c1e8cb28c94f777bc3521d7f76b`. The same files are available in two parts. Extract both into the same directory to assemble the complete package. [Model and results](model-and-results.zip) · [Spatial evidence](spatial-evidence.zip)

## Reading the outputs

All paths in the table are relative to `reproducibility/`.

| Scientific question | Files |
|---|---|
| Which fits and periods enter the evaluation? | `final_200/FROZEN_CONFIG.json`, `task_status.csv` and `summary_metadata.json` in the same directory. Ten configurations are crossed with five regions and four overlapping evaluation periods. |
| How do forecast scores change by lead, target, preprocessing, rank and calibration? | `final_200/scores_by_horizon.csv`, `scores_by_band.csv`, `scores_by_region_band.csv`, `paired_model_differences.csv` and `paired_experiment_differences_native.csv`. The files in this row are all in `final_200/`. Use `target=native` for a common observed temperature field across model configurations. |
| Which models reproduce temperature trajectories? | `final_200/temporal_scores_summary.csv` and `final_200/paired_temporal_differences.csv`. |
| What do the EOFs represent? | `eof_figure/inputs/` has the five archived maps and their fit records used for Figure 2. See `eof_figure/README.md` for source dates, orientation and the comparison with later fit summaries. `pc_diagnostics/` and `pc_publication/` supply the coefficient, seasonality and subspace diagnostics. The shared first-fold diagnostic has all five regions and both preprocessing variants. The wider stored coefficient diagnostics cover 39 of 40 raw/anomaly rank-four fits. |
| Where does the full-field uncertainty fall short? | `spatial_200/raw_k4_pooled_maps.npz` contains 64 × 64 cellwise maps for five regions, ten model variants, four leads and four metrics. The geographic layers and their provenance are in the same directory. `coverage_diagnostics/` supplies surface classifications, origin-level scores, and regional and seasonal coverage tables. |
| How were the configurations fitted? | `simulator/rwg_revision/`, `simulator/rwg_stage1/`, `simulator/configs/final_amarel.json` and the run entry point `simulator/run_revision.py`. The program's recorded source fingerprint is in `simulator/RELEASE_SOURCE_SHA256.txt`. |
| How often did trajectories begin a historical continuation in the evaluated ensembles? | Table A1 uses the final four-mode fits. Run python reproducibility/branching/reproduce.py to replay the branch draws from the fitted time scales, origins and production seeds in branching/inputs.json. |
| Where are the auxiliary rank-four structural and branching summaries? | `historical_192/analysis/tables/structural.csv` and `tau_bins.csv`. These files come from an earlier partial export. Its raw rank-four summaries cover all 20 region–fold fits. Published forecast-score comparisons use the completed `final_200/` summaries. |

The five regional identifiers are `chicago` (Upper Midwest), `la` (Southern California), `houston` (Gulf–South Central), `denver` (Central Rockies) and `nyc` (Northeast Corridor). In the score files, `raw_t_k4` identifies the centered-temperature, Student-t, rank-four configuration. Paired intervals use circular two-year blocks of origin calendar years with shared resampling across regions and folds.

## Checks and builds

Run the following commands in the extracted archive's top-level directory. The first verifies the distributed bytes before rebuilding. The next two require Python, NumPy and pandas. The spatial check compares 800 numerical aggregates. The table check compares printed manuscript cells to their numerical sources.

```sh
sha256sum -c SHA256SUMS.txt
python reproducibility/scripts/validate_spatial_input.py
python validation/check_tables.py
```

The TeX source and all ten figures are in `manuscript/`. To compile the article, use pdfLaTeX from a full TeX Live installation with the fonts and LaTeX packages required by the Copernicus class (including Font Awesome 5 and T3/T5 encodings), then run `bash manuscript/build_manuscript.sh`. The class and style files are included with their original notices and release provenance. Figures can be inspected directly as PDFs. To rebuild them or the coverage table, install the packages listed in `reproducibility/requirements-figures.txt` and run the applicable command from the archive root.

```sh
python reproducibility/figure_refresh/rebuild_original_figures.py
python reproducibility/scripts/rebuild_pc_publication_figures.py
python reproducibility/scripts/rebuild_geographic_spatial_figures.py
python reproducibility/coverage_diagnostics/analyze_coverage.py
```

The first command rebuilds Figures 1, 2 and 4. The second rebuilds Figures 3, 5 and 6. The third rebuilds Figure 7 and Figures B1–B3. The last command recomputes the surface- and season-specific diagnostics. These commands write their results into the corresponding manuscript and evidence directories. The archived charts and printed tables can also be used without rebuilding.

The input format and the production analysis are implemented in `reproducibility/simulator/`. The `requirements.txt` file there lists the simulator dependencies. To see the production task definitions after installing them, run `python reproducibility/simulator/run_revision.py list-tasks`. The frozen configuration and the archived simulator support execution with independently prepared inputs. M3 additionally requires a PyTorch build suitable for the computing environment. Historical absolute paths in the manifests identify the authors' computing environment.

## Data and scope

The analysis contains modified Copernicus Climate Change Service information from the ERA5 hourly single-level dataset, distributed under CC BY 4.0 (https://doi.org/10.24381/cds.adbb2d47). The article identifies the NOAA sources for the Oceanic Niño Index and the Atlantic Multidecadal Oscillation index. The Mauna Loa atmospheric CO₂ series is credited to Xin Lan (NOAA Global Monitoring Laboratory) and Ralph Keeling (Scripps Institution of Oceanography). Bulk ERA5 arrays, the upstream monthly covariate merge and preparation script, complete per-origin scores, full ensemble members and individual final-production split/subset records are outside this compact archive. The preserved origin-level data cover the model, target and lead combinations needed for the reported calibration diagnostics. The upstream monthly filling steps cannot be reconstructed from this archive alone. The archived Figure 2 fit has its own split records and loading images.

Geographic outlines and land/lake polygons are from Natural Earth, 1:50 million, public domain. The layer-specific URLs, clipping bounds and hashes are recorded in `reproducibility/spatial_200/boundary_provenance.json` and `land_lakes_provenance.json`. The surface classifications use the authors' plotted extents and the clipped polygons. Near-coast results are approximate.

