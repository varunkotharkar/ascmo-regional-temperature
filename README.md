# Regional temperature field simulation

Research code and numerical evidence for *An Interpretable Low-Rank State-Space Model for Multi-Horizon Simulation of Large-Scale Regional Temperature Fields*, by Varun Kotharkar and Michael L. Stein, in *Advances in Statistical Climatology, Meteorology and Oceanography*.

The archived version is available on [Zenodo](https://doi.org/10.5281/zenodo.25113990). The record includes a preview for browsing individual files in the ZIP.

## Get version 1.0.0

[Download the complete release ZIP](https://github.com/varunkotharkar/ascmo-regional-temperature/releases/download/v1.0.0/ASCMO_Regional_Temperature_v1.0.0.zip). Its SHA-256 is `6fe9f3c40868a687d49df31860e05fd4e4f50c1e8cb28c94f777bc3521d7f76b`.

The same 482 files are also available in two smaller ZIPs in this repository. Extract both into the same directory. They contain distinct files under the common folder `ascmo-regional-temperature/`.

- [model-and-results.zip](model-and-results.zip) contains the simulator and tests, frozen configurations, score tables, diagnostic inputs and scripts, manuscript source, and figures.
- [spatial-evidence.zip](spatial-evidence.zip) contains the cellwise metrics, regional summaries, and geographic layers in `reproducibility/spatial_200/`.

From the extracted `ascmo-regional-temperature/` directory, see `README.md` for the file guide and reproduction steps. Run `sha256sum -c SHA256SUMS.txt` to verify the contents. The original ERA5 fields and the upstream monthly covariate preparation are documented separately in the article and the extracted README.

Use the **Cite this repository** button or [CITATION.cff](CITATION.cff) for the software authors, title and version.
