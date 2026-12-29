# Attainable Yield Capacity of Eucalyptus Plantations across Brazil's Silvicultural Frontier (`eucalyptus-ayc-gedi`)

Code repository accompanying the manuscript:

> **Mapping the Attainable Yield Capacity of Eucalyptus Plantations across Brazil's Silvicultural Frontier with GEDI and Boundary-Line Analysis**  
> Eric Bastos Gorgens, Cristiano Rodrigues Reis, Luciano Cavalcante de Jesus França, Marcio Leles Romarco de Oliveira, Cristiano Christofaro Matosinhos, Ruben Valbuena, Daniel Magnabosco Marra, Luiz Carlos Estraviz Rodriguez, Helio Garcia Leite, and Reynaldo Campos Santana  
> *Forests* (MDPI) — *under review (revised version, round 2)*  
> Dataset: [doi:10.6084/m9.figshare.35510977](https://doi.org/10.6084/m9.figshare.35510977)  
> Program index: [SilviClimate](https://github.com/Gorgens/silviclimate)

---

## Overview

This repository provides the essential scripts required to reproduce the data extraction, boundary-line selection, Random Forest modeling, grouped cross-validation, collinearity assessment, uncertainty quantification, extrapolation diagnostics, SHAP interpretability, and manuscript figures/tables for mapping the **Attainable Yield Capacity (AYC)** of *Eucalyptus* plantations across six Brazilian states (**MA, TO, PI, BA, MG, and MS**).

### Key Methodological Summary

- **Spatial domain & grid:** 300 reference cells (100 × 100 km) at ~30 m (`EPSG:4326`). The plantation mask (MapBiomas Collection 10, class 9, 2024; 3.86 Mha) is used only to select the training data. The model is applied to the **non-excluded land** (225.5 Mha): all pixels not excluded by land-cover screening (water bodies, urban areas, mining, mangroves, flooded forests, beaches and dunes, rocky outcrops, and aquaculture). This area does not account for ecological suitability, legal restrictions, or operational feasibility.
- **Processing grid:** all layers were exported from Google Earth Engine to the 30 m grid of the plantation mask. Climate and soil layers use the Earth Engine default (nearest neighbor) and the smoothed SRTM elevation bilinear interpolation. The 30 m grid does not add spatial detail: the effective resolution is that of each dataset (~1 km for climate, 250 m for soil).
- **Response variable:** Maximum GEDI L2A RH98 canopy height (March 2019 – July 2025, quality-filtered, RH98 > 10 m), yielding 852,303 valid plantation observations.
- **Environmental covariates (11 predictors):** Annual precipitation (`AP`), precipitation seasonality (`PS`), precipitation of the wettest month (`PW`), precipitation of the driest month (`PD`), mean annual temperature (`AT`), maximum temperature of the warmest month (`TM`) from WorldClim 1.4 (1960–1990 climatological normal, used to describe the long-term climate of each site); soil water content at 33 kPa (`WC`) and clay content at 30 cm (`CC`) from OpenLandMap; elevation (`ELEV`), slope (`SLP`), and mean curvature (`CURV`) from SRTMGL1/TAGEE.
- **Boundary-line selection:** 20 equal-width bins per covariate, removal of within-bin height outliers (> 3 SD), retention of the top 10 tallest pixels per bin, and exclusion of tall artifacts on steep terrain (`SLP > 15°` and `RH98 > 55 m`), resulting in **1,902 boundary points** from **1,711 distinct pixels** (a pixel can be selected for more than one covariate).
- **Model & validation:** Random Forest Regressor (`n_estimators=200`, `max_depth=None`, `random_state=42`, `scikit-learn==1.6.1`). Ten-fold cross-validation **grouped by pixel** (`GroupKFold(n_splits=10, shuffle=True, random_state=42)`, all records of a pixel in the same fold) achieved **RMSE = 3.91 ± 0.38 m**, **MAE = 2.73 ± 0.21 m**, and **R² = 0.69**. The random `KFold` used in the submitted version (RMSE = 3.64 m, R² = 0.74) let records of the same pixel fall into different folds and is kept only for comparison (Table S1).
- **Collinearity:** Spearman correlations, variance inflation factors, and a sensitivity analysis with reduced models (Figure S1, Tables S2 and S3). Removing correlated covariates did not change predictive performance (RMSE 3.94 m with seven covariates), so all eleven were retained; collinearity affects only the SHAP attribution among correlated covariates.
- **Reliability diagnostics:** Total prediction uncertainty ($\sigma_{\text{total}} = \sqrt{\sigma_{\text{RF}}^2 + \sigma_{\text{spatial}}^2}$, combining 200-tree spread and 9 × 9 local neighborhood SD) and covariate extrapolation indicator (% of predictors outside the training min–max range). σ_total is a relative indicator of reliability, not a calibrated prediction interval.
- **Interpretation:** AYC is expressed as GEDI RH98 canopy height. It is an equivalent canopy height, not a direct estimate of mean annual increment, volume, or timber yield.

---

## Pipeline & Scripts

The repository is curated to keep only the scripts necessary to audit and reproduce the analysis of the revised manuscript (all located under [`scripts/`](./scripts)):

### 1. Google Earth Engine Extraction & Eligibility Masks

| Script | Role |
|---|---|
| [`scripts/gee_cubos_fronteira_modelo.ipynb`](./scripts/gee_cubos_fronteira_modelo.ipynb) | Extracts 13-band geospatial data cubes (`MASK`, `GEDI`, and 11 covariates) per 100 km grid cell in Google Earth Engine, performs initial boundary selection, and trains the baseline Random Forest. |
| [`scripts/gee_mascara_util_silvicultura.ipynb`](./scripts/gee_mascara_util_silvicultura.ipynb) | Exports the non-excluded land mask (`UTIL_SILVI_<id>.tif`) from MapBiomas Collection 10, excluding water, urban areas, mining, mangroves, flooded forests, dunes, rocky outcrops, and aquaculture. |

### 2. Spatial Masking & Population Extraction

| Script | Role |
|---|---|
| [`scripts/prep_recorte_mascara_util.py`](./scripts/prep_recorte_mascara_util.py) | Clips each exported `UTIL_SILVI_<id>.tif` to the exact reference grid cell (`Grade_interesse_100.shp`) to align pixel grids. |
| [`scripts/mascara_util_silvicultura.py`](./scripts/mascara_util_silvicultura.py) | Applies the aligned non-excluded land mask (`UTIL_SILVI`) to prediction layers (`Apply` helper also reused downstream). |
| [`scripts/mascara_plantio.py`](./scripts/mascara_plantio.py) | Applies the active plantation mask (`MASK == 1`) to AYC predictions for non-excluded land vs. current-plantation comparisons. |
| [`scripts/resumo_populacao.py`](./scripts/resumo_populacao.py) | Extracts the full valid GEDI plantation population (`MASK == 1`, `RH98 > 10 m`) across all cubes (`resultados/v4/populacao_gedi.csv.gz`) for boundary-line plotting and diagnostics. |

### 3. Boundary-Line Filtering, Random Forest Modeling, Uncertainty & Mapping

| Script | Role |
|---|---|
| [`scripts/modelo_fronteira_geo.py`](./scripts/modelo_fronteira_geo.py) | Re-runs the boundary-line selection from the cubes keeping pixel coordinates (`final_df_pot_geo.csv`). This re-run differs from the training set in 35 records (probably because of tie-breaking at the top-10 cut), so it is superseded by `modelo_fronteira_pixels.py`. |
| [`scripts/modelo_fronteira_pixels.py`](./scripts/modelo_fronteira_pixels.py) | Recovers the pixel identifiers and coordinates (`cubo_id`, `row`, `col`, `lon`, `lat`, state) of **every training record** by exact matching with the GEDI population, together with the covariate and class that selected it. Output: `resultados/v6/fronteira_pontos_treino.csv` (1902 records, 1711 pixels; identical to the training set) and `fronteira_removidos_declividade.csv` (201 records removed by the slope filter). These are the boundary-point files deposited on figshare. |
| [`scripts/modelo_v4.py`](./scripts/modelo_v4.py) | End-to-end execution script for the submitted manuscript pipeline: filters steep-slope boundary artifacts (`SLP > 15°` & `RH98 > 55 m`), trains the 200-tree Random Forest (`fit`), runs 10-fold CV (`cv`), generates 300 AYC + RF uncertainty + extrapolation tiles (`predict`), computes 9 × 9 spatial and quadrature total uncertainty (`spatial`), and summarizes state-level statistics (`summary`). The `cv` step reproduces the random `KFold` of the submitted version; the grouped cross-validation is in `revisao_v6.py`. |

### 4. Interpretability, Figures & MDPI LaTeX Tables

| Script | Role |
|---|---|
| [`scripts/fig_artigo_v4.py`](./scripts/fig_artigo_v4.py) | Master script generating all final manuscript figures (study area, boundary-line panels, variable importance, SHAP summary & dependence plots, AYC/uncertainty/extrapolation maps) and LaTeX tables. |
| [`scripts/fig_artigo_v3.py`](./scripts/fig_artigo_v3.py) | Shared map plotting and table formatting functions imported by `fig_artigo_v4.py`. |
| [`scripts/modelo_relatorio.py`](./scripts/modelo_relatorio.py) | Shared Random Forest feature-importance helper functions imported by `fig_artigo_v4.py`. |
| [`scripts/tab_artigo_mdpi.py`](./scripts/tab_artigo_mdpi.py) | Shared MDPI LaTeX (`booktabs` + `tabularx`) table formatting utilities imported by `fig_artigo_v4.py`. |

### 5. Revision Analyses (Round 2)

| Script | Role |
|---|---|
| [`scripts/revisao_v6.py`](./scripts/revisao_v6.py) | Analyses added in the revision, by step: `cv` (10-fold cross-validation grouped by pixel vs. random `KFold`; Table 2 and Table S1), `colin` (Spearman correlations, VIF, sensitivity analysis with reduced models, and shared SHAP of the thermal covariates; Figure S1, Tables S2 and S3), `painel` (boundary-line panel with density classes aligned with the data resolution; Figure 3), and `area` (study-area map with the boundary pixels of `fronteira_pontos_treino.csv`; Figure 2). Outputs go to `resultados/v6/` and `v6/`. |

---

## Environment & Execution

### 1. Install Dependencies

Python 3.10+ is recommended. Note that **`scikit-learn==1.6.1`** is pinned to match the serialized model and exact cross-validation results:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Expected Input Layout

Scripts expect local raster cubes, masks, and boundary shapefiles under `resultados/` relative to the repository root (paths are resolved from `scripts/..`):

- `resultados/cubos-atual/cubo_<id>.tif` (13-band GEE cubes)
- `resultados/final_df_pot.csv` (extracted boundary-line candidates)
- `resultados/shape-estados/BR_UF_2022.shp` (IBGE state boundaries)
- `resultados/predicted_pot_uncertainty_total/` and `resultados/predicted_pot_clip_masked_plantio/` (non-excluded land and plantation masks)

### 3. Run the Analysis Pipeline

From the repository root:

```bash
# 1. Extract the full GEDI plantation population
python scripts/resumo_populacao.py

# 2. Run boundary filtering, RF fit, 10-fold CV, tile prediction, spatial uncertainty, and state summaries
python scripts/modelo_v4.py all

# 3. Generate SHAP diagnostics, manuscript figures, and MDPI LaTeX tables
python scripts/fig_artigo_v4.py

# 4. Recover pixel identifiers of the training records (boundary-point files)
python scripts/modelo_fronteira_pixels.py

# 5. Revision analyses: grouped CV, collinearity, boundary-line panel, study-area map
python scripts/revisao_v6.py all
```

The boundary-point counts per state in Table 3 and Figure 2 of the revised manuscript are computed from `resultados/v6/fronteira_pontos_treino.csv`.

Each subcommand of `modelo_v4.py` (`fit`, `cv`, `predict`, `spatial`, `summary`) can also be executed individually and resumes automatically if interrupted.

---

## Data Availability & Funding

- **Source datasets:** GEDI L2A (`doi:10.5067/GEDI/GEDI02_A.002`), MapBiomas Collection 10, WorldClim 1.4, OpenLandMap, and SRTMGL1 (`doi:10.5067/MEaSUREs/SRTM/SRTMGL1.003`).
- **Derived data (figshare, CC BY 4.0):** [doi:10.6084/m9.figshare.35510977](https://doi.org/10.6084/m9.figshare.35510977). Boundary points with pixel identifiers (training records and records removed by the slope filter), the 100 km reference grid, the final Random Forest model, and the 300 GeoTIFF tiles (~30 m, `EPSG:4326`) of AYC (`ayc_cubo<id>.tif`), total uncertainty (`unc_total_cubo<id>.tif`), and extrapolation (`ext_cubo<id>.tif`).
- **Funding:** CNPq (grants `402513/2024-0` and `300154/2026-7`) and FAPEMIG (grant `APQ-02039-26`).

---

## License

Code in this repository is licensed under the [GNU General Public License v3.0](./LICENSE).
