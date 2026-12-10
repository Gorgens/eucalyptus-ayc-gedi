# Attainable Yield Capacity of Eucalyptus Plantations across Brazil's Silvicultural Frontier (`eucalyptus-ayc-gedi`)

Code repository accompanying the manuscript:

> **Mapping the Attainable Yield Capacity of Eucalyptus Plantations across Brazil's Silvicultural Frontier with GEDI and Boundary-Line Analysis**  
> Eric Bastos Gorgens, Cristiano Rodrigues Reis, Luciano Cavalcante de Jesus França, Marcio Leles Romarco de Oliveira, Cristiano Christofaro Matosinhos, Ruben Valbuena, Daniel Magnabosco Marra, Luiz Carlos Estraviz Rodriguez, Helio Garcia Leite, and Reynaldo Campos Santana  
> *Forests* (MDPI) — *under review*  
> Program index: [SilviClimate](https://github.com/Gorgens/silviclimate)

---

## Overview

This repository provides the essential scripts required to reproduce the data extraction, boundary-line selection, Random Forest modeling, uncertainty quantification, extrapolation diagnostics, SHAP interpretability, and manuscript figures/tables for mapping the **Attainable Yield Capacity (AYC)** of *Eucalyptus* plantations across six Brazilian states (**MA, TO, PI, BA, MG, and MS**).

### Key Methodological Summary

- **Spatial domain & grid:** 300 reference cells (100 × 100 km) covering 225.5 Mha of land eligible for silviculture and 3.86 Mha of active *Eucalyptus* plantations (MapBiomas Collection 10, 2024) at ~30 m (`EPSG:4326`).
- **Response variable:** Maximum GEDI L2A RH98 canopy height (March 2019 – July 2025, quality-filtered, RH98 > 10 m), yielding 852,303 valid plantation observations.
- **Environmental covariates (11 predictors):** Annual precipitation (`AP`), precipitation seasonality (`PS`), precipitation of the wettest month (`PW`), precipitation of the driest month (`PD`), mean annual temperature (`AT`), maximum temperature of the warmest month (`TM`) from WorldClim 1.4; soil water content at 33 kPa (`WC`) and clay content at 30 cm (`CC`) from OpenLandMap; elevation (`ELEV`), slope (`SLP`), and mean curvature (`CURV`) from SRTMGL1/TAGEE.
- **Boundary-line selection:** 20 equal-width bins per covariate, removal of within-bin height outliers (> 3 SD), retention of the top 10 tallest pixels per bin, and exclusion of tall artifacts on steep terrain (`SLP > 15°` and `RH98 > 55 m`), resulting in **1,902 boundary points**.
- **Model & validation:** Random Forest Regressor (`n_estimators=200`, `max_depth=None`, `random_state=42`, `scikit-learn==1.6.1`). Ten-fold cross-validation (`KFold(n_splits=10, shuffle=True, random_state=42)`) achieved **RMSE = 3.64 ± 0.42 m**, **MAE = 2.43 m**, and **R² = 0.74**.
- **Reliability diagnostics:** Total prediction uncertainty ($\sigma_{\text{total}} = \sqrt{\sigma_{\text{RF}}^2 + \sigma_{\text{spatial}}^2}$, combining 200-tree spread and 9 × 9 local neighborhood SD) and covariate extrapolation indicator (% of predictors outside the training min–max range).

---

## Pipeline & Scripts

The repository is curated to keep only the scripts necessary to audit and reproduce the submitted analysis (all located under [`scripts/`](./scripts)):

### 1. Google Earth Engine Extraction & Eligibility Masks

| Script | Role |
|---|---|
| [`scripts/gee_cubos_fronteira_modelo.ipynb`](./scripts/gee_cubos_fronteira_modelo.ipynb) | Extracts 13-band geospatial data cubes (`MASK`, `GEDI`, and 11 covariates) per 100 km grid cell in Google Earth Engine, performs initial boundary selection, and trains the baseline Random Forest. |
| [`scripts/gee_mascara_util_silvicultura.ipynb`](./scripts/gee_mascara_util_silvicultura.ipynb) | Exports the eligible-land silviculture mask (`UTIL_SILVI_<id>.tif`) from MapBiomas Collection 10, excluding water, urban areas, mining, mangroves, flooded forests, dunes, rocky outcrops, and aquaculture. |

### 2. Spatial Masking & Population Extraction

| Script | Role |
|---|---|
| [`scripts/prep_recorte_mascara_util.py`](./scripts/prep_recorte_mascara_util.py) | Clips each exported `UTIL_SILVI_<id>.tif` to the exact reference grid cell (`Grade_interesse_100.shp`) to align pixel grids. |
| [`scripts/mascara_util_silvicultura.py`](./scripts/mascara_util_silvicultura.py) | Applies the aligned eligible-land mask (`UTIL_SILVI`) to prediction layers (`Apply` helper also reused downstream). |
| [`scripts/mascara_plantio.py`](./scripts/mascara_plantio.py) | Applies the active plantation mask (`MASK == 1`) to AYC predictions for eligible-land vs. current-plantation comparisons. |
| [`scripts/resumo_populacao.py`](./scripts/resumo_populacao.py) | Extracts the full valid GEDI plantation population (`MASK == 1`, `RH98 > 10 m`) across all cubes (`resultados/cenario_b/populacao_gedi.csv.gz`) for boundary-line plotting and diagnostics. |

### 3. Boundary-Line Filtering, Random Forest Modeling, Uncertainty & Mapping

| Script | Role |
|---|---|
| [`scripts/modelo_fronteira_geo.py`](./scripts/modelo_fronteira_geo.py) | Reconstructs the boundary-line training dataset from the cubes while preserving pixel coordinates (`cubo_id`, `row`, `col`, `lon`, `lat`, state) for spatial mapping (`final_df_pot_geo.csv`). |
| [`scripts/modelo_cenario_b.py`](./scripts/modelo_cenario_b.py) | End-to-end execution script for the submitted manuscript pipeline: filters steep-slope boundary artifacts (`SLP > 15°` & `RH98 > 55 m`), trains the 200-tree Random Forest (`fit`), runs 10-fold CV (`cv`), generates 300 AYC + RF uncertainty + extrapolation tiles (`predict`), computes 9 × 9 spatial and quadrature total uncertainty (`spatial`), and summarizes state-level statistics (`summary`). |

### 4. Interpretability, Figures & MDPI LaTeX Tables

| Script | Role |
|---|---|
| [`scripts/fig_artigo_v4.py`](./scripts/fig_artigo_v4.py) | Master script generating all final manuscript figures (study area, boundary-line panels, variable importance, SHAP summary & dependence plots, AYC/uncertainty/extrapolation maps) and LaTeX tables. |
| [`scripts/fig_artigo_v3.py`](./scripts/fig_artigo_v3.py) | Shared map plotting and table formatting functions imported by `fig_artigo_v4.py`. |
| [`scripts/modelo_relatorio.py`](./scripts/modelo_relatorio.py) | Shared Random Forest feature-importance helper functions imported by `fig_artigo_v4.py`. |
| [`scripts/tab_artigo_mdpi.py`](./scripts/tab_artigo_mdpi.py) | Shared MDPI LaTeX (`booktabs` + `tabularx`) table formatting utilities imported by `fig_artigo_v4.py`. |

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
- `resultados/predicted_pot_uncertainty_total/` and `resultados/predicted_pot_clip_masked_plantio/` (eligible-land and plantation masks)

### 3. Run the Submitted Analysis Pipeline

From the repository root:

```bash
# 1. Extract the full GEDI plantation population
python scripts/resumo_populacao.py

# 2. Run boundary filtering, RF fit, 10-fold CV, tile prediction, spatial uncertainty, and state summaries
python scripts/modelo_cenario_b.py all

# 3. Generate SHAP diagnostics, manuscript figures, and MDPI LaTeX tables
python scripts/fig_artigo_v4.py
```

Each subcommand of `modelo_cenario_b.py` (`fit`, `cv`, `predict`, `spatial`, `summary`) can also be executed individually and resumes automatically if interrupted.

---

## Data Availability & Funding

- **Source datasets:** GEDI L2A (`doi:10.5067/GEDI/GEDI02_A.002`), MapBiomas Collection 10, WorldClim 1.4, OpenLandMap, and SRTMGL1 (`doi:10.5067/MEaSUREs/SRTM/SRTMGL1.003`).
- **Derived AYC GeoTIFF tiles (30 m):** Prepared for open deposition on Zenodo under **CC BY 4.0** (300 tiles, `ayc_cubo<id>.tif`, `EPSG:4326`).
- **Funding:** CNPq (grants `402513/2024-0` and `300154/2026-7`) and FAPEMIG (grant `APQ-02039-26`).

---

## License

Code in this repository is licensed under the [GNU General Public License v3.0](./LICENSE).
