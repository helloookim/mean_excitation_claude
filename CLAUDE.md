# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

See `README.md` for the full scientific context, derived equation, pipeline diagram, and results.

## Project Overview

Physics-informed ML project predicting **Mean Excitation Energy (I-value)** to discover optimal radiation shielding materials. A GPR model learns a correction factor to the Bragg Additivity Rule, and symbolic regression distilled it into a closed-form equation:

```
I_pred = I_Bragg * (density + 0.766)^(1/16)
```

Only two inputs needed: chemical formula (for I_Bragg) and bulk density. The 1/16 exponent was independently discovered twice (before and after data quality fixes), confirming it is genuine physics.

Training data: 161 compounds from Seltzer & Berger (1982) and Haque & Nokjoo (1991) in `train_data_cleaned.csv`.

## Running Scripts

All scripts are standalone Python files. Run from the project root.

```bash
python make_dataset.py                          # Generate initial training data from literature
python train_model_LOOCV_GPRbound.py            # Train GPR + LOOCV, saves .pkl artifacts
python SHAP.py                                  # SHAP explainability on saved model
python SHAP_symbolic_Regression.py              # Discover correction equation (gplearn)
python run_overnight_scrapper_optimized.py       # Scrape PubChem (long-running, 0.22s/req)
python run_inference.py                          # Batch predict I-values for scraped data
python cluster_and_sample_top50.py               # Select diverse top-50 for Geant4
python cross_validate_seltzer_vs_haque.py         # Train Seltzer-only, predict Haque (cross-source)
python plot_equation_parity.py                   # Figure 2: equation parity plot
python plot_topological_ashby.py                 # Figure 3: topological Ashby map
python geant4_batch_automator.py                 # Geant4 batch runner (needs compiled app)
```

Dependencies: `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `joblib`, `shap`, `gplearn`, `requests`, `tqdm`.

## Critical: Shared `atomic_db` and `calculate_features()`

The `atomic_db` dictionary (~35 elements with Z, A, I, Pauling electronegativity, valence electrons) and the `calculate_features()` function are **duplicated across many scripts**. When modifying feature logic or adding elements, update **all** of these:

- `train_model.py`, `train_model_LOOCV.py`, `train_model_LOOCV_GPRbound.py`
- `run_inference.py` (also includes Br in its `atomic_db`)
- `SHAP.py`, `SHAP_symbolic_Regression.py`
- `cross_validate_seltzer_vs_haque.py` (also includes Br)
- `cluster_and_sample_top50.py`
- `plot_equation_parity.py`, `plot_topological_ashby.py`

The 6 GPR input features computed by `calculate_features()`:

1. **I_Bragg** -- mass-fraction-weighted log-mean of elemental I-values
2. **Density** (g/cm3)
3. **State Code** -- Gas=1, Solid/Liquid=0
4. **H-Electron Fraction** -- hydrogen's Z/A contribution relative to total
5. **Mean Electronegativity** -- atom-count-weighted Pauling value
6. **Valence Electron Density** -- (mean valence electrons per atom) * density

## Key Data Files

| File | Description | Columns |
|:---|:---|:---|
| `Manual_entry.csv` | Raw training data (some missing densities/states) | Name, Formula, State, Density, I_exp, Source |
| `train_data_cleaned.csv` | Cleaned training data (161 compounds, phase-corrected) | Same as above, gaps filled |
| `gpr_model_final.pkl` | Serialized GPR model (joblib) | -- |
| `scaler_final.pkl` | Serialized StandardScaler (joblib) | -- |
| `PubChem_Night_Dataset_Optimized.csv` | Scraped candidates | CID, Name, Formula, Density |
| `Phase2_Inference_Results.csv` | Inference output sorted by predicted I | + Predicted_I_value, Uncertainty_eV, I_Bragg |
| `Geant4_Batch_Targets_Top50.csv` | Geant4 simulation targets | + Structural_Group, AI_Predicted_I_eV |

## Pipeline Data Flow

```
Manual_entry.csv --> train_model_LOOCV_GPRbound.py --> train_data_cleaned.csv
                                                   --> gpr_model_final.pkl + scaler_final.pkl
                                                           |
PubChem scraping (run_overnight_scrapper_optimized.py)     |
    |                                                      |
    v                                                      v
PubChem_Night_Dataset_Optimized.csv --> run_inference.py --> Phase2_Inference_Results.csv
                                                                |
                                                                v
                                              cluster_and_sample_top50.py
                                                                |
                                                                v
                                              Geant4_Batch_Targets_Top50.csv
                                                                |
                                                                v
                                              geant4_batch_automator.py
```

## PubChem Scraping

Two REST endpoints per CID:
1. `/rest/pug/compound/cid/{cid}/property/MolecularFormula,IUPACName/JSON`
2. `/rest/pug_view/data/compound/{cid}/JSON?heading=Density`

Rate limit ~5 req/sec. Optimized scraper uses `requests.Session` with retry logic and 0.22s sleep. Density is extracted via regex from deeply nested JSON using recursive `extract_strings_from_json()`.

## Conventions

- **Language**: Mixed Korean/English comments. Korean for explanatory notes, English for code identifiers and output.
- **Paths**: All scripts resolve BASE_DIR via `os.getcwd()` or `os.path.dirname(os.path.abspath(__file__))`.
- **Figures**: Named `Figure_N_Description.png`, saved at 300 DPI for journal submission.
- **Deprecated code**: `python_old/` contains earlier iterations (Auto_Learner.py, old LOOCV scripts).
- **Topological groups** used in clustering: Pure Aliphatic, Cycloaliphatic/Alkene, Aromatic, Heteroatom-Rich. Classification is based on Degree of Unsaturation (DBE) and H/C ratio in `cluster_and_sample_top50.py` and `plot_topological_ashby.py`.
- **State labels**: Seltzer (1982) did not provide phase data. States were auto-assigned (density < 0.01 → gas, else solid), then manually corrected for known room-temperature liquids and gaseous Freons. The GPR encodes State as gas=1 / non-gas=0, so liquid vs solid distinction does not affect the model.
- **Data sources in CSV**: The `Source` column in `train_data_cleaned.csv` distinguishes `Seltzer 1982` vs `Haque 1991`, enabling cross-source train/test splits via `cross_validate_seltzer_vs_haque.py`.
