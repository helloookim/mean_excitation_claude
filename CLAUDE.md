# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

See `README.md` for the full scientific context, derived equation, pipeline diagram, and results.

## Project Overview

Physics-informed ML project predicting **Mean Excitation Energy (I-value)** to discover optimal radiation shielding materials. A GPR model learns a correction factor to the Bragg Additivity Rule, and symbolic regression distilled it into a closed-form equation:

```
I_pred = I_Bragg * (density + 0.766)^(1/16)
```

Only two inputs needed: chemical formula (for I_Bragg) and bulk density. The 1/16 exponent was independently discovered three times (before data quality fixes, after data quality fixes, and after NIST cross-validation corrections on 2026-02-28), confirming it is genuine physics rather than a data artifact.

Training data: 161 compounds from Seltzer & Berger (1982) and Haque & Nokjoo (1991) in `train_data_cleaned_NISTupdate.csv`. Extended pipeline: 174 compounds (161 molecular + 28 NIST tissue compositions) in `train_model_with_tissues.py`.

**Data validation:** Seltzer (1982) I-values and densities were cross-checked against NIST ESTAR (ICRU Report 37). Of 145 Seltzer compounds, 140 match exactly. Five corrections were applied in `train_data_cleaned_NISTupdate.csv`: Nitrous oxide density (0.00483→0.00183), Freon-13 density (0.93→0.95), Lanthanum oxysulfide I-value (456.2→421.2 eV), Polypropylene I-value (59.2→56.5 eV), Magnesium tetraborate I-value (108.0→108.3 eV). The original `train_data_cleaned.csv` is preserved for reproducibility.

## Repository

GitHub: https://github.com/helloookim/mean_excitation_claude.git

**Not tracked (`.gitignore`):** `*.pdf` (copyrighted papers), `*.xlsx` (including `I_comparison/*.xlsx`), `*.pkl` (regenerate via `train_model_LOOCV_GPRbound.py`), `python_old/` (deprecated), intermediate PubChem scraping CSVs (`PubChem_*_Raw.csv`), `.claude/`.

## Running Scripts

All scripts are standalone Python files. Run from the project root.

```bash
# Core pipeline
python make_dataset.py                          # Generate initial training data from literature
python train_model_LOOCV_GPRbound.py            # Train GPR + LOOCV, saves .pkl artifacts
python SHAP.py                                  # SHAP explainability on saved model
python SHAP_symbolic_Regression.py              # Discover correction equation (gplearn)

# Screening pipeline
python run_overnight_scrapper_optimized.py       # Scrape PubChem (long-running, 0.22s/req)
python run_inference.py                          # Batch predict I-values for scraped data
python cluster_and_sample_top50.py               # Select diverse top-50 for Geant4
python geant4_batch_automator.py                 # Geant4 batch runner (needs compiled app)

# Validation & analysis
python cross_validate_seltzer_vs_haque.py         # Train Seltzer-only, predict Haque (cross-source)
python validate_tissues_NIST.py                   # Equation validation on 27 NIST tissue compositions
python train_model_with_tissues.py                # GPR LOOCV on 174 compounds (molecular + tissues)
python sensitivity_ICRU37_vs_90.py                # ICRU 37 vs 90 sensitivity (C: 78→81 eV)
python statistical_validation.py                  # k-fold CV, bootstrap CI, metrics, calibration
python compare_seltzer_nist.py                    # Cross-check Seltzer data against NIST ESTAR
python find_nist_only.py                          # Find NIST compounds not in training set

# Figures
python plot_equation_parity.py                   # Figure 2: equation parity plot
python plot_topological_ashby.py                 # Figure 3: topological Ashby map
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
- `validate_tissues_NIST.py` (uses `atomic_db_by_Z` indexed by atomic number, includes Ce Z=58)
- `train_model_with_tissues.py` (uses both formula-based and Z:wt-based feature extractors, includes Ce Z=58)

The 6 GPR input features computed by `calculate_features()`:

1. **I_Bragg** -- mass-fraction-weighted log-mean of elemental I-values
2. **Density** (g/cm3)
3. **State Code** -- Gas=1, Solid/Liquid=0
4. **H-Electron Fraction** -- hydrogen's Z/A contribution relative to total
5. **Mean Electronegativity** -- atom-count-weighted Pauling value
6. **Valence Electron Density** -- (mean valence electrons per atom) * density

Note: The closed-form equation only uses features 1 and 2 (I_Bragg and Density). The GPR uses all 6.

## Key Data Files

| File | Description | Columns |
|:---|:---|:---|
| `Manual_entry.csv` | Raw training data (some missing densities/states) | Name, Formula, State, Density, I_exp, Source |
| `train_data_cleaned.csv` | Cleaned training data (161 compounds, phase-corrected) | Same as above, gaps filled |
| `train_data_cleaned_NISTupdate.csv` | NIST-validated training data (5 corrections applied) | Same as above, used for training |
| `test/NIST_ESTAR_I_values.csv` | NIST ESTAR reference data (278 materials) | matno, Name, Type, Density, I, Composition |
| `gpr_model_final.pkl` | Serialized GPR model (joblib, gitignored) | -- |
| `scaler_final.pkl` | Serialized StandardScaler (joblib, gitignored) | -- |
| `PubChem_Night_Dataset_Optimized.csv` | Scraped candidates | CID, Name, Formula, Density |
| `Phase2_Inference_Results.csv` | Inference output sorted by predicted I | + Predicted_I_value, Uncertainty_eV, I_Bragg |
| `Geant4_Batch_Targets_Top50.csv` | Geant4 simulation targets | + Structural_Group, AI_Predicted_I_eV |
| `I_comparison/*.xlsx` | Literature I-values for baseline comparison (gitignored) | Name, Formula, State, Density, I_value, Source |
| `Figure_Tissue_Validation.png` | Equation vs Bragg parity on 27 NIST tissues | -- |
| `Figure_LOOCV_With_Tissues.png` | GPR LOOCV on 174 combined compounds, per-tissue bars | -- |
| `Figure_ICRU37_vs_90_Sensitivity.png` | 3-panel ICRU sensitivity (shift vs C%, tissue errors, soft tissue bias) | -- |
| `Figure_Statistical_Validation.png` | 4-panel: LOOCV parity, per-regime MAPE, GPR calibration, residuals | -- |

## Pipeline Data Flow

```
Manual_entry.csv --> train_model_LOOCV_GPRbound.py --> train_data_cleaned_NISTupdate.csv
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
- **Deprecated code**: `python_old/` contains earlier iterations (gitignored, not on GitHub).
- **Topological groups** used in clustering: Pure Aliphatic, Cycloaliphatic/Alkene, Aromatic, Heteroatom-Rich. Classification is based on Degree of Unsaturation (DBE) and H/C ratio in `cluster_and_sample_top50.py` and `plot_topological_ashby.py`.
- **State labels**: Seltzer (1982) did not provide phase data. States were auto-assigned (density < 0.01 → gas, else solid), then manually corrected for known room-temperature liquids and gaseous Freons. The GPR encodes State as gas=1 / non-gas=0, so liquid vs solid distinction does not affect the model.
- **Data sources in CSV**: The `Source` column in `train_data_cleaned.csv` distinguishes `Seltzer 1982` vs `Haque 1991`, enabling cross-source train/test splits via `cross_validate_seltzer_vs_haque.py`.

## Publication Status & Submission Roadmap

**Target journal:** Physics in Medicine & Biology (PMB, IOP) — JCR Q1, Radiology/Nuclear Medicine/Medical Imaging (rank ~42/212, percentile 79.2%). Backup: Medical Physics. Previous target (npj Computational Materials) deprioritized in favor of proton therapy narrative.

**Proton therapy pivot (2026-02-28):** Analysis in `plan/Proton_Therapy_Pivot_Analysis.md`. Clinical angle (proton range uncertainty from I-value errors) is stronger than space shielding narrative. Estimated 60-70% acceptance probability at PMB vs 30-40% at npj CompMat.

**Equation robustness (confirmed 2026-02-28):** The symbolic equation `(rho + 0.766)^(1/16)` was re-derived on `train_data_cleaned_NISTupdate.csv` and reproduced identically (same constant, same exponent, MAPE 2.84% vs 2.80% on original data). This is the third independent confirmation.

**Data consistency fix (2026-02-28):** All active scripts corrected to read `train_data_cleaned_NISTupdate.csv`. Fixed: `SHAP_symbolic_Regression.py`, `cross_validate_seltzer_vs_haque.py`, `SHAP.py`, `plot_equation_parity.py`. Only legacy scripts (`train_model.py`, `train_model_LOOCV.py`) still reference the old file.

**Cross-source validation (2026-02-28, NIST-corrected data):** Train on Seltzer (133 compounds) → predict Haque (16 held-out compounds): Bragg MAPE 6.62%, Topological Equation MAPE 5.12%, GPR MAPE 4.35%.

**Tissue validation — Phase 0 GO (2026-03-01):**
- **Primary result (equation on unseen tissues):** `validate_tissues_NIST.py` applies the equation to 27 NIST tissue compositions the model never saw during training. Bragg MAPE 6.26%, **Equation MAPE 3.21%** → GO for PMB (< 4% threshold). This is the genuine generalization proof.
- **Supplementary result (GPR LOOCV with tissues):** `train_model_with_tissues.py` trains GPR on 174 combined compounds (161 molecular + 28 tissue). Tissue MAPE 1.02%. **Caveat:** This result is inflated because soft tissues cluster tightly in feature space (density ~1.0, I ~72-76 eV, H/C/N/O-dominated). LOOCV leaves one tissue out but keeps ~10 near-identical tissues in training — the GPR trivially interpolates. A naive baseline of predicting I=74 eV for all soft tissues would achieve ~2% MAPE. The only informative outlier is C-552 (fluorine-heavy, 5.6% error).
- **Paper structure:** Lead with the equation's 3.21% as the primary external validation. Demote GPR+tissue to supplementary "if tissue data is available, GPR further tightens predictions." If GPR tissue story is kept, needs group-LOOCV (leave out ALL soft tissues, predict from molecular-only) to be credible.

**PMB red team review:** Full simulated review with 3 reviewer archetypes and 5-phase action plan in `plan/PMB_Review_Simulation_and_ToDo.md`. 23 specific concerns mapped to action items. Phase 0 (tissue validation) completed → proceed to Phase 1 (statistical rigor).

**ICRU 37 vs 90 sensitivity (2026-03-01, addresses R1-M3):**
- `sensitivity_ICRU37_vs_90.py`: Only carbon changes (78→81 eV). All other elemental I-values identical.
- Training MAPE: 2.89% (ICRU 37) → 3.56% (ICRU 90) — equation is moderately sensitive for carbon-rich compounds.
- **Tissue MAPE: 3.21% (ICRU 37) → 3.29% (ICRU 90) — robust for tissues** (carbon only ~10% by weight).
- Soft tissue systematic underestimation: signed error -3.57% (ICRU 37) → -3.05% (ICRU 90). ICRU 90 moves predictions in correct direction for all 15 soft tissues but does not eliminate bias. Residual ~3% undershoot reflects condensed-phase binding effects beyond the Bragg Rule.
- ICRU 37 elemental I-values (Z=1-92) freely available from [NIST Table 1](https://physics.nist.gov/PhysRefData/XrayMassCoef/tab1.html).

**Statistical validation (2026-03-01, addresses R3-M1, R3-m1, R3-M5, R1-M4):**
- `statistical_validation.py`: k-fold CV, bootstrap 95% CI, comprehensive metrics, GPR calibration.
- k-fold CV confirms LOOCV: 5-fold 2.30%+/-0.06%, 10-fold 2.23%+/-0.04%, LOOCV 2.17% — all agree within 0.13%.
- Bootstrap 95% CI: Bragg [5.4,6.6]%, Equation [2.5,3.3]%, GPR [1.8,2.5]% — non-overlapping, statistically significant.
- GPR calibration: 77.4% within 1-sigma (expected 68.3%), 94.5% within 2-sigma (expected 95.4%) — well-calibrated.
- Per-regime: Gas 4.90%, Organic 2.36%, Heavy Inorganic 2.96% (equation). Condensed-only MAPE 2.55%.
- Full metrics: GPR R²=0.999, RMSE=4.2 eV, MAE=2.4 eV.

**Bootstrap equation stability (2026-03-01, addresses R3-M2):**
- `bootstrap_equation_stability.py`: Parametric bootstrap (1000 x 80% subsamples) + symbolic regression bootstrap (30 subsamples).
- Constant c: 0.695 +/- 0.053, 95% CI [0.603, 0.809] — gplearn's 0.766 within CI.
- Exponent 1/n: 0.0655 +/- 0.0018, 95% CI [0.0625, 0.0694] — gplearn's 1/16 = 0.0625 within CI.
- Symbolic regression: 20/30 runs (67%) independently rediscovered sqrt(sqrt(sqrt(sqrt(density + c)))) = (rho+c)^(1/16). All density-only equations achieve MAPE ~2.84-2.92%.
- **Verdict: STABLE.** The equation structure is genuine physics, not a lucky fit.

**Remaining gaps before submission (from PMB red team review):**
1. No comparison against modern baselines (Thwaites 1983, Kamakura 2006, Sauer bond corrections) — only Bragg Rule
2. ~~No ICRU 37 vs 90 sensitivity analysis~~ **DONE** (2026-03-01)
3. ~~No uncertainty quantification (calibration plot, bootstrap stability, k-fold CV)~~ **DONE** (2026-03-01)
4. No Sternheimer density-effect connection analysis
5. Must cite DECT approaches (Wohlfahrt et al.), Matias et al. (2024) RT-TDDFT, Tan & Liu (2026)
6. ~~Per-regime MAPE breakdown~~ **DONE** (2026-03-01)
7. ~~Bootstrap stability of equation~~ **DONE** (2026-03-01)

**Reference PDFs available in `pdf/`:** Seltzer (1982), Thwaites (1983, 1987), Kamakura (2006), JPC/Sauer (2010), Sauer (1995), Matias/rival (2024), Powers (1980), Janni (1982), Jhanwar (1986), Porter (1995), Wilson (1981), Zeiss (1977), Tan & Liu (2026), NIST PRB.

**Baseline I-value extraction (in progress):** Extracted literature I-values are in `I_comparison/` as xlsx files. See section below.

## Baseline Comparison Data (`I_comparison/`)

Extracted literature I-values for baseline comparison (Phase 1 of submission roadmap). These are gas-phase molecular I-values from independent ab initio / oscillator-strength calculations — NOT from our training data.

| File | Source | Compounds | Notes |
|:---|:---|:---:|:---|
| `Kamajura(2006).xlsx` | Kamakura et al. (2006) oscillator-strength spectra | 23 | Small molecules + C60, SF6. **FIX NEEDED:** HCl entry has I/Z=8.11 eV (from Table II, column 3) instead of I=146 eV (column 2). The paper reports both I and I/Z; all other entries correctly use I, only HCl picked up I/Z by mistake. |
| `Bruun-Ghalbia(2010).xlsx` | Bruun-Ghalbia, Sauer & Oddershede (JPC 2010) RPA | 13 | Bio-organic molecules including CH3NH2, CH2NH, CH3SH |
| `Zeiss(1977).xlsx` | Zeiss et al. (1977) dipole oscillator strengths | 9 | Early high-quality values for N, O, H2, N2, O2, NH3, H2O, NO, N2O |

**Column format:** Name, Formula, State, Density, I_value, Source. Currently Name/State/Density are mostly empty — these are gas-phase molecules where only formula and I-value matter for comparison.

**Overlap with training set:** Many of these molecules (H2O, CH4, C2H6, C2H4, C6H6, NH3, CO2, N2O, CH3OH) also appear in the Haque (1991) gas-phase training data. When computing baseline MAPE, separate overlapping compounds (for head-to-head comparison table) from non-overlapping ones (for external validation).

**Not yet extracted (available PDFs):** Janni (1982), Jhanwar (1986), Porter (1995), Sauer (1995), Wilson (1981), Tan & Liu (2026). These contain additional I-values that can expand the baseline comparison.

## Reference PDFs (`pdf/`)

| PDF | Content | Use |
|:---|:---|:---|
| Seltzer & Berger (1982) | Primary training data source (145 compounds) | Data audit |
| Thwaites (1983) | Bragg Rule correction factors compilation | Baseline comparison |
| Thwaites (1987) | Stopping powers in organic materials review | Baseline comparison |
| Kamakura (2006) | Oscillator-strength I-values for 23 molecules | Baseline comparison (extracted → `I_comparison/`) |
| JPC/Bruun-Ghalbia (2010) | RPA I-values for bio-organic molecules | Baseline comparison (extracted → `I_comparison/`) |
| Zeiss (1977) | Dipole oscillator strength I-values | Baseline comparison (extracted → `I_comparison/`) |
| Sauer (1995) | Calculated molecular mean excitation energies | Baseline (not yet extracted) |
| Wilson (1981) | Mean excitation energy for H and C molecules | Baseline (not yet extracted) |
| Janni (1982) | Energy loss, range for 63 compounds | Baseline (not yet extracted) |
| Jhanwar (1986) | Radiation parameters for alcohols, alkenes, alkanes | Baseline (not yet extracted) |
| Porter (1995) | Additivity studies with light projectiles | Baseline (not yet extracted) |
| Tan & Liu (2026) | Proton stopping power for bioorganic compounds | Recent competitor, must cite |
| Matias/rival (2024) | RT-TDDFT for organic polymers (Scientific Reports) | Direct competitor, must cite |
| Powers (1980) | Molecular structure influence on stopping power | Discussion reference |
| Serkovic Loli (2010) | Stopping power of fluorides | Supplementary reference |
| NIST PRB | Electronic stopping power in liquid water | Reference |
| Haque & Nokjoo (1991) | Stopping power for alpha particles in organics | Cross-validation test set |

## All Scripts Must Use `train_data_cleaned_NISTupdate.csv`

After the NIST cross-validation (2026-02-27), the canonical training data is `train_data_cleaned_NISTupdate.csv`. The original `train_data_cleaned.csv` is preserved for reproducibility but must NOT be used for training or evaluation. Verify this when modifying any script:

| Script | Current File | Status |
|:---|:---|:---|
| `train_model_LOOCV_GPRbound.py` | `_NISTupdate.csv` (line 26) | OK |
| `SHAP_symbolic_Regression.py` | `_NISTupdate.csv` (line 16) | Fixed 2026-02-28 |
| `cross_validate_seltzer_vs_haque.py` | `_NISTupdate.csv` (line 43) | Fixed 2026-02-28 |
| `SHAP.py` | `_NISTupdate.csv` (line 16) | Fixed 2026-02-28 |
| `plot_equation_parity.py` | `_NISTupdate.csv` (line 14) | Fixed 2026-02-28 |
| `train_model.py` | `train_data_cleaned.csv` (line 24) | NEEDS FIX (legacy) |
| `train_model_LOOCV.py` | `train_data_cleaned.csv` (line 24) | NEEDS FIX (legacy) |
| `compare_seltzer_nist.py` | `train_data_cleaned.csv` (line 6) | OK (intentional — compares original vs NIST) |
| `find_nist_only.py` | references in comments only | OK |
