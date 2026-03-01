# Physics-Informed Machine Learning for Mean Excitation Energy Prediction

> **A closed-form density correction to the Bragg Additivity Rule for mean excitation energies: implications for proton therapy range calculation.**

---

## Table of Contents

- [Background](#background)
- [The Derived Equation](#the-derived-equation)
- [How the Equation Was Derived](#how-the-equation-was-derived)
- [Project Pipeline](#project-pipeline)
- [Key Results](#key-results)
- [External Validation on Human Tissues](#external-validation-on-human-tissues)
- [Reproducing the Results](#reproducing-the-results)
- [Data Sources](#data-sources)
- [Dependencies](#dependencies)
- [Repository Structure](#repository-structure)
- [References](#references)

---

## Background

The **Mean Excitation Energy** ($I$) is the single most important material parameter in the **Bethe-Bloch formula** governing charged-particle stopping power:

$$-\left\langle \frac{dE}{dx} \right\rangle = K z^2 \frac{Z}{A} \frac{1}{\beta^2} \left[ \ln \left( \frac{2 m_e c^2 \beta^2 \gamma^2}{I} \right) - \beta^2 \right]$$

For compounds, $I$ is conventionally estimated using the **Bragg Additivity Rule**, which computes a mass-fraction-weighted logarithmic mean of elemental $I$-values:

$$\ln I_{\text{Bragg}} = \frac{\sum_i w_i \frac{Z_i}{A_i} \ln I_i}{\sum_i w_i \frac{Z_i}{A_i}}$$

This rule ignores **chemical bonding**, **molecular topology**, and **phase-state effects**, producing errors of 3--8% for complex organic compounds and polymers. In precision proton therapy, a 1% error in tissue $I$-value translates to ~0.8% range uncertainty (Andreo 2009), corresponding to millimeter-scale shifts in the Bragg peak position at typical treatment depths. Current clinical practice uses 3.5% + 1--3 mm range margins (Paganetti 2012), of which I-value uncertainty is a significant contributor. Improving I-value accuracy for human tissues directly reduces these margins, enabling tighter dose conformity and better sparing of organs at risk.

---

## The Derived Equation

We derived a closed-form **condensed-matter correction** to the Bragg Rule:

$$\boxed{I_{\text{pred}} = I_{\text{Bragg}} \left( \rho + 0.766 \right)^{1/16}}$$

where:

| Symbol | Definition | Unit |
|:---|:---|:---|
| $I_{\text{Bragg}}$ | Classical Bragg Additivity Rule estimate | eV |
| $\rho$ | Bulk density of the material | g/cm$^3$ |

The equation requires only two inputs: the **chemical formula** (to compute $I_{\text{Bragg}}$) and the **bulk density**. No atomic property tables beyond standard elemental $I$-values are needed.

**Physical interpretation:** The $(\rho + 0.766)^{1/16}$ correction captures condensed-matter effects on the electronic excitation spectrum that the Bragg Rule ignores. The 1/16 power exponent reflects the weak, logarithmic sensitivity of stopping power to material density --- consistent with the $\ln(1/I)$ dependence in the Bethe formula. For gases ($\rho \approx 0.001$), the correction factor is $\approx 0.983$; for typical organic liquids/solids ($\rho \approx 0.8$--$1.2$), it is $\approx 1.00$--$1.01$; for dense inorganics ($\rho > 5$), it reaches $\approx 1.03$--$1.05$. This matches the known physics: denser materials have stronger electron screening, which systematically increases $I$ above the Bragg estimate. The additive constant 0.766 acts as a regularization term ensuring physically meaningful corrections at low density.

**Robustness:** The 1/16 power law structure was independently discovered three times --- before data quality fixes, after data quality fixes, and after NIST cross-validation corrections --- providing strong evidence that it reflects genuine physics rather than overfitting. Bootstrap stability analysis (1,000 random 80% subsamples) confirms both constants lie within the 95% CI: $c = 0.695 \pm 0.053$ (gplearn's 0.766 within range) and $1/n = 0.0655 \pm 0.0018$ (gplearn's $1/16 = 0.0625$ within range). Furthermore, symbolic regression independently rediscovered the $(\rho + c)^{1/16}$ functional form in 67% of bootstrap runs.

---

## How the Equation Was Derived

The equation was **not assumed a priori**. It was discovered through a three-stage pipeline:

### Stage 1: Gaussian Process Regression (GPR) Model

A physics-informed GPR model was trained on **161 experimentally measured compounds** (from `train_data_cleaned_NISTupdate.csv`) using a **residual learning** strategy. Instead of predicting $I$ directly, the model learns the **correction factor** $f = I_{\text{exp}} / I_{\text{Bragg}}$, ensuring predictions remain anchored to known physics.

**Model details** (implemented in `train_model_LOOCV_GPRbound.py`):
- Kernel: Bounded Matérn($\nu = 2.5$) + WhiteKernel
- Validation: Leave-One-Out Cross-Validation (LOOCV)
- Scaling: StandardScaler on all 6 features
- Final model and scaler serialized as `gpr_model_final.pkl` and `scaler_final.pkl`

**Input features** (6 physics-derived descriptors):

| # | Feature | Description |
|---|:---|:---|
| 1 | $I_{\text{Bragg}}$ | Bragg Additivity baseline |
| 2 | $\rho$ | Bulk density (g/cm$^3$) |
| 3 | State | Gas = 1, Solid/Liquid = 0 |
| 4 | $f_H$ | Hydrogen electron fraction |
| 5 | $\bar{\chi}$ | Mean Pauling electronegativity |
| 6 | $\rho_{\text{val}}$ | Valence electron density ($\bar{V} \cdot \rho$) |

### Stage 2: SHAP Explainability Analysis

Global SHAP analysis (`SHAP.py`) using a KernelExplainer identified the **top 4 features** driving the GPR correction:

1. **Density** ($\rho$) --- dominant driver
2. **Valence Electron Density** ($\rho_{\text{val}}$)
3. **Mean Electronegativity** ($\bar{\chi}$)
4. **Hydrogen Electron Fraction** ($f_H$)

This physically confirms that the Bragg Rule's primary failure mode is its neglect of macroscopic condensed-matter effects (density, valence topology) on the electronic excitation spectrum.

### Stage 3: Symbolic Regression

The top 4 SHAP features were fed into an evolutionary symbolic regression algorithm (`SHAP_symbolic_Regression.py`, using `gplearn`) to distill the black-box GPR into a **human-readable, closed-form equation**. After 300 generations with a population of 5,000 candidate expressions, the algorithm converged to the $(\rho + 0.766)^{1/16}$ form --- a remarkably compact expression requiring only bulk density as a correction variable.

Notably, the algorithm selected **density alone** over the more complex valence electron density, demonstrating that bulk density is a sufficient proxy for the condensed-matter correction at this level of accuracy.

**Training data** (`train_data_cleaned_NISTupdate.csv`): 161 compounds spanning elements, gases, alkanes, alkenes, aromatics, halogenated compounds, polymers, inorganic oxides/halides, and biological tissues. Sources: ICRU Report 37, NIST ESTAR, Seltzer & Berger (1982), Haque & Nokjoo (1991).

**Data validation:** All 145 Seltzer (1982) compounds were cross-checked against NIST ESTAR (which implements ICRU Report 37 values). Of these, 140 matched exactly. Five corrections were applied: Nitrous oxide density (0.00483 $\to$ 0.00183 g/cm$^3$), Freon-13 density (0.93 $\to$ 0.95 g/cm$^3$), Lanthanum oxysulfide $I$ (456.2 $\to$ 421.2 eV), Polypropylene $I$ (59.2 $\to$ 56.5 eV), and Magnesium tetraborate $I$ (108.0 $\to$ 108.3 eV). This confirms that the Seltzer (1982) data are nearly identical to the current NIST/ICRU reference values and can be used as a reliable reference. The corrected dataset (`train_data_cleaned_NISTupdate.csv`) is used for model training.

---

## Project Pipeline

```
                        ┌──────────────────────────────┐
                        │ train_data_cleaned_NISTupdate │  NIST-validated training data
                        │ .csv (161 compounds)          │  (Seltzer + Haque, 5 NIST fixes)
                        └───────────┬──────────────────┘
                                    │
                    ┌───────────────▼────────────────┐
                    │  train_model_LOOCV_GPRbound.py  │  GPR training
                    └──┬────────────────────────────┘
                       │
              ┌────────▼──────────┐
              │ gpr_model_final   │
              │ .pkl + scaler_    │
              │ final.pkl         │
              └──────┬────────────┘
                     │
         ┌───────────▼───┐   ┌──────────────────────┐
         │    SHAP.py     │   │   run_inference.py    │◄── PubChem_Night_Dataset
         │ (Explainability│   │ (High-Throughput      │    _Optimized.csv
         │  Analysis)     │   │  Screening)           │
         └───────┬───────┘   └───────┬──────────────┘
                 │                   │
    ┌────────────▼──────────┐  ┌─────▼──────────────────┐
    │ SHAP_symbolic_        │  │ Phase2_Inference_       │
    │ Regression.py         │  │ Results.csv             │
    │ ──────────────────    │  │ (560+ candidates ranked │
    │ Discovers equation:   │  │  by predicted I-value)  │
    │ I = I_Bragg *         │  └─────┬──────────────────┘
    │ (ρ + 0.766)^(1/16)   │        │
    └────────────┬──────────┘  ┌─────▼──────────────────┐
                 │             │ cluster_and_sample_     │
                 │             │ top50.py                │
                 │             │ (Stratified sampling    │
                 │             │  across topological     │
                 │             │  structural groups)     │
                 │             └─────┬──────────────────┘
                 │                   │
    ┌────────────▼──────────┐  ┌─────▼──────────────────┐
    │ plot_equation_parity  │  │ Geant4_Batch_Targets_  │
    │ .py                   │  │ Top50.csv              │
    │ (Figure 2)            │  └─────┬──────────────────┘
    └───────────────────────┘        │
                               ┌─────▼──────────────────┐
                               │ geant4_batch_automator  │
                               │ .py                     │
                               │ (Monte Carlo simulation │
                               │  with custom I-values)  │
                               └────────────────────────┘
```

---

## Key Results

### Model Performance (LOOCV over 146 compounds)

| Method | MAPE | 95% CI | RMSE (eV) | MAE (eV) | $R^2$ |
|:---|:---:|:---:|:---:|:---:|:---:|
| Classical Bragg Additivity Rule | 6.03% | [5.4, 6.6]% | 20.14 | 10.32 | 0.981 |
| Condensed-Matter Equation | **2.84%** | [2.5, 3.3]% | 6.58 | 3.58 | 0.998 |
| GPR Model (LOOCV) | **2.17%** | [1.8, 2.5]% | 4.20 | 2.37 | 0.999 |

The closed-form equation reduces Bragg Rule error by more than half, achieving **2.84% MAPE** using only chemical formula and density as inputs. The full GPR model (6 features) achieves 2.17%. All 95% confidence intervals are non-overlapping (bootstrap, $n=2000$), confirming statistical significance.

**k-fold cross-validation** confirms LOOCV is not overoptimistic: 5-fold MAPE = 2.30% $\pm$ 0.06%, 10-fold MAPE = 2.23% $\pm$ 0.04%, all within 0.13% of the LOOCV result.

**Bootstrap equation stability:** Parametric bootstrap (1,000 $\times$ 80% subsamples) yields $c = 0.695 \pm 0.053$ and $1/n = 0.0655 \pm 0.0018$, with gplearn's discovered constants ($c = 0.766$, $1/n = 1/16$) both within the 95% CI. Symbolic regression on 30 independent bootstrap samples rediscovered the $(\rho + c)^{1/16}$ structure in 20/30 runs (67%), confirming the equation is a stable attractor of the data rather than a lucky fit.

### Per-Regime MAPE Breakdown

| Regime | $N$ | Bragg | Equation | GPR |
|:---|:---:|:---:|:---:|:---:|
| Gas ($\rho < 0.01$) | 18 | 5.72% | 4.90% | 4.33% |
| Organic/Light ($0.01 \leq \rho \leq 2$) | 88 | 4.22% | 2.36% | 2.03% |
| Heavy Inorganic ($\rho > 2$) | 40 | 10.16% | 2.96% | 1.49% |
| Condensed-phase only | 128 | 6.07% | 2.55% | 1.86% |

### Cross-Source Validation (Train: Seltzer 1982 → Test: Haque 1991)

The model was trained exclusively on Seltzer (1982) data and tested on the completely held-out Haque (1991) gas/liquid phase-pair dataset (16 compounds):

| Method | Haque Test MAPE |
|:---|:---:|
| Bragg Additivity Rule | 6.62% |
| Condensed-Matter Equation | 5.12% |
| GPR Model | **4.35%** |

---

## External Validation on Human Tissues

The equation was derived entirely from molecular compounds (Seltzer 1982 + Haque 1991). It was then applied --- **without retraining** --- to 27 NIST/ICRU tissue compositions it had never seen. This is the primary external validation for clinical relevance.

### Equation Performance on Unseen Tissues

| Method | Tissue MAPE |
|:---|:---:|
| Bragg Additivity Rule | 6.26% |
| **Condensed-Matter Equation** | **3.21%** |

The equation halves the Bragg Rule error on tissues, demonstrating that the density correction discovered from molecular data generalizes to multi-element biological mixtures.

### Per-Tissue Results (Selected)

| Tissue | $I_{\text{ICRU}}$ (eV) | $I_{\text{Equation}}$ (eV) | Error |
|:---|:---:|:---:|:---:|
| A-150 Phantom | 65.1 | 64.8 | 0.4% |
| Adipose Tissue | 63.2 | 62.5 | 1.1% |
| Bone, Compact | 91.9 | 90.4 | 1.6% |
| Bone, Cortical | 106.4 | 103.4 | 2.8% |
| Blood | 75.2 | 72.3 | 3.9% |
| Brain | 73.3 | 70.6 | 3.7% |
| Muscle, Skeletal | 75.3 | 72.4 | 3.8% |
| Soft Tissue (ICRP) | 72.3 | 70.0 | 3.2% |
| Water, Liquid | 75.0 | 71.5 | 4.7% |

### Proton Range Error Implications

Using $\Delta R / R \approx 0.8 \cdot \Delta I / I$ (Andreo 2009), the equation's 3.21% tissue MAPE translates to approximately **5 mm range uncertainty at 20 cm depth** --- a meaningful improvement over the Bragg Rule's ~10 mm. Further improvement to sub-millimeter accuracy requires additional tissue-specific data (see `train_model_with_tissues.py` for supplementary GPR analysis).

### ICRU 37 vs ICRU 90 Sensitivity

ICRU Report 90 (2016) changed only the carbon elemental $I$-value (78.0 $\to$ 81.0 eV) and the water compound value (75.0 $\to$ 78.0 eV). All other elemental $I$-values are identical.

| Dataset | MAPE (ICRU 37) | MAPE (ICRU 90) | $\Delta$ |
|:---|:---:|:---:|:---:|
| Training (151 compounds) | 2.89% | 3.56% | +0.66% |
| **Tissues (27 compositions)** | **3.21%** | **3.29%** | **+0.08%** |

The equation is **robust** to the ICRU version choice for tissues (carbon is only ~10% by weight). ICRU 90 slightly reduces the systematic underestimation of soft tissue $I$-values (mean signed error: $-3.57\%$ $\to$ $-3.05\%$), but a residual ~3% bias from condensed-phase binding effects remains regardless of elemental input choice.

---

## Reproducing the Results

All scripts are standalone and should be run from the project root directory.

### 1. Train the GPR Model

```bash
python train_model_LOOCV_GPRbound.py
```

**Input:** `train_data_cleaned_NISTupdate.csv` (NIST-validated training data)
**Output:** `gpr_model_final.pkl`, `scaler_final.pkl`, `Figure_1_LOOCV_Parity_Plot_Bounded.png`

### 2. Run SHAP Explainability Analysis

```bash
python SHAP.py
```

**Input:** `train_data_cleaned.csv`, `gpr_model_final.pkl`, `scaler_final.pkl`
**Output:** `SHAP_Global_Summary.png`, console report of feature importance in eV

### 3. Discover the Topological Equation via Symbolic Regression

```bash
python SHAP_symbolic_Regression.py
```

**Input:** `train_data_cleaned.csv`
**Output:** Console output of the discovered equation and its MAPE vs. Bragg Rule

### 4. Scrape PubChem for Candidate Materials (long-running)

```bash
python run_overnight_scrapper_optimized.py
```

**Output:** `PubChem_Night_Dataset_Optimized.csv` (appended incrementally)
**Note:** Respects PubChem API rate limits (~5 req/sec). Scans CID 150001--500000.

### 5. Run Inference on Scraped Data

```bash
python run_inference.py
```

**Input:** `PubChem_Night_Dataset_Optimized.csv`, `gpr_model_final.pkl`, `scaler_final.pkl`
**Output:** `Phase2_Inference_Results.csv` (all candidates ranked by predicted $I$-value)

### 6. Select Top 50 Candidates for Geant4

```bash
python cluster_and_sample_top50.py
```

**Input:** `PubChem_Night_Dataset_Optimized.csv`
**Output:** `Geant4_Batch_Targets_Top50.csv` (stratified across 4 topological groups)

### 7. Cross-Source Validation (Seltzer → Haque)

```bash
python cross_validate_seltzer_vs_haque.py
```

**Input:** `train_data_cleaned_NISTupdate.csv` (split by `Source` column)
**Output:** `Figure_Cross_Validation_Seltzer_vs_Haque.png` (dual-panel: parity plot + per-compound error bars)

### 8. Validate Equation on NIST Tissue Compositions

```bash
python validate_tissues_NIST.py
```

**Input:** `test/NIST_ESTAR_I_values.csv` (27 tissue compositions in `Z=1:0.101866;Z=6:0.100020;...` format)
**Output:** `Figure_Tissue_Validation.png`, per-tissue I-value predictions and range error analysis

### 9. GPR with Tissue Training (Supplementary)

```bash
python train_model_with_tissues.py
```

**Input:** `train_data_cleaned_NISTupdate.csv` + `test/NIST_ESTAR_I_values.csv` (174 combined compounds)
**Output:** `Figure_LOOCV_With_Tissues.png`, LOOCV results with per-tissue GPR predictions and range errors
**Note:** The GPR tissue MAPE (1.02%) is inflated by intra-class similarity among soft tissues. The equation's 3.21% on unseen tissues is the more credible external validation.

### 10. Statistical Validation (k-Fold CV, Bootstrap CI, Metrics)

```bash
python statistical_validation.py
```

**Input:** `train_data_cleaned_NISTupdate.csv`
**Output:** `Figure_Statistical_Validation.png`, k-fold CV results, bootstrap 95% CI, per-regime MAPE, GPR calibration analysis

### 11. Bootstrap Equation Stability Analysis

```bash
python bootstrap_equation_stability.py
```

**Input:** `train_data_cleaned_NISTupdate.csv`
**Output:** `Figure_Bootstrap_Equation_Stability.png`, parametric bootstrap distributions of equation constants ($c$, $1/n$), symbolic regression recovery rate across 30 independent bootstrap samples

### 12. ICRU 37 vs 90 Sensitivity Analysis

```bash
python sensitivity_ICRU37_vs_90.py
```

**Input:** `train_data_cleaned_NISTupdate.csv`, `test/NIST_ESTAR_I_values.csv`
**Output:** `Figure_ICRU37_vs_90_Sensitivity.png`, per-compound and per-tissue MAPE comparison with both ICRU versions, signed error analysis for soft tissue bias

### 13. Generate Publication Figures

```bash
python plot_equation_parity.py       # Figure 2: Equation parity plot
python plot_topological_ashby.py     # Figure 3: Topological Ashby map
```

### 14. Run Geant4 Batch Simulation

```bash
python geant4_batch_automator.py
```

**Requires:** A compiled Geant4 application. Edit `GEANT4_EXECUTABLE` in the script.

---

## Data Sources

| Source | Description | Usage |
|:---|:---|:---|
| **ICRU Report 37** | Stopping powers for protons and alpha particles | $I$-values for standard compounds and tissues |
| **ICRU Reports 44, 46** | Tissue compositions and stopping powers | Tissue $I$-value reference data |
| **NIST ESTAR** | Electron stopping power database | Elemental $I$-values, compounds, and 27 tissue compositions for external validation |
| **Seltzer & Berger (1982)** | Collision stopping power evaluation | Primary source for 130+ compounds (validated against NIST ESTAR; nearly identical to ICRU values) |
| **Haque & Nokjoo (1991)** | Stopping power for alpha particles in organics | Gas/liquid phase pairs for phase-effect study |
| **PubChem REST API** | Molecular formula + density | High-throughput screening candidates |

---

## Dependencies

```
numpy
pandas
scikit-learn
matplotlib
joblib
shap
gplearn
requests
tqdm
```

---

## Repository Structure

```
.
├── train_model.py                     # Basic GPR training (no CV)
├── train_model_LOOCV.py               # GPR with LOOCV
├── train_model_LOOCV_GPRbound.py      # GPR with bounded kernel + LOOCV (final)
├── make_dataset.py                    # Generate initial training data from literature
├── engineering.py                     # Feature engineering for PubChem data
├── SHAP.py                            # Global + local SHAP analysis
├── SHAP_symbolic_Regression.py        # Evolutionary symbolic regression
├── run_inference.py                   # Batch inference on PubChem candidates
├── pubchem.py                         # PubChem CID scraper (basic)
├── run_overnight_scrapper.py          # Long-running scraper
├── run_overnight_scrapper_optimized.py # Session-based optimized scraper
├── run_overnight_scrapper_filterHCratio1.9.py # Filtered scraper (H/C > 1.9)
├── cluster_and_sample_top50.py        # Topological clustering + stratified sampling
├── cross_validate_seltzer_vs_haque.py # Cross-source validation (train Seltzer, test Haque)
├── validate_tissues_NIST.py           # Equation validation on 27 NIST tissue compositions
├── train_model_with_tissues.py        # GPR LOOCV on 174 compounds (molecular + tissues)
├── sensitivity_ICRU37_vs_90.py        # ICRU 37 vs 90 sensitivity analysis (C: 78→81 eV)
├── statistical_validation.py          # k-fold CV, bootstrap CI, metrics, GPR calibration
├── bootstrap_equation_stability.py   # Parametric + symbolic bootstrap stability analysis
├── geant4_batch_automator.py          # Geant4 macro generation + batch runner
├── plot_equation_parity.py            # Figure 2: Equation parity plot
├── plot_topological_ashby.py          # Figure 3: Topological Ashby map
├── Manual_entry.csv                   # Raw training data (with missing values)
├── train_data_cleaned.csv             # Cleaned training data (original Seltzer values)
├── train_data_cleaned_NISTupdate.csv  # NIST-validated training data (5 corrections, used for training)
├── gpr_model_final.pkl                # Serialized GPR model
├── scaler_final.pkl                   # Serialized StandardScaler
├── PubChem_Night_Dataset_Optimized.csv # Scraped PubChem candidates
├── Phase2_Inference_Results.csv       # Full inference results
├── Geant4_Batch_Targets_Top50.csv     # Selected Geant4 simulation targets
├── plan/                              # Submission roadmaps and review simulations
├── python_old/                        # Deprecated earlier iterations
├── test/NIST_ESTAR_I_values.csv        # NIST ESTAR reference data (278 materials, incl. 27 tissues)
└── test/                              # DFT search results and notes
```

---

## References

1. Seltzer, S.M. & Berger, M.J. (1982). *Evaluation of the collision stopping power of elements and compounds for electrons and positrons.* NBSIR 82-2550.
2. Haque, A.K.F. & Nokjoo, M.R. (1991). *Stopping power for alpha particles in organic liquids and vapours.*
3. ICRU Report 37 (1984). *Stopping Powers for Electrons and Positrons.*
4. ICRU Report 90 (2014). *Key Data for Ionizing-Radiation Dosimetry.*
5. Powers, D. (1980). *Influence of molecular structure on stopping power of chemical species for He+ ions.*
6. Thwaites, D.I. (1983). *Bragg's Rule of Stopping Power Additivity: A Compilation and Summary of Results.*
7. Thwaites, D.I. (1987). *Review of stopping powers in organic materials.*
8. Andreo, P. (2009). *On the clinical spatial resolution achievable with protons and heavier charged particle radiotherapy beams.* Phys. Med. Biol. 54, N205.
9. Paganetti, H. (2012). *Range uncertainties in proton therapy and the role of Monte Carlo simulations.* Phys. Med. Biol. 57, R99.
10. Kamakura, S. et al. (2006). *Mean excitation energies for the stopping power of atoms and molecules evaluated from oscillator-strength spectra.* J. Appl. Phys. 100, 064905.

---

*This project is part of ongoing PhD research in laser-plasma and nuclear physics, targeting publication in Physics in Medicine & Biology (PMB).*
