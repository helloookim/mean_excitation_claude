# Physics-Informed Machine Learning for Mean Excitation Energy Prediction and Radiation Shielding Material Discovery

> **Inverse design of next-generation aerospace shielding composites via a non-local topological correction to the Bragg Additivity Rule.**

---

## Table of Contents

- [Background](#background)
- [The Derived Equation](#the-derived-equation)
- [How the Equation Was Derived](#how-the-equation-was-derived)
- [Project Pipeline](#project-pipeline)
- [Key Results](#key-results)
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

This rule ignores **chemical bonding**, **molecular topology**, and **phase-state effects**, producing errors of 3--8% for complex organic compounds and polymers. In precision proton therapy, a 5% error in tissue $I$-value translates to millimeter-scale shifts in the Bragg peak position, risking damage to critical organs. In space radiation shielding, accurate $I$-values are essential for designing lightweight structural composites that minimize crew dose from Galactic Cosmic Rays (GCR) and High-Z/Energy (HZE) particles.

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

**Robustness:** The 1/16 power law structure was independently discovered twice --- once before and once after correcting data quality issues (density parsing errors and phase label fixes) --- providing strong evidence that it reflects genuine physics rather than overfitting.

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

### Model Performance (LOOCV over 161 compounds)

| Method | MAPE |
|:---|:---:|
| Classical Bragg Additivity Rule | 6.04% |
| Condensed-Matter Equation | **2.80%** |
| GPR Model (LOOCV) | **2.20%** |

The GPR model reduces error by **3.84 percentage points** over the Bragg Rule. The closed-form equation achieves **2.80% MAPE** --- within 0.6pp of the full GPR --- using only chemical formula and density as inputs.

### Cross-Source Validation (Train: Seltzer 1982 → Test: Haque 1991)

The model was trained exclusively on Seltzer (1982) data and tested on the completely held-out Haque (1991) gas/liquid phase-pair dataset (16 compounds):

| Method | Haque Test MAPE |
|:---|:---:|
| Bragg Additivity Rule | 6.62% |
| Condensed-Matter Equation | 5.08% |
| GPR Model | **4.32%** |

### Material Discovery (Phase 2)

High-throughput screening of **560+** organic compounds from PubChem identified the top shielding candidate:

- **2,4-di(nonyl)phenol** (C$_{24}$H$_{42}$O): predicted $I = 60.56$ eV, $\rho = 0.912$ g/cm$^3$
  - 5.5% lower $I$-value than standard polyethylene (57.4 eV baseline vs. resin-class materials at ~72 eV)
  - Aromatic ring provides radiation hardening (radical scavenging)
  - Viable precursor for epoxy/phenolic resin synthesis

### Geant4 Monte Carlo Validation

Under equal areal density ($5.0$ g/cm$^2$) conditions simulating spacecraft hull shielding:

| Scenario | AI-CFRP vs. Aluminum | AI-CFRP vs. Commercial CFRP |
|:---|:---:|:---:|
| GCR Protons (100k events) | Comparable (~1.3% less) | Marginally better |
| **HZE Fe-56 ions (1 GeV/n)** | **-6.24% effective dose** | **-0.43% effective dose** |

The 0.43% improvement over commercial CFRP ($I = 72$ eV) represents the **theoretical global optimum** within the mechanical constraints of 65:35 fiber-to-resin ratio, limited by the logarithmic sensitivity of the Bethe formula and the 65% carbon fiber dilution effect.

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

**Input:** `train_data_cleaned.csv` (split by `Source` column)
**Output:** `Figure_Cross_Validation_Seltzer_vs_Haque.png` (dual-panel: parity plot + per-compound error bars)

### 8. Generate Publication Figures

```bash
python plot_equation_parity.py       # Figure 2: Equation parity plot
python plot_topological_ashby.py     # Figure 3: Topological Ashby map
```

### 9. Run Geant4 Batch Simulation

```bash
python geant4_batch_automator.py
```

**Requires:** A compiled Geant4 application. Edit `GEANT4_EXECUTABLE` in the script.

---

## Data Sources

| Source | Description | Usage |
|:---|:---|:---|
| **ICRU Report 37** | Stopping powers for protons and alpha particles | $I$-values for standard compounds and tissues |
| **NIST ESTAR** | Electron stopping power database | Elemental $I$-values and select compounds |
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
├── python_old/                        # Deprecated earlier iterations
├── test/NIST_ESTAR_I_values.csv        # NIST ESTAR reference data (278 materials)
└── test/                              # DFT search results and notes
```

---

## References

1. Seltzer, S.M. & Berger, M.J. (1982). *Evaluation of the collision stopping power of elements and compounds for electrons and positrons.* NBSIR 82-2550.
2. Haque, A.K.F. & Nokjoo, M.R. (1991). *Stopping power for alpha particles in organic liquids and vapours.*
3. ICRU Report 37 (1984). *Stopping Powers for Electrons and Positrons.*
4. Powers, D. (1980). *Influence of molecular structure on stopping power of chemical species for He+ ions.*
5. Thwaites, D.I. (1983). *Bragg's Rule of Stopping Power Additivity: A Compilation and Summary of Results.*
6. Thwaites, D.I. (1987). *Review of stopping powers in organic materials.*

---

*This project is part of ongoing PhD research in laser-plasma and nuclear physics, targeting Tier 1 journal publication (Nature Communications, Science Advances, npj Computational Materials).*
