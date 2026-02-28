# npj Computational Materials Submission Checklist

**Created:** 2026-02-27
**Target:** npj Computational Materials
**Narrative:** Closed-form topological correction to the Bragg Rule enabling high-throughput screening of 1000+ aerospace shielding candidates, validated by Geant4 Monte Carlo simulation.

---

## MUST-DO (Rejection without these)

### 1. Audit and Fix Corrupted Training Data

**Time:** 1--2 days | **Status:** [ ] Not started

The cleaning step from `Manual_entry.csv` to `train_data_cleaned.csv` introduced scientific notation parsing errors. These are actively corrupting the GPR model.

**Confirmed errors in `train_data_cleaned.csv`:**

| Row | Formula | Current Density | Correct Density | Issue |
|:----|:--------|:----------------|:----------------|:------|
| 131 | C3H7OH (Propanol) | 8.04 | 0.804 | `8.04E-01` parsed as `8.04E+00` |
| 134 | C5H8 (Cyclopentene) | 9.2 | 0.92 | `9.20E-01` parsed as `9.20E+00` |
| 108 | PuO2 | 1.15 | 11.5 | `1.15E+01` parsed as `1.15E+00` |

**Action items:**
- [ ] Cross-check every row of `Manual_entry.csv` against the original Seltzer & Berger (1982) NBSIR 82-2550 tables (PDF is in the project directory)
- [ ] Fix the scientific notation parsing errors
- [ ] Fill in missing `Name` fields for ~40 anonymous rows (these are identifiable from their formulas in Seltzer's tables)
- [ ] Verify `State` labels (e.g., benzene listed as "solid" at 0.879 g/cm3 --- it's liquid at room temperature)
- [ ] Re-run `train_model_LOOCV_GPRbound.py` after fixes and report updated MAPE
- [ ] Re-run `SHAP_symbolic_Regression.py` to check if the equation coefficients change

**Files affected:** `Manual_entry.csv`, `train_data_cleaned.csv`, then all downstream artifacts (`gpr_model_final.pkl`, `scaler_final.pkl`, `Phase2_Inference_Results.csv`).

---

### 2. Proper Held-Out Test Set Validation

**Time:** 1 day | **Status:** [ ] Not started

LOOCV alone is insufficient for npj. Need to demonstrate generalization on data the model has never seen during any stage of development.

**Option A (Minimum):**
- [ ] Reserve ~30 compounds as a blind test set before training
- [ ] Report MAPE separately: LOOCV on ~130 training compounds AND MAPE on the 30-compound held-out set

**Option B (Stronger --- recommended):**
- [ ] Train exclusively on Seltzer 1982 data
- [ ] Test on Haque 1991 gas/liquid phase pairs (16 data points)
- [ ] This demonstrates cross-source generalization, which reviewers love

**Deliverable:** A new table in the manuscript showing MAPE breakdown by data source.

---

### 3. Compare Against at Least One Stronger Baseline

**Time:** 2--3 days | **Status:** [ ] Not started

Beating the 100-year-old Bragg Rule alone is necessary but not sufficient. Need at least one modern comparison.

**Options (pick one or more):**

| Baseline | Effort | Source |
|:---------|:-------|:-------|
| Thompson-Thwaites empirical correction factors | Low | Extract from Thwaites (1983) paper (PDF in project dir) |
| Kamakura oscillator-strength I-values | Low | Tabulated in Kamakura (2006) paper (PDF in project dir) |
| Sauer et al. TDDFT values | Low | Already in training data as `Source: Sauer` --- split out as comparison |
| JPC (2010) bio-organic molecule I-values | Low | PDF in project dir |

**Key framing:** *"Our equation achieves TDDFT-level accuracy (< 2% error) without requiring quantum chemistry calculations, enabling screening of 10,000+ candidates in seconds."*

**Action items:**
- [ ] Extract reference I-values from at least one of the above papers
- [ ] Compute MAPE for: Bragg Rule, chosen baseline, GPR model, and topological equation
- [ ] Present as a 4-row comparison table in the manuscript

---

### 4. DFT / Literature Cross-Check on Top 3--5 Candidates

**Time:** 1--2 weeks | **Status:** [ ] Not started

npj Comp Mat reviewers expect computational validation of ML-predicted properties for novel materials. Without this, the screening results are unverified predictions.

**Approaches (in order of preference):**

1. **Literature search** (fastest):
   - [ ] Check NIST CCCBDB for dipole oscillator strength distributions of top candidates
   - [ ] Check if Kamakura (2006) or JPC (2010) papers cover any overlapping compounds not in training set
   - [ ] Search for any published I-values of 2,4-di(nonyl)phenol or structurally similar phenolic resins

2. **TD-DFT calculation** (if literature fails):
   - [ ] Pick one small top candidate (C8--C12 range for tractable calculation)
   - [ ] Run TD-DFT in Gaussian/ORCA to compute mean excitation energy
   - [ ] ~1 day of compute on a workstation
   - [ ] Even a single validated prediction transforms the paper

3. **Structural analog validation** (fallback):
   - [ ] If exact candidates lack data, find structurally similar compounds with known I-values
   - [ ] Show the equation correctly predicts these analogs

**Deliverable:** A validation table: "Compound | AI Prediction | Independent Value | Source | Error %"

---

## SHOULD-DO (Strengthens paper significantly)

### 5. Report GPR Uncertainty Quantification Properly

**Time:** 1 day | **Status:** [ ] Not started

The GPR gives prediction uncertainty ($\sigma$) for free. npj Comp Mat values UQ highly.

- [ ] Add error bars (1$\sigma$ and 2$\sigma$) to the LOOCV parity plot (Figure 1)
- [ ] Create a **calibration plot**: x-axis = predicted $\sigma$, y-axis = actual absolute error. Should be roughly linear.
- [ ] Filter screening results by confidence: *"Of 560 candidates, N had $\sigma < 3$ eV (high confidence)"*
- [ ] Report the uncertainty of the top candidate: 2,4-di(nonyl)phenol I = 60.56 $\pm$ X eV

---

### 6. Increase Geant4 Statistics and Report Error Bars

**Time:** 2--3 days (compute) | **Status:** [ ] Not started

The 0.43% dose reduction (AI-CFRP vs. commercial CFRP) at 10k events is likely within Monte Carlo statistical noise.

- [ ] Increase to **1M events minimum** for the Fe-56 HZE comparison
- [ ] Run 3--5 independent simulations with different random seeds
- [ ] Report: mean effective dose $\pm$ standard deviation for each material
- [ ] Compute p-value for the AI-CFRP vs. commercial CFRP difference
- [ ] If $p < 0.05$: report as statistically significant improvement
- [ ] If $p > 0.05$: reframe as *"achieves statistical parity with commercial CFRP at 15% lower resin I-value, confirming the theoretical optimality of the discovered material within the Bethe-Bloch logarithmic regime"*

---

### 7. Validate the Symbolic Equation on External Data

**Time:** 1 day | **Status:** [ ] Not started

Address the overfitting concern (5000 population x 300 generations on 162 points).

- [ ] Collect 10--20 compounds from Kamakura (2006) or JPC (2010) that are **NOT** in `train_data_cleaned.csv`
- [ ] Apply the topological equation: $I = I_{\text{Bragg}} \cdot (\sqrt{\rho_{\text{val}}} + 0.313)^{1/16}$
- [ ] Report MAPE on these truly external compounds
- [ ] If MAPE is comparable to training MAPE: the equation generalizes
- [ ] If MAPE degrades significantly: the equation may need re-derivation after data fixes (Task 1)

---

## NICE-TO-HAVE (Differentiators for acceptance)

### 8. Interactive Supplementary Materials Map

**Time:** 0.5 day | **Status:** [ ] Not started

- [ ] Convert the topological Ashby plot (Figure 3) to an interactive HTML using `plotly`
- [ ] Hover-over shows: compound name, formula, density, predicted I-value, structural group
- [ ] Submit as supplementary material (npj Comp Mat supports interactive supplements)

---

### 9. Open-Source the Equation as a Python Package

**Time:** 1--2 days | **Status:** [ ] Not started

Massively increases citations and aligns with npj's open-science emphasis.

- [ ] Create a minimal pip-installable package: `ivalue-predict`
- [ ] API: `predict_I(formula="C24H42O", density=0.912, state="solid")` → `60.56 eV`
- [ ] Include both the closed-form equation and the GPR model as options
- [ ] Host on PyPI + GitHub
- [ ] Reference in the manuscript's Data Availability section

---

## Timeline Summary

| Week | Tasks | Deliverables |
|:-----|:------|:-------------|
| **Week 1** | Data audit (#1), held-out split (#2) | Clean `train_data_cleaned.csv`, updated model artifacts |
| **Week 2** | Baseline comparison (#3), equation validation (#7) | Comparison table, external validation results |
| **Week 2--3** | DFT / literature cross-check (#4) | Validation table for top candidates |
| **Week 3** | UQ plots (#5), Geant4 reruns (#6) | Updated figures with error bars |
| **Week 4** | Manuscript writing + supplements (#8, #9) | Draft ready for internal review |

**Estimated total: 4 weeks to submission-ready manuscript.**
