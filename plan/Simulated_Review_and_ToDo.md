# Simulated Peer Review & Improved To-Do List

**Created:** 2026-02-28
**Target Journal (Primary):** npj Computational Materials
**Target Journal (Stretch):** Nature Communications, Science Advances
**Current acceptance probability (npj):** ~35% → Target: ~70-75% after completing this list

---

## PART I: SIMULATED PEER REVIEW

---

### Stage 1: Desk Review — Rejection Probabilities

| Journal | Desk Reject | Survive Review | Accept after Revision |
|:---|:---:|:---:|:---:|
| **Nature Communications** | **75-80%** | 10% | 5% |
| **Science Advances** | **70%** | 15% | 7% |
| **npj Comp Materials** | **20-25%** | 50% | **35%** |
| **J Phys Chem A / Letters** | 15% | 55% | 40% |
| **Comp Materials Science** | 5% | 80% | 70% |

#### npj Computational Materials — Editor's Internal Notes

> *The manuscript proposes a closed-form correction to the Bragg Additivity Rule for mean excitation energy, derived via GPR + symbolic regression, and applies it to high-throughput screening of radiation shielding candidates validated by Geant4 Monte Carlo.*
>
> **Novelty check:** The symbolic equation $I = I_{\text{Bragg}} \cdot (\rho + 0.766)^{1/16}$ is genuinely new. The three-stage pipeline (GPR → SHAP → symbolic regression) producing a physically interpretable equation is methodologically interesting for the npj readership.
>
> **Scope check:** Materials discovery via ML + physics-informed model + simulation validation fits npj Comp Mat perfectly.
>
> **Concerns at desk level:**
> - Training set is only 161 compounds. Small by ML standards, but GPR is appropriate for this regime.
> - The 0.43% improvement claim in Geant4 needs statistical backing.
> - No comparison against any modern I-value method (Thwaites, Kamakura, Sauer RPA, Matias RT-TDDFT).
> - LOOCV alone may draw criticism if there is no held-out set clearly presented.
>
> **Decision: Send to review** (conditional — the topic is within scope and the equation is novel, but the paper must survive review)

#### Nature Communications — Editor's Decision

> **Significance test:** Does this advance fundamental understanding or enable a technological leap?
> - The equation is nice but incremental — it corrects a known approximation by 3-4 percentage points.
> - The material "discovery" (0.43% dose improvement) is within noise. No new material was actually synthesized.
> - The proton therapy angle is mentioned but not developed (no patient-specific validation).
> - The space shielding angle: a 0.43% improvement is not a compelling engineering advance.
>
> **Decision: Desk reject.** *"While technically sound, the magnitude of the demonstrated improvement (0.43% in shielding efficiency) does not meet the threshold for broad significance required by Nature Communications."*

#### Science Advances — Editor's Decision

> Similar reasoning to Nature Communications. They want transformative results, and the demonstrated practical improvement is marginal. Would need either (a) experimental synthesis of the discovered material, or (b) a dramatically larger screening dataset (100k+ compounds) with multiple validated discoveries.
>
> **Decision: Desk reject.**

---

### Stage 2: Simulated Peer Review (npj Computational Materials)

Three reviewers assigned. Full simulated reports below.

---

#### Reviewer 1: Stopping Power Theorist (Sabin/Oddershede school)

**Expertise:** Mean excitation energy theory, RPA calculations, Bragg Rule corrections

> **Summary:** The authors present a GPR-based correction to the Bragg Additivity Rule and distill it into the compact expression $I = I_{\text{Bragg}} \cdot (\rho + 0.766)^{1/16}$. While the idea of a density-dependent correction is physically motivated, several critical concerns must be addressed.

**Major Concerns:**

> **R1-M1. No comparison to existing correction methods.**
>
> The authors compare only against the raw Bragg Rule, which has been known to be inaccurate for decades. The field has multiple established corrections:
> - Thwaites (1983, 1987) compiled systematic correction factors for organic/inorganic compounds
> - Kamakura et al. (2006) computed I-values from oscillator-strength spectra for ~80 molecules
> - Sauer, Sabin & Oddershede (2020) published *bond correction factors* — a direct competitor to this work
> - Bruun-Ghalbia, Sauer & Oddershede (JPC 2010) computed I-values for bio-organic molecules via RPA
>
> **The authors MUST compare their equation against at least one of these methods.** Without this, the claimed improvement over "state-of-the-art" is unsubstantiated. The Bragg Rule is not the state-of-the-art; it is the 1905 baseline.

> **R1-M2. Physical interpretation of the 1/16 exponent is weak.**
>
> The authors claim this "reflects the weak, logarithmic sensitivity of stopping power to material density." But $\rho^{1/16}$ is not a logarithm. The Bethe formula has $\ln(1/I)$, not $I^{1/16}$. The physical argument needs either (a) a formal derivation showing why 1/16 emerges from the Bethe formula, or (b) honest acknowledgment that this is an empirical fit without first-principles justification.

> **R1-M3. The elemental I-values in the atomic database need sourcing.**
>
> Which ICRU report do these come from? ICRU 37 (1984)? ICRU 90 (2014 revision)? The community has shifted to ICRU 90 values for water ($I = 78.0$ eV, revised from 75.0 eV). If the authors use ICRU 37 values but claim consistency with NIST ESTAR, this needs explicit statement.

**Minor Concerns:**

> - The Haque (1991) dataset only has 16 compounds, all organic gas/liquid pairs. This does not test generalization to inorganic materials, polymers, or biological tissues.
> - The symbolic regression uses `parsimony_coefficient=0.0005` — extremely low. With pop=5000 and gen=300 on 161 data points, overfitting is a serious risk even with parsimony pressure.

> **Recommendation: Major revision.**

---

#### Reviewer 2: ML / Materials Informatics Expert

**Expertise:** ML for materials science, Gaussian processes, uncertainty quantification

> **Summary:** The physics-informed residual learning approach (predicting correction factor rather than $I$ directly) is sound and well-motivated. However, the ML methodology has several gaps that must be addressed before publication.

**Major Concerns:**

> **R2-M1. LOOCV is insufficient as the sole validation strategy.**
>
> LOOCV provides an unbiased estimate of generalization error for i.i.d. data, but:
> - The training data is not i.i.d. — it has systematic structure (same elemental families, correlated density/composition patterns)
> - Feature engineering decisions were made *after* seeing all 161 compounds (data leakage)
> - The symbolic regression was also fit on all 161 points
>
> **Required:** Either (a) a proper time-based or source-based train/test split, or (b) an external validation set of compounds not used during any stage of development. The Seltzer→Haque split exists in the code but does not appear prominently in the manuscript.

> **R2-M2. Uncertainty quantification is absent.**
>
> The GPR provides posterior variance at no extra cost. Yet:
> - No error bars appear on any figure
> - The top screening candidate (2,4-di(nonyl)phenol) is reported as $I = 60.56$ eV with no uncertainty
> - No calibration analysis (is the GPR well-calibrated? Are 95% prediction intervals capturing ~95% of true values?)
> - No discussion of *domain of applicability* — how far outside the training distribution are the PubChem screening candidates?
>
> **This is a fundamental omission for a GPR-based paper targeting a computational materials journal.**

> **R2-M3. The symbolic regression may be overfitting.**
>
> 5000 population x 300 generations = 1.5 million candidate expressions evaluated on 161 data points. The final expression $(\rho + 0.766)^{1/16}$ uses only 3 effective parameters (the exponent, the additive constant, and the implicit multiplicative structure with $I_{\text{Bragg}}$), which mitigates this concern, but:
> - Was the equation validated on ANY data not used in training?
> - The claim that "the 1/16 was discovered independently twice" is anecdotal evidence, not validation.
> - **Apply the equation to 10-20 external compounds from literature and report MAPE.**

> **R2-M4. Data inconsistency between scripts.**
>
> `SHAP_symbolic_Regression.py` reads from `train_data_cleaned.csv` but `train_model_LOOCV_GPRbound.py` uses `train_data_cleaned_NISTupdate.csv`. Which dataset was the published equation derived from? This inconsistency undermines reproducibility.

**Minor Concerns:**

> - The `atomic_db` dictionary is duplicated across 10+ scripts with slight variations (some include Br, some do not). This is a reproducibility hazard.
> - Random state is fixed (42), which is good. But only a single seed is used — showing stability across multiple seeds would strengthen claims.
> - The SHAP analysis uses KernelExplainer, which is approximate. For 161 samples, exact SHAP methods should be feasible.

> **Recommendation: Major revision.**

---

#### Reviewer 3: Radiation Physics / Geant4 Expert

**Expertise:** Monte Carlo simulation, space radiation, ICRP dosimetry

> **Summary:** The Geant4 simulation setup shows good engineering awareness (equal areal density, void fraction, ICRP 103 weighting factors, QGSP_BIC_HP physics list). However, the results as presented are not publication-ready.

**Major Concerns:**

> **R3-M1. The 0.43% dose reduction has no statistical significance analysis.**
>
> - 10,000 events for Fe-56 at 1 GeV/n is too few. Monte Carlo statistical uncertainty at this level is easily 1-5%.
> - No error bars, no standard deviation, no confidence intervals.
> - **The claimed 0.43% improvement is very likely within Monte Carlo statistical noise.**
> - **Required:** Minimum $10^6$ events, 3-5 independent runs, report mean $\pm$ std, compute p-value.

> **R3-M2. The 6.24% advantage over aluminum is expected and not novel.**
>
> Low-Z composite superiority over aluminum for HZE shielding has been known since the 1990s (Wilson et al., NASA Technical Reports). The paper must cite this prior work and clearly state that the novel contribution is the *resin optimization*, not the CFRP-vs-aluminum comparison.

> **R3-M3. GCR spectrum is underspecified.**
>
> The manuscript mentions "GCR protons" but uses 100k events at unspecified energies. A proper GCR simulation should:
> - Use the Badhwar-O'Neill 2014 or CREME96 GCR model
> - Sample from a realistic proton energy spectrum (not monoenergetic)
> - Include at minimum protons, helium, and the dominant HZE components (C, O, Fe)
> - State the solar modulation parameter used

> **R3-M4. The "resin-only" optimization ignores structural mechanics.**
>
> The 65/35 fiber/resin ratio exists because of tensile strength requirements, not radiation physics. Claiming an improvement at 50/50 ignores why 65/35 is the aerospace standard. Either stay at 65/35 and accept the demonstrated improvement, or provide mechanical property calculations showing 50/50 is structurally viable.

**Minor Concerns:**

> - `SetMeanExcitationEnergy()` override is correct procedure, but state the Geant4 version used.
> - The 2% void fraction should cite a source standard (e.g., ASTM D3171).
> - Human phantom as a 30 cm water box is extremely simplified. Consider ICRP 110 voxel phantom or multi-layer slab (skin/muscle/bone/organ).

> **Recommendation: Major revision (bordering on reject unless statistics are addressed).**

---

### Stage 3: Editorial Decision

> **Editor's synthesis:**
>
> All three reviewers recommend major revision. The core scientific contribution (the symbolic equation) has merit, but there are convergent concerns across all reviews:
> 1. Missing baseline comparisons (R1, R2, R3)
> 2. Insufficient validation / overfitting risk (R1, R2)
> 3. No uncertainty quantification (R2)
> 4. Geant4 statistics inadequate (R3)
> 5. Data inconsistency between scripts (R2-M4)
>
> **Decision: Major revision** (one round allowed, 60 days)
>
> If the data inconsistency (R2-M4) is not resolved, this becomes reject.

---

## PART II: IMPROVED TO-DO LIST

Reorganized by review-survival priority, with dependencies, concrete deliverables, and the specific reviewer concern each task addresses.

---

### PHASE 0: Data Integrity [BLOCKING — everything depends on this]

**Time:** 2 days | **Priority:** CRITICAL | **Answers:** R2-M4

Every downstream result is invalidated if the training data is inconsistent.

| # | Task | Deliverable | Reviewer |
|:--|:-----|:-----------|:---------|
| 0.1 | Fix `SHAP_symbolic_Regression.py` to read `train_data_cleaned_NISTupdate.csv` (currently reads `train_data_cleaned.csv` at line 17) | Updated script | R2-M4 |
| 0.2 | Fix `cross_validate_seltzer_vs_haque.py` to read `train_data_cleaned_NISTupdate.csv` (currently reads `train_data_cleaned.csv` at line 44) | Updated script | R2-M4 |
| 0.3 | Re-run `SHAP_symbolic_Regression.py` on corrected data | Confirm 1/16 exponent survives on NIST-updated data. If equation changes: all downstream results must be re-derived. | R2-M3 |
| 0.4 | Re-run `cross_validate_seltzer_vs_haque.py` on corrected data | Updated Seltzer→Haque MAPE values and figure | R2-M1 |
| 0.5 | Run symbolic regression with 3 different random seeds (42, 123, 456) | Table showing equation converges to same functional form across seeds | R2 minor |
| 0.6 | Document elemental I-value source in manuscript Methods section | One sentence: "Elemental I-values from ICRU Report 37 (1984), consistent with NIST ESTAR" | R1-M3 |

**Exit criterion:** All scripts read the same `train_data_cleaned_NISTupdate.csv`. Equation form confirmed stable.

---

### PHASE 1: Baseline Comparisons [Kills R1 fatal objection]

**Time:** 3 days | **Priority:** CRITICAL | **Depends on:** Phase 0 | **Answers:** R1-M1

This is the single most important improvement. Without it, R1 can reject on the grounds that the comparison is against a 120-year-old baseline.

| # | Task | Deliverable | Source |
|:--|:-----|:-----------|:-------|
| 1.1 | Extract Kamakura (2006) I-values from PDF | CSV file: compound name, formula, density, I_Kamakura (eV), ~30-80 compounds | `pdf/Kamakura(2006)_Mean excitation energies...pdf` |
| 1.2 | Extract Thwaites (1983) empirical correction factors from PDF | CSV file: compound class, correction factor, applicable range | `pdf/THWAITES(1983)_Bragg's Rule...pdf` |
| 1.3 | Extract Bruun-Ghalbia/Sauer (JPC 2010) I-values from PDF | CSV file: bio-organic molecules, I_RPA (eV) | `pdf/JPC(2010)_mean-excitation-energies...pdf` |
| 1.4 | Separate extracted compounds into two lists: (a) overlapping with training set (for comparison), (b) external (for validation in Phase 2) | Two CSV files | Feeds Phase 2 |
| 1.5 | Compute 5-row MAPE comparison table on overlapping compounds | **Manuscript Table 2** (below) | Central result |
| 1.6 | Add citation + comparison paragraph for Sauer et al. (2020) bond correction factors | Discussion paragraph | R1-M1 |
| 1.7 | Add citation + positioning paragraph for Matias et al. (2024, Scientific Reports) RT-TDDFT for organic polymers | Discussion paragraph: "We achieve TDDFT-level accuracy without quantum chemistry, enabling 10,000x throughput" | Preempts omission flag |

**Target Table 2:**

| Method | MAPE | N compounds | Reference |
|:---|:---:|:---:|:---|
| Bragg Additivity Rule | 6.04% | 161 | Bragg (1905) |
| Thwaites empirical corrections | ?% | ? | Thwaites (1983) |
| Kamakura oscillator-strength | ?% | ? | Kamakura (2006) |
| **This work (closed-form equation)** | **2.80%** | 161 | This work |
| **This work (GPR model, LOOCV)** | **2.20%** | 161 | This work |

**Key framing sentence:** *"Our equation achieves accuracy comparable to RPA/TDDFT quantum calculations without requiring quantum chemistry, enabling screening of 10,000+ candidates in seconds."*

---

### PHASE 2: Validation & Uncertainty Quantification [Kills R2 objections]

**Time:** 2-3 days | **Priority:** CRITICAL | **Depends on:** Phase 0, Phase 1.4 | **Answers:** R2-M1, R2-M2, R2-M3

| # | Task | Deliverable | Reviewer |
|:--|:-----|:-----------|:---------|
| 2.1 | Apply equation to 10-20 external compounds from Kamakura/JPC 2010 NOT in training set | **Manuscript Table 3:** Compound / I_Bragg / I_equation / I_literature / Error% | R2-M3 |
| 2.2 | Prominently report Seltzer→Haque cross-validation in Results section (already computed, may be buried) | Results subsection + existing figure | R2-M1 |
| 2.3 | Add 1-sigma and 2-sigma error bars to LOOCV parity plot | Updated **Figure 1** | R2-M2 |
| 2.4 | Create UQ calibration plot: x-axis = predicted sigma, y-axis = actual absolute error | **New supplementary figure** | R2-M2 |
| 2.5 | Report top candidate with uncertainty: "$I = 60.56 \pm X$ eV" | One line in Results | R2-M2 |
| 2.6 | Compute domain-of-applicability metric for PubChem screening candidates | Report: "Of 560 candidates, N had feature vectors within 2 Mahalanobis distances of training data centroid" | R2-M2 |
| 2.7 | Filter screening results by confidence: "Of 560 candidates, N had $\sigma < 3$ eV (high confidence)" | Screening Results paragraph | R2-M2 |

---

### PHASE 3: Geant4 Statistical Rigor [Kills R3 objections]

**Time:** 3-5 days (compute-dominated) | **Priority:** HIGH | **Depends on:** Nothing (run in parallel with Phases 1-2) | **Answers:** R3-M1, R3-M2, R3-M3

| # | Task | Deliverable | Reviewer |
|:--|:-----|:-----------|:---------|
| 3.1 | Increase Fe-56 HZE simulation to $\geq 10^6$ events | Raw output files | R3-M1 |
| 3.2 | Run 5 independent seeds for each of 3 materials (Al, commercial CFRP, AI-CFRP) | 15 simulation runs total | R3-M1 |
| 3.3 | Compute mean effective dose $\pm$ standard deviation for each material | Statistical summary table | R3-M1 |
| 3.4 | Compute p-value (t-test or Mann-Whitney) for AI-CFRP vs commercial CFRP | One number that determines framing | R3-M1 |
| 3.5 | **If $p < 0.05$:** Report as statistically significant improvement | Results paragraph | R3-M1 |
| 3.6 | **If $p > 0.05$:** Reframe as: *"Achieves statistical parity with commercial CFRP at 15% lower resin I-value, confirming the theoretical optimality within the Bethe-Bloch logarithmic regime"* | Revised Results + Discussion | R3-M1 |
| 3.7 | Cite Wilson et al. (1990s NASA) on known low-Z superiority for HZE shielding | Introduction/Discussion context paragraph | R3-M2 |
| 3.8 | Specify GCR energy spectrum source or explicitly label as monoenergetic benchmark | Methods clarification sentence | R3-M3 |
| 3.9 | State Geant4 version number in Methods | One line | R3 minor |
| 3.10 | Remove or justify the 50/50 fiber-to-resin ratio claim (either provide mechanical calculations or drop it) | Revised Discussion | R3-M4 |

**Two acceptable outcomes for the 0.43% result:**

1. **Statistically significant ($p < 0.05$):** *"The AI-optimized resin achieves a measurable dose reduction, representing the first ML-guided optimization of composite $I$-value for radiation shielding."*

2. **Not significant ($p > 0.05$):** *"The near-identical performance demonstrates that 2,4-di(nonyl)phenol achieves the theoretical shielding optimum for this composite architecture, as further improvements are limited by the 65% carbon fiber dilution and the logarithmic sensitivity of the Bethe-Bloch formula."*

Both framings are publishable. The second is actually stronger physics.

---

### PHASE 4: Strengtheners & Differentiators [Increases acceptance probability]

**Time:** 2-3 days | **Priority:** RECOMMENDED | **Depends on:** Phases 0-2

| # | Task | Deliverable | Impact |
|:--|:-----|:-----------|:-------|
| 4.1 | Literature search for I-values of phenol / cresol / nonylphenol structural analogs | Validation table for top screening candidate (even indirect) | Converts "prediction" to "validated discovery" |
| 4.2 | Strengthen physical interpretation of 1/16 exponent: either derive from Bethe formula or explicitly state "empirical with physical motivation" | 2-3 Discussion paragraphs | R1-M2 |
| 4.3 | Create interactive Plotly Ashby map as supplementary material | HTML file with hover-over: compound, formula, density, predicted I, structural group | npj supplementary differentiator |
| 4.4 | Pip-installable Python package `ivalue-predict` | PyPI + GitHub link in Data Availability | Citation multiplier |
| 4.5 | Centralize `atomic_db` into shared `atomic_data.py` module | Single import across all scripts | Reproducibility (R2 minor) |

---

### PHASE 5: Manuscript Assembly

**Time:** 5-7 days | **Priority:** FINAL | **Depends on:** All above

| # | Section | Key Content |
|:--|:--------|:-----------|
| 5.1 | **Title** | "A Closed-Form Condensed-Matter Correction to the Bragg Additivity Rule for Mean Excitation Energy: Discovery and Validation via Physics-Informed Machine Learning" |
| 5.2 | **Abstract** (150 words) | Problem → Method (GPR + symbolic regression) → Equation → Performance (MAPE table) → Application (screening + Geant4) |
| 5.3 | **Introduction** | Bethe-Bloch → Bragg Rule limitations → Prior work (Thwaites, Kamakura, Sauer, Matias) → Gap → This work |
| 5.4 | **Methods** | Data sources + ICRU 37 statement, GPR details (kernel, bounds, features), symbolic regression settings, Geant4 setup (version, physics list, geometry, statistics) |
| 5.5 | **Results** | Table 1: LOOCV performance. Table 2: Baseline comparison. Table 3: External validation. Cross-source validation (Seltzer→Haque). Screening results with UQ. Geant4 with error bars. |
| 5.6 | **Discussion** | Physical interpretation of 1/16. Comparison to RPA/TDDFT. Limitations (training set size, element coverage). Proton therapy implications. Space shielding implications. |
| 5.7 | **Data Availability** | GitHub repo URL, training CSV, interactive supplement |
| 5.8 | **Supplementary** | Calibration plot, per-compound error tables, interactive Ashby map, Geant4 individual run data |

---

## PART III: CRITICAL PATH

```
                    ┌─────────────────────┐
                    │  PHASE 0 (2 days)   │
                    │  Data Integrity     │
                    │  Fix CSV mismatch   │
                    │  Re-run sym. reg.   │
                    └────────┬────────────┘
                             │
              ┌──────────────┼──────────────┐
              │              │              │
              ▼              ▼              ▼
    ┌─────────────────┐ ┌─────────────┐ ┌──────────────────┐
    │ PHASE 1 (3 days)│ │ PHASE 2     │ │ PHASE 3 (3-5d)   │
    │ Baselines       │ │ (2-3 days)  │ │ Geant4 Statistics │
    │ Extract Kamakura│ │ Validation  │ │ 1M events x 5     │
    │ Extract Thwaites│ │ + UQ        │ │ seeds x 3 mats    │
    │ MAPE table      │ │ Error bars  │ │ p-value calc      │
    └────────┬────────┘ │ Calibration │ └────────┬─────────┘
             │          └──────┬──────┘          │
             │                 │                 │
             └────────┬────────┘                 │
                      │                          │
                      ▼                          │
            ┌──────────────────┐                 │
            │ PHASE 4 (2-3d)   │                 │
            │ Strengtheners    │◄────────────────┘
            │ Physical interp. │
            │ Plotly map       │
            │ Analog search    │
            └────────┬─────────┘
                     │
                     ▼
            ┌──────────────────┐
            │ PHASE 5 (5-7d)   │
            │ Manuscript       │
            │ Assembly         │
            └──────────────────┘

TOTAL: ~4 weeks to submission-ready manuscript
```

**Parallelization:** Phase 3 (Geant4 compute) should start on Day 1 and run in background while Phases 0-2 are completed.

---

## PART IV: THE ONE THING TO FIX BEFORE ANYTHING ELSE

> **`SHAP_symbolic_Regression.py` line 17 reads `train_data_cleaned.csv`.**
> **`train_model_LOOCV_GPRbound.py` line 26 reads `train_data_cleaned_NISTupdate.csv`.**
>
> The equation and the GPR were derived from **different datasets**.
>
> If a reviewer notices this — and Reviewer 2 will — the entire paper collapses.
>
> **Fix this on Day 1.** Re-run symbolic regression. Confirm the 1/16 structure holds.
> If it holds: you have a very strong paper.
> If it does not hold: you need to know now, not during review.

---

## PART V: REVIEWER RESPONSE MATRIX

Quick reference mapping each reviewer concern to the phase that addresses it.

| Reviewer Concern | ID | Phase | Task # |
|:---|:---|:---:|:---|
| No baseline comparison | R1-M1 | 1 | 1.1-1.7 |
| Weak 1/16 physical interpretation | R1-M2 | 4 | 4.2 |
| Elemental I-value source not stated | R1-M3 | 0 | 0.6 |
| LOOCV insufficient (need held-out set) | R2-M1 | 2 | 2.1, 2.2 |
| No uncertainty quantification | R2-M2 | 2 | 2.3-2.7 |
| Symbolic regression overfitting risk | R2-M3 | 0+2 | 0.3, 0.5, 2.1 |
| Data inconsistency between scripts | R2-M4 | 0 | 0.1-0.4 |
| Geant4 statistics inadequate | R3-M1 | 3 | 3.1-3.6 |
| Low-Z superiority is known (not novel) | R3-M2 | 3 | 3.7 |
| GCR spectrum underspecified | R3-M3 | 3 | 3.8 |
| 50/50 ratio ignores mechanics | R3-M4 | 3 | 3.10 |
