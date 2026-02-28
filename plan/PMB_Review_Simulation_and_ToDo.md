# PMB Submission: Red Team Review Simulation & Action Plan

**Date:** 2026-02-28
**Target:** Physics in Medicine & Biology (IOP)
**Proposed Title:** "A closed-form density correction to the Bragg additivity rule for mean excitation energies: implications for proton therapy range calculation"
**Category:** JCR Q1 — Radiology, Nuclear Medicine & Medical Imaging (rank ~42/212, percentile 79.2%)

---

## PART I: SIMULATED RED TEAM PEER REVIEW

### Editor's Assessment (Before Sending to Review)

**PMB Associate Editor** (likely: stopping power or Monte Carlo specialist)

> The manuscript presents a machine-learning-derived closed-form correction to the Bragg Additivity Rule for predicting mean excitation energies of compounds. The equation I = I_Bragg * (rho + 0.766)^(1/16) is remarkably simple and, if validated, would be immediately useful for treatment planning. The topic is well within PMB's scope and the I-value problem is of longstanding interest to the proton therapy community.
>
> **Decision: Send to review.** I assign three reviewers with complementary expertise.

**Desk rejection risk: 10-15%** (low — PMB publishes I-value papers regularly)

---

### Reviewer 1: Stopping Power Theorist

*Profile: Senior researcher in atomic/molecular stopping power theory. Familiar with Bethe-Bloch formalism, shell corrections, Barkas effect, Sternheimer density effect. Knows the Sauer/Sabin, Oddershede, Sigmund, and Paul groups by name. Has published on Bragg Rule failures.*

#### Summary

> The authors present a symbolic-regression-derived correction to the Bragg Additivity Rule, producing a closed-form equation that uses only bulk density and elemental composition. The equation achieves ~2.8% MAPE on 161 training compounds versus ~6% for the uncorrected Bragg Rule. The simplicity of the result is appealing, but several fundamental physics questions remain unaddressed.

#### Major Concerns

**[R1-M1] The relationship between the correction factor and the Sternheimer density effect is not discussed.**

> The well-known Sternheimer density-effect correction to stopping power already introduces a density dependence into the Bethe formula. The authors' equation also introduces density as the key correction variable. This raises an immediate question: **is the (rho + 0.766)^(1/16) correction simply re-discovering the Sternheimer density effect in disguise?**
>
> The authors must:
> (a) Compute the Sternheimer density-effect parameter delta for their training compounds
> (b) Show whether their correction correlates with delta
> (c) Discuss whether their equation captures physics beyond Sternheimer (i.e., true chemical binding effects)
>
> Without this analysis, the claim of discovering "missing topological physics" is unjustified.

**[R1-M2] The physical meaning of the 1/16 exponent is not explained.**

> An exponent of 1/16 = 0.0625 is unusual in stopping power physics. The Sternheimer density effect scales roughly as ln(rho), not as rho^(1/16). The Bragg Rule errors for condensed phases typically scale as a few percent. The authors should:
> (a) Attempt a Taylor expansion or dimensional analysis to connect 1/16 to known physical quantities
> (b) Discuss whether 1/16 could arise from the interplay of binding energy shifts and valence electron redistribution
> (c) Consider whether this exponent is truly universal or specific to their training data range (rho ~ 0.001 to 13.6 g/cm3)

**[R1-M3] ICRU 37 vs ICRU 90 elemental I-values are not discussed.**

> The authors use elemental I-values from ICRU 37 / NIST ESTAR in their atomic_db. However, ICRU Report 90 (2014) revised several elemental I-values, most notably:
> - Water: 75.0 → 78.0 eV
> - Graphite: 78.0 → 81.0 eV
>
> The proton therapy community is actively debating which values to use. The authors must:
> (a) State explicitly which ICRU report their elemental I-values come from
> (b) Show the sensitivity of their equation to the elemental I-value choice
> (c) Discuss whether their equation's predictions align more closely with ICRU 37 or ICRU 90 compound values

**[R1-M4] The training data mixes three physical regimes without acknowledgment.**

> The training set spans:
> - Gases (rho ~ 0.001 g/cm3) where Bragg Rule is exact or nearly exact
> - Condensed organics (rho ~ 0.6-1.5 g/cm3) where chemical binding effects matter
> - Heavy inorganics (rho ~ 4-14 g/cm3) where inner-shell effects dominate
>
> A single correction factor of (rho + 0.766)^(1/16) across all three regimes is physically suspect. The authors should show per-regime MAPE breakdowns and discuss whether a piecewise correction would be more physical.

#### Minor Concerns

**[R1-m1]** The elemental I-value for carbon is listed as 78.0 eV (graphite) in atomic_db. However, ICRU 37 gives 78.0 for graphite but 81.0 for amorphous carbon. Which form is appropriate for organic compounds? The choice matters because carbon dominates the Z/A weighting for most organic materials.

**[R1-m2]** Table of training compounds should clearly distinguish pure elements, binary inorganics, and organic molecules. The physics governing Bragg Rule failures is different for each class.

**[R1-m3]** The Bragg Rule MAPE of 6.03% is computed over all 161 compounds including gases, where the Bragg Rule is essentially exact. Report MAPE separately for condensed-phase-only materials.

**[R1-m4]** Reference to Thwaites (1983, 1987) correction factors is mandatory. These remain the standard empirical corrections used in clinical practice.

---

### Reviewer 2: Clinical Proton Therapy Physicist

*Profile: Senior medical physicist at a proton therapy center. Runs treatment planning systems daily. Deeply familiar with range uncertainty, commissioning, ICRU reference data. Thinks in terms of "what does this change for my patient?"*

#### Summary

> The authors propose a simple equation for predicting compound I-values that improves on the Bragg Additivity Rule. The proton therapy application is clear in principle — better I-values mean better range prediction — but the manuscript lacks any demonstration of clinical relevance. The equation is validated only on molecular compounds, not on tissue-equivalent materials used in treatment planning.

#### Major Concerns

**[R2-M1] No validation on tissue-equivalent materials.**

> This is the single most critical gap. The entire clinical relevance claim rests on the assumption that the equation works for human tissues. ICRU Reports 37, 44, and 46 provide recommended I-values for ~30 tissue compositions (adipose, blood, bone, brain, lung, muscle, skin, etc.). NIST ESTAR tabulates these.
>
> The authors MUST:
> (a) Apply their equation to ICRP/ICRU tissue compositions
> (b) Report per-tissue I-value predictions vs. ICRU recommended values
> (c) Show that the equation generalizes from molecular training data to multi-element tissue mixtures
>
> **Without this validation, the paper has no clinical contribution and I cannot recommend publication in PMB.**

**[R2-M2] No conversion to proton range uncertainty.**

> Improving I-value accuracy is only meaningful if it translates to improved range prediction. The authors must:
> (a) Convert their I-value MAPE to range uncertainty using the Andreo (2009) or Paganetti (2012) framework
> (b) Show explicit range errors in mm at clinically relevant depths (e.g., 10, 20, 30 cm water-equivalent)
> (c) Discuss what fraction of the total clinical range margin (3.5% + 1-3 mm per Paganetti 2012) their improvement addresses
>
> A table like this is expected:
>
> | Tissue | I_ICRU (eV) | I_Bragg (eV) | I_Equation (eV) | Range Error (Bragg) | Range Error (Eq.) |
> |:---|:---:|:---:|:---:|:---:|:---:|

**[R2-M3] No comparison with dual-energy CT (DECT) approaches.**

> The current clinical state-of-the-art for patient-specific I-value determination is DECT (Wohlfahrt et al. 2017, 2020; Hansen et al. 2015). The authors' equation provides material-level I-values from composition, while DECT provides voxel-level estimates from imaging. These are complementary approaches, but the authors must:
> (a) Cite the DECT literature
> (b) Position their method relative to DECT (complementary, not competitive)
> (c) Discuss use cases where their equation adds value over DECT (e.g., novel phantom design, tissue substitute characterization, quality assurance of DECT calibration)

**[R2-M4] Treatment planning system integration is not discussed.**

> For a PMB paper claiming clinical relevance, a brief discussion of how this equation could be integrated into clinical workflow is necessary. Is it a lookup table? A real-time calculation? How does it interface with stoichiometric CT calibration methods (Schneider et al. 2000)?

#### Minor Concerns

**[R2-m1]** The training data includes Haque (1991) gas/liquid pairs which demonstrate the "condensation effect" on I-values (e.g., water gas 71.6 eV → liquid 75.0 eV). This is directly relevant to the gas-to-tissue I-value problem. Highlight this more prominently.

**[R2-m2]** Alanine (I = 71.9 eV) is in the training set and is also the standard dosimetry material. Report the equation's prediction for alanine explicitly.

**[R2-m3]** Proton therapy typically uses 70-250 MeV protons. Confirm that the I-values predicted by this equation are relevant across this energy range (they are, since I-value is energy-independent in the Bethe regime, but state this explicitly).

---

### Reviewer 3: ML / Statistical Methods Expert in Medical Physics

*Profile: Medical physics researcher who publishes on ML applications in radiation therapy. Reviews ML papers for PMB regularly. Cares about proper validation, overfitting, and statistical rigor.*

#### Summary

> The methodology — GPR with residual learning followed by symbolic regression distillation — is sound in principle and increasingly common in physics-informed ML. However, several statistical and methodological issues weaken the claims.

#### Major Concerns

**[R3-M1] LOOCV is the only internal validation method. No held-out test set is provided.**

> LOOCV gives overly optimistic estimates for small datasets (n=161) when the model has multiple hyperparameters and the symbolic regression searches a vast hypothesis space. The authors should:
> (a) Report 10-fold or 5-fold cross-validation alongside LOOCV for comparison
> (b) Designate a proper held-out test set (the Haque 1991 cross-source validation partially addresses this, but should be formalized)
> (c) Report confidence intervals for all MAPE values (bootstrap 95% CI)

**[R3-M2] The symbolic regression search space is enormous relative to the data.**

> 5000 population × 300 generations with 7 operators on 161 data points creates a massive overfitting risk. The equation (rho + 0.766)^(1/16) may be a lucky fit rather than genuine physics.
>
> The authors partially mitigate this by showing the equation was re-derived 3 times on different data subsets. However, they should also:
> (a) Report the symbolic regression on bootstrap samples (e.g., 100 random 80% subsamples) and show the equation structure is stable
> (b) Report the distribution of the constant (0.766) and exponent (1/16) across these trials
> (c) Show a learning curve: does MAPE plateau or continue decreasing with more training data?

**[R3-M3] The external validation on Haque data shows degraded performance.**

> The cross-source validation shows:
> - Training MAPE (LOOCV): 2.84% (equation), 2.20% (GPR)
> - External MAPE (Haque): 5.12% (equation), 4.35% (GPR)
>
> The ~2x degradation from training to external validation is significant and suggests some degree of overfitting. The authors should:
> (a) Discuss why the equation degrades more than the GPR on external data
> (b) Note that the Haque data are exclusively gas/liquid organic pairs — a narrow subset — so the higher MAPE may reflect this rather than true overfitting
> (c) The tissue validation (see R2-M1) would provide a more definitive answer

**[R3-M4] Feature importance claims need more rigor.**

> SHAP analysis was performed on the full GPR model (6 features), but the final equation uses only 2 features (I_Bragg and density). The authors should:
> (a) Report the fraction of total SHAP variance explained by the top 2 features
> (b) Show residual analysis: are there systematic patterns in the equation's residuals that correlate with the dropped features (state code, H-electron fraction, electronegativity)?

**[R3-M5] Uncertainty quantification is absent.**

> The GPR provides posterior uncertainty (sigma) for free. For a paper claiming clinical relevance:
> (a) Report prediction intervals, not just point estimates
> (b) Show a calibration plot (predicted sigma vs. observed error)
> (c) For tissue predictions, report I_pred ± sigma

#### Minor Concerns

**[R3-m1]** Report R², RMSE, and MAE alongside MAPE for completeness.

**[R3-m2]** The training data contains duplicate compounds with different I-values (e.g., Water from Haque: 75.4 eV vs. Water from Seltzer: 75.0 eV; Cyclohexane liquid from Haque: 62.4 eV vs. Seltzer: 56.4 eV). How are these handled? The Cyclohexane discrepancy (62.4 vs 56.4 eV, 10.6% difference) is particularly concerning — it exceeds the claimed model error.

**[R3-m3]** The Polytrifluorochloroethylene entry in training data has formula "C2F3Ck" (lowercase k) which would fail the formula parser. Verify all formulas parse correctly and report any dropped compounds.

---

## PART II: PROBABILITY ASSESSMENT

### PMB Decision Probability

| Outcome | Current State | After Fixing Gaps | Notes |
|:---|:---:|:---:|:---|
| Accept (minor revisions) | 0% | 25% | Only if tissue validation + range analysis are strong |
| Major revisions (then accept) | 15% | 50% | Most likely outcome with fixes |
| Major revisions (then reject) | 25% | 15% | If tissue validation fails |
| Reject | 60% | 10% | Current paper has no clinical content |

**Current paper would be rejected** because R2-M1 (no tissue validation) alone is fatal for PMB. With all gaps addressed, **~75% acceptance probability** (after revisions).

---

## PART III: REVIEWER CONCERN → ACTION ITEM MAPPING

| ID | Concern | Severity | Phase | Effort |
|:---|:---|:---:|:---:|:---:|
| R1-M1 | Sternheimer density effect connection | Major | 2 | 3 days |
| R1-M2 | Physical meaning of 1/16 exponent | Major | 2 | 2 days |
| R1-M3 | ICRU 37 vs 90 elemental I-values | Major | 1 | 1 day |
| R1-M4 | Per-regime MAPE breakdown | Major | 1 | 0.5 days |
| R1-m1 | Carbon I-value (graphite vs amorphous) | Minor | 1 | 0.5 days |
| R1-m2 | Training compound categorization table | Minor | 3 | 0.5 days |
| R1-m3 | Condensed-phase-only MAPE | Minor | 1 | 0.5 days |
| R1-m4 | Cite Thwaites (1983, 1987) | Minor | 3 | 0.5 days |
| R2-M1 | **Tissue validation on ICRP/ICRU** | **Critical** | **0** | **2 days** |
| R2-M2 | **Range uncertainty in mm** | **Critical** | **0** | **1 day** |
| R2-M3 | Cite and position vs DECT | Major | 2 | 1 day |
| R2-M4 | TPS integration discussion | Major | 3 | 0.5 days |
| R2-m1 | Highlight condensation effect | Minor | 3 | 0.5 days |
| R2-m2 | Alanine prediction explicitly | Minor | 1 | 0.25 days |
| R2-m3 | State energy-independence of I | Minor | 3 | 0.25 days |
| R3-M1 | k-fold CV + confidence intervals | Major | 1 | 1 day |
| R3-M2 | Bootstrap stability of equation | Major | 1 | 1 day |
| R3-M3 | Discuss Haque degradation | Major | 1 | 0.5 days |
| R3-M4 | Residual analysis vs dropped features | Major | 1 | 1 day |
| R3-M5 | UQ: calibration plot + intervals | Major | 1 | 1 day |
| R3-m1 | Report R², RMSE, MAE | Minor | 1 | 0.25 days |
| R3-m2 | Handle duplicate compounds | Minor | 0 | 0.5 days |
| R3-m3 | Fix C2F3Ck typo | Minor | 0 | 0.25 days |

---

## PART IV: ACTION PLAN (5 Phases)

### Phase 0: Data Integrity & Tissue Validation Script (Days 1-3)
**Goal: Build the centerpiece of the PMB paper**

| # | Task | Addresses | Deliverable |
|:---|:---|:---|:---|
| 0.1 | **Write tissue validation script** | R2-M1 | `validate_tissues_NIST.py` |
| | Parse NIST ESTAR `Composition (Z:wt)` format into weight fractions | | |
| | Compute I_Bragg for each of 33 tissue materials using Bragg Rule | | |
| | Apply equation: I_pred = I_Bragg * (rho + 0.766)^(1/16) | | |
| | Compare against NIST reference I-values | | |
| | Report per-tissue results and overall MAPE | | |
| 0.2 | **Verify atomic_db covers all tissue elements** | R2-M1 | Updated atomic_db if needed |
| | NIST tissues contain: H, C, N, O, Na, Mg, Si, P, S, Cl, K, Ca, Fe, Zn, F, Ti, Ce | | |
| | Current atomic_db has all of these EXCEPT Ce (cerium, Z=58) | | |
| | Ce only appears in Ceric Sulfate Dosimeter (trace amount 0.2%) — can skip or add | | |
| 0.3 | **Convert I-value error to range error** | R2-M2 | Range uncertainty table |
| | Use dR/R ≈ 0.8 * dI/I (Andreo 2009 approximation) | | |
| | Compute at 10 cm, 20 cm, 30 cm water-equivalent depth | | |
| | Show explicit mm improvement for each tissue | | |
| 0.4 | **Fix C2F3Ck typo** in training CSV | R3-m3 | Fixed CSV row |
| | Line 119: "C2F3Ck" should be "C2F3Cl" (Polytrifluorochloroethylene) | | |
| 0.5 | **Handle duplicate compounds** | R3-m2 | Decision documented |
| | Water: Haque 75.4 vs Seltzer 75.0 eV (keep both — different sources) | | |
| | Cyclohexane: Haque 62.4 vs Seltzer 56.4 eV (10.6% discrepancy — investigate) | | |
| | Methanol, Ethanol, Octane also duplicated — check consistency | | |
| 0.6 | **Fix HCl in Kamajura(2006).xlsx** | — | 8.11 → 146 eV |

**Phase 0 success criterion:** Tissue validation MAPE < 4%. If this fails, the PMB pivot is dead.

---

### Phase 1: Statistical Rigor & Baseline Comparisons (Days 4-8)
**Goal: Pre-empt R3 (ML reviewer) concerns**

| # | Task | Addresses | Deliverable |
|:---|:---|:---|:---|
| 1.1 | **ICRU 37 vs 90 sensitivity analysis** | R1-M3 | Comparison table |
| | Update atomic_db with ICRU 90 values (C: 78→81, others) | | |
| | Re-run equation with ICRU 90 elemental I-values | | |
| | Compare predictions against both ICRU 37 and 90 compound values | | |
| | Show which ICRU version our equation agrees with more closely | | |
| 1.2 | **Per-regime MAPE breakdown** | R1-M4, R1-m3 | Table in manuscript |
| | Split results: gases (rho < 0.01), organics (0.01-2), inorganics (>2) | | |
| | Report MAPE separately for each regime | | |
| | Also report condensed-phase-only MAPE (drop all gases) | | |
| 1.3 | **k-fold cross-validation** | R3-M1 | 5-fold and 10-fold MAPE with 95% CI |
| | Run 5-fold and 10-fold CV on the GPR | | |
| | Bootstrap 1000 samples for 95% CI on MAPE | | |
| | Compare with LOOCV result | | |
| 1.4 | **Bootstrap stability of equation** | R3-M2 | Distribution plot of constant and exponent |
| | Run symbolic regression on 50-100 random 80% subsamples | | |
| | Record the equation structure, constant, and exponent each time | | |
| | Plot histogram of constants and exponents | | |
| | Show the 1/16 exponent and 0.766 constant are stable | | |
| 1.5 | **Residual analysis** | R3-M4 | Residual plots |
| | Plot equation residuals vs. each of the 4 dropped features | | |
| | Test for systematic trends (Pearson correlation, p-value) | | |
| | If trends exist, discuss whether a 3-variable equation is needed | | |
| 1.6 | **Uncertainty quantification** | R3-M5 | Calibration plot |
| | For each LOOCV fold, record predicted sigma | | |
| | Plot sigma vs actual |error| → calibration plot | | |
| | Report percentage of compounds within 1-sigma and 2-sigma | | |
| | Apply to tissue predictions: I_pred ± sigma for each tissue | | |
| 1.7 | **Alanine prediction** | R2-m2 | Single number in text |
| | Report equation prediction for alanine (I_exp = 71.9 eV, rho = 1.42) | | |
| | Compare with ICRU value | | |
| 1.8 | **Additional metrics** | R3-m1 | R², RMSE, MAE alongside MAPE |
| 1.9 | **Baseline MAPE comparison table** | R1-m4 | 4-5 row table |
| | Extract Thwaites (1983) correction factors from PDF | | |
| | Compute MAPE for: Bragg, Thwaites, Kamakura (2006), Bruun-Ghalbia (2010), our equation | | |
| | On overlapping compounds only (head-to-head) | | |

---

### Phase 2: Physics Analysis & Literature Positioning (Days 9-12)
**Goal: Pre-empt R1 (theorist) concerns**

| # | Task | Addresses | Deliverable |
|:---|:---|:---|:---|
| 2.1 | **Sternheimer density effect analysis** | R1-M1 | Correlation plot |
| | Compute Sternheimer delta parameter for training compounds | | |
| | Using Sternheimer-Peierls general formula: delta = delta_0 + ln(plasma_freq/I) + ... | | |
| | Plot our correction factor vs Sternheimer delta | | |
| | Determine correlation coefficient | | |
| | If highly correlated: reframe as "our equation captures the density effect in a simpler form" | | |
| | If weakly correlated: "our equation captures chemical binding effects beyond Sternheimer" | | |
| 2.2 | **Physical interpretation of 1/16 exponent** | R1-M2 | Discussion paragraph |
| | Taylor expand (rho + 0.766)^(1/16) around rho = 1 (typical tissue density) | | |
| | At rho = 1: correction = 1.766^(1/16) = 1.0363 → 3.6% upward shift | | |
| | The derivative d/d(rho) is very small → equation is insensitive to density, which is physically correct (I-value depends weakly on density) | | |
| | The 1/16 may relate to the ratio of intermolecular binding energy to total electronic energy in typical organic molecules | | |
| | Or: 16 = 2^4, and the four powers of square root in the symbolic regression correspond to nested geometric means | | |
| 2.3 | **DECT positioning** | R2-M3 | Discussion paragraph |
| | Cite Wohlfahrt et al. (2017, 2020), Hansen et al. (2015) | | |
| | Frame: DECT = patient-specific imaging approach; our equation = material-level physics approach | | |
| | Complementary use cases: (a) calibrating DECT, (b) novel phantom design, (c) quality assurance, (d) analytical stopping power calculation where imaging is unavailable | | |
| 2.4 | **Carbon I-value choice justification** | R1-m1 | Methods footnote |
| | Carbon in organic compounds: use 78.0 eV (graphite, ICRU 37) | | |
| | Justify: Seltzer & Berger (1982) used graphite values; we maintain consistency with training source | | |

---

### Phase 3: Manuscript Assembly (Days 13-18)
**Goal: Draft complete manuscript for PMB**

| # | Task | Addresses | Deliverable |
|:---|:---|:---|:---|
| 3.1 | **Title & Abstract** | — | 250-word structured abstract |
| 3.2 | **Introduction** | — | ~1500 words |
| | The I-value problem in proton therapy | | |
| | Bragg Rule limitations (cite Bragg 1905, Seltzer 1982) | | |
| | ICRU 37/90 debate (cite ICRU reports, Andreo 2009, Sigmund) | | |
| | Range uncertainty framework (cite Paganetti 2012) | | |
| | Existing corrections: Thwaites (1983), Sauer bond additivity, DECT | | |
| | ML opportunity and gap | | |
| 3.3 | **Methods** | — | ~2500 words |
| | 2.1 Training data (161 compounds, Seltzer 1982 + Haque 1991, NIST cross-check) | | |
| | 2.2 Feature engineering (Bragg I-value, density, state, H-frac, EN, VED) | | |
| | 2.3 GPR with bounded Matern kernel (hyperparameters, bounds rationale) | | |
| | 2.4 SHAP analysis → feature selection | | |
| | 2.5 Symbolic regression (gplearn settings, parsimony, 3x confirmation) | | |
| | 2.6 Validation protocol (LOOCV, k-fold, cross-source, tissue external) | | |
| 3.4 | **Results** | — | ~2000 words |
| | Table 1: LOOCV performance (Bragg vs Equation vs GPR; MAPE, RMSE, R², MAE) | | |
| | Table 2: Cross-source validation (Seltzer → Haque, 16 compounds) | | |
| | Table 3: **Tissue validation** (12 ICRP tissues + 7 phantoms vs ICRU/NIST) | | |
| | Table 4: Baseline comparison (Bragg, Thwaites, Kamakura, our equation) | | |
| | Table 5: Range error conversion at 10/20/30 cm depth | | |
| | Figure 1: Parity plot (Bragg vs Equation vs Experimental, all 161 compounds) | | |
| | Figure 2: Tissue validation plot (predicted vs ICRU for 20+ tissues) | | |
| | Figure 3: SHAP summary plot | | |
| | Figure 4: Calibration plot (predicted sigma vs actual error) | | |
| | Figure 5: Range uncertainty improvement diagram | | |
| 3.5 | **Discussion** | — | ~2000 words |
| | Physical interpretation of 1/16 exponent [R1-M2] | | |
| | Relationship to Sternheimer density effect [R1-M1] | | |
| | Per-regime performance analysis [R1-M4] | | |
| | Comparison with DECT approaches [R2-M3] | | |
| | Clinical implications: margin reduction [R2-M2] | | |
| | TPS integration pathway [R2-M4] | | |
| | ICRU 37 vs 90 sensitivity [R1-M3] | | |
| | Condensation effect and gas-to-tissue transition [R2-m1] | | |
| | Limitations (training set size, element coverage, high-Z compounds) | | |
| 3.6 | **References** | — | ~40-50 references |
| | Must cite: Bragg (1905), Bethe (1930), Seltzer & Berger (1982), Thwaites (1983, 1987), ICRU 37, ICRU 90, Kamakura (2006), Bruun-Ghalbia (2010), Sauer et al., Andreo (2009), Paganetti (2012), Wohlfahrt et al., Schneider et al. (2000), Matias et al. (2024), Tan & Liu (2026), Sigmund et al. | | |
| 3.7 | **Supplementary Material** | — | |
| | Full per-compound prediction table (161 compounds) | | |
| | Bootstrap stability histograms | | |
| | Residual plots | | |
| | Interactive Ashby-style map (optional, Plotly HTML) | | |
| 3.8 | **Training compound categorization table** | R1-m2 | Supplementary table |
| 3.9 | **Data availability statement** | — | GitHub repo link |

---

### Phase 4: Validation Strengtheners (Days 19-22, parallel with Phase 3)
**Goal: Strengthen weak points identified by simulated reviewers**

| # | Task | Addresses | Deliverable |
|:---|:---|:---|:---|
| 4.1 | **Simple Geant4 proton beam validation** | Nice-to-have | Figure |
| | Simulate 200 MeV proton pencil beam in water slab | | |
| | Compare Bragg peak position using default I vs equation-predicted I | | |
| | Show range shift in mm | | |
| | 100k events is sufficient for precise Bragg peak localization | | |
| | Much simpler than the GCR space shielding simulation | | |
| 4.2 | **Python package / calculator** | Nice-to-have | PyPI package |
| | `pip install ivalue-predict` | | |
| | `predict_I(formula="H2O", density=1.0)` → `75.x eV` | | |
| | Mention in Data Availability | | |
| 4.3 | **Haque degradation analysis** | R3-M3 | Discussion paragraph |
| | Show Haque compounds are exclusively low-Z organic gas/liquid pairs | | |
| | Narrow chemical space → MAPE reflects domain limitations, not overfitting | | |
| | The tissue validation (broader chemical space) will be the definitive test | | |

---

### Phase 5: Final Polish & Submission (Days 23-25)

| # | Task | Deliverable |
|:---|:---|:---|
| 5.1 | Internal review by co-authors / advisor | Feedback |
| 5.2 | PMB formatting (LaTeX, IOP template) | Formatted manuscript |
| 5.3 | Cover letter emphasizing clinical relevance | Cover letter |
| 5.4 | Suggest reviewers (and exclusions) | Reviewer list |
| 5.5 | Submit to PMB | Submission confirmation |

---

## PART V: CRITICAL PATH DIAGRAM

```
                        ┌────────────────────────────────────┐
                        │       PHASE 0 (Days 1-3)          │
                        │  ★ Tissue Validation Script ★      │
                        │  ★ Range Error Conversion  ★       │
                        │  Fix C2F3Ck, Handle Duplicates     │
                        └──────────────┬─────────────────────┘
                                       │
                          ┌────────────┼────────────┐
                          │            │            │
                          ▼            ▼            ▼
             ┌──────────────────┐ ┌──────────┐ ┌──────────────────┐
             │ PHASE 1 (Days 4-8)│ │ PHASE 2  │ │ PHASE 4 (Days   │
             │ Statistical Rigor │ │(Days 9-12)│ │  19-22)         │
             │ k-fold CV         │ │ Physics   │ │ Geant4 proton   │
             │ Bootstrap         │ │ Sternheimer│ │ beam (optional) │
             │ UQ/Calibration    │ │ 1/16 interp│ │ Python package  │
             │ Baselines         │ │ DECT cite  │ │ Haque analysis  │
             │ ICRU 37/90        │ │ Carbon I   │ └────────┬────────┘
             └────────┬─────────┘ └─────┬──────┘          │
                      │                 │                  │
                      └────────┬────────┘                  │
                               │                           │
                               ▼                           │
                    ┌──────────────────────┐               │
                    │  PHASE 3 (Days 13-18)│◄──────────────┘
                    │  Manuscript Assembly  │
                    │  5 Tables, 5 Figures  │
                    │  ~8000 words          │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │  PHASE 5 (Days 23-25)│
                    │  Polish & Submit     │
                    └──────────────────────┘

                    TOTAL: ~25 working days (~5 weeks)
```

**Parallelization:** Phase 4 (Geant4, Python package) can run in parallel with Phases 1-3.

---

## PART VI: GO/NO-GO DECISION POINT

**After Phase 0 (Day 3), evaluate:**

| Tissue MAPE | Decision |
|:---:|:---|
| **< 2%** | Exceptional. PMB highly likely. Consider also submitting to Medical Physics. |
| **2-4%** | Good. PMB is the right target. Proceed with full plan. |
| **4-6%** | Marginal. Still publishable but need to emphasize the equation's simplicity advantage. May need the Geant4 proton beam validation (Phase 4.1) as a strengthener. |
| **> 6%** | Equation does not generalize to tissues. Pivot back to npj Computational Materials with the materials discovery angle. The proton therapy narrative fails. |

**The tissue validation is the single experiment that determines the entire paper's fate.** Do Phase 0 first, evaluate, then proceed.

---

## PART VII: NIST TISSUE DATA READY FOR VALIDATION

**33 clinically relevant materials available in `test/NIST_ESTAR_I_values.csv`:**

### Category A: Biological Tissues (ICRP) — 12 materials
| matno | Name | rho (g/cm3) | I (eV) |
|:---:|:---|:---:|:---:|
| 103 | Adipose Tissue | 0.92 | 63.2 |
| 118 | Blood | 1.06 | 75.2 |
| 119 | Bone, Compact (ICRU) | 1.85 | 91.9 |
| 120 | Bone, Cortical (ICRP) | 1.85 | 106.4 |
| 123 | Brain | 1.03 | 73.3 |
| 156 | Eye Lens | 1.10 | 73.3 |
| 190 | Lung | 1.05 | 75.3 |
| 201 | Muscle, Skeletal | 1.04 | 75.3 |
| 202 | Muscle, Striated (ICRU) | 1.04 | 74.7 |
| 250 | Skin | 1.10 | 72.7 |
| 258 | Testes | 1.04 | 75.0 |
| 261 | Tissue, Soft (ICRP) | 1.00 | 72.3 |

### Category B: Tissue-Equivalent Phantoms — 9 materials
| matno | Name | rho (g/cm3) | I (eV) |
|:---:|:---|:---:|:---:|
| 99 | A-150 Tissue-Equivalent Plastic | 1.127 | 65.1 |
| 111 | B-100 Bone-Equivalent Plastic | 1.45 | 85.9 |
| 126 | C-552 Air-Equivalent Plastic | 1.76 | 86.8 |
| 191 | M3 Wax | 1.05 | 67.9 |
| 199 | Mix D Wax | 0.99 | 60.9 |
| 200 | MS20 Tissue Substitute | 1.00 | 75.1 |
| 203 | Muscle-Eq. Liquid (with sucrose) | 1.11 | 74.3 |
| 204 | Muscle-Eq. Liquid (w/o sucrose) | 1.07 | 74.2 |
| 262 | Tissue, Soft (ICRU 4-component) | 1.00 | 74.9 |

### Category C: Dosimeters & Gases — 4 materials
| matno | Name | rho (g/cm3) | I (eV) |
|:---:|:---|:---:|:---:|
| 139 | Ceric Sulfate Dosimeter Solution | 1.03 | 76.7 |
| 160 | Ferrous Sulfate (Fricke) Dosimeter | 1.024 | 76.4 |
| 263 | Tissue-Eq. Gas (methane-based) | 0.00106 | 61.2 |
| 264 | Tissue-Eq. Gas (propane-based) | 0.00183 | 59.5 |

### Category D: Reference Materials — 2 materials
| matno | Name | rho (g/cm3) | I (eV) |
|:---:|:---|:---:|:---:|
| 276 | Water, Liquid | 1.00 | 75.0 |
| 277 | Water Vapor | 0.000756 | 71.6 |

**Composition format:** Weight fractions by atomic number, e.g., `Z=1:0.101866;Z=6:0.100020;...`
**Parser needed:** Convert `Z:wt` pairs to weight-fraction dictionary, compute I_Bragg using atomic_db.

---

## PART VIII: REVIEWER RESPONSE MATRIX (Quick Reference)

| Reviewer Concern | ID | Phase | Task # | Critical? |
|:---|:---|:---:|:---|:---:|
| No tissue validation | R2-M1 | 0 | 0.1, 0.2 | **YES** |
| No range uncertainty | R2-M2 | 0 | 0.3 | **YES** |
| Sternheimer connection | R1-M1 | 2 | 2.1 | Major |
| 1/16 exponent meaning | R1-M2 | 2 | 2.2 | Major |
| ICRU 37 vs 90 | R1-M3 | 1 | 1.1 | Major |
| Per-regime MAPE | R1-M4 | 1 | 1.2 | Major |
| LOOCV only validation | R3-M1 | 1 | 1.3 | Major |
| Equation overfitting risk | R3-M2 | 1 | 1.4 | Major |
| Haque degradation | R3-M3 | 4 | 4.3 | Major |
| Residual analysis | R3-M4 | 1 | 1.5 | Major |
| Missing UQ | R3-M5 | 1 | 1.6 | Major |
| No DECT comparison | R2-M3 | 2 | 2.3 | Major |
| No TPS discussion | R2-M4 | 3 | 3.5 | Major |
| Carbon I-value choice | R1-m1 | 2 | 2.4 | Minor |
| Compound categorization | R1-m2 | 3 | 3.8 | Minor |
| Condensed-only MAPE | R1-m3 | 1 | 1.2 | Minor |
| Cite Thwaites | R1-m4 | 3 | 3.6 | Minor |
| Condensation effect | R2-m1 | 3 | 3.5 | Minor |
| Alanine prediction | R2-m2 | 1 | 1.7 | Minor |
| Energy independence | R2-m3 | 3 | 3.5 | Minor |
| R², RMSE, MAE | R3-m1 | 1 | 1.8 | Minor |
| Duplicate compounds | R3-m2 | 0 | 0.5 | Minor |
| C2F3Ck typo | R3-m3 | 0 | 0.4 | Minor |

---

## PART IX: BOTTOM LINE

**The paper lives or dies on Phase 0, Task 0.1: tissue validation.**

If the equation predicts ICRP tissue I-values within ~3%, you have a strong PMB paper that addresses an active clinical need. The remaining phases are about statistical rigor and physical depth — important for acceptance, but the tissue result is the foundation.

**Start writing `validate_tissues_NIST.py` on Day 1.**
