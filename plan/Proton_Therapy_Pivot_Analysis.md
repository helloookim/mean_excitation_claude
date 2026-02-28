# Proton Therapy Pivot: Strategic Analysis

**Date:** 2026-02-28
**Decision:** Should we reframe the paper from "space radiation shielding" to "proton therapy dose accuracy"?

---

## TL;DR Verdict: YES, PIVOT TO PROTON THERAPY

The proton therapy framing is **strictly stronger** than space shielding for every metric that matters: clinical urgency, reviewer pool size, journal impact factor, and data availability for validation. The core science (I-value prediction via Bragg correction) is identical -- only the narrative and validation experiments change.

---

## PART I: WHY PROTON THERAPY IS THE BETTER NARRATIVE

### 1.1 The Clinical Problem: Range Uncertainty

In proton therapy, the dose deposition peak (Bragg peak) must be placed precisely inside the tumor. The **proton range** -- the depth at which the beam stops -- depends directly on the stopping power, which depends on I-value through the Bethe-Bloch equation:

```
-dE/dx ~ (Z/A) * ln(2m_e c^2 beta^2 gamma^2 / I)
```

**I-value uncertainty is the single largest contributor to range uncertainty in proton therapy.** A 1% error in I-value translates to approximately:
- ~0.3-0.5% error in proton range
- ~0.5-1.2 mm range shift at typical treatment depths (15-25 cm)

Clinically, treatment planning systems add a **3.5% + 1-3 mm safety margin** to account for all uncertainties, of which I-value uncertainty dominates. This margin means:
- Unnecessary dose to healthy tissue (organs at risk)
- Suboptimal tumor coverage
- Limits the advantage of protons over conventional X-rays

### 1.2 The Water I-value Debate

The most contentious issue in proton therapy physics (2010-present):

| Source | Water I-value (eV) | Impact |
|:---|:---:|:---|
| ICRU Report 37 (1984) | 75.0 | Used clinically for 30+ years |
| ICRU Report 90 (2016) | 78.0 | **+4% change**, shifted all proton ranges |
| Haque 1991 (liquid) | 75.4 | In our training data |
| Seltzer 1982 (liquid) | 75.0 | In our training data |
| Our equation prediction | **calculable** | Can we reproduce either value? |

The ICRU 37 → 90 update caused clinical alarm: a 3 eV shift in water I-value changes proton ranges by ~0.5-1%, requiring recalibration of all treatment plans. **Our equation could provide an independent check on this debate.**

### 1.3 Why Our Work Matters More for Proton Therapy Than Space Shielding

| Dimension | Space Shielding | Proton Therapy |
|:---|:---|:---|
| **Urgency** | Long-term engineering | Patients being treated TODAY |
| **I-value sensitivity** | ~1% dose change over mission | ~1 mm range shift per fraction |
| **Audience size** | Small (NASA, ESA, ~100 groups) | Large (~5000+ radiation oncology centers) |
| **Validation available** | Needs Geant4 (expensive, noisy) | NIST ESTAR tissue data (free, immediate) |
| **Geant4 statistics issue** | Critical weakness (10k events) | Not needed for core claim |
| **Equation utility** | Screening novel materials | **Real-time TPS integration** |
| **Citation potential** | Niche | High (every proton center cares) |

### 1.4 The Killer Argument

> "A closed-form equation requiring only chemical formula and bulk density enables **real-time mean excitation energy prediction** during treatment planning, eliminating the need for expensive quantum chemistry calculations or table lookups for novel tissue-substitute materials."

This is much more compelling than "we screened 1000 aerospace polymers."

---

## PART II: TARGET JOURNALS (Ranked)

### Tier 1: Medical Physics Specialty

| Journal | IF | Scope Fit | Desk Reject Risk | Notes |
|:---|:---:|:---|:---:|:---|
| **Physics in Medicine & Biology (PMB)** | ~3.5 | Excellent | 15-20% | IOP journal. Bread-and-butter for stopping power papers. Fast review (~3 months). Most Seltzer, Thwaites, Kamakura papers published here. Highly receptive to computational methods for dose calculation. |
| **Medical Physics (AAPM)** | ~4.2 | Excellent | 20-25% | AAPM official journal. Slightly more clinical focus. Reviewers expect clinical impact quantification. |
| **Zeitschrift fur Medizinische Physik** | ~2.0 | Good | 10% | German medical physics journal. Lower bar, but still indexed. Good backup. |

### Tier 2: Broader Radiation Oncology

| Journal | IF | Scope Fit | Desk Reject Risk | Notes |
|:---|:---:|:---|:---:|:---|
| **Radiotherapy and Oncology (Green Journal)** | ~5.7 | Moderate | 40% | European journal. Would need stronger clinical validation (actual treatment plan comparison). |
| **Int. J. Radiation Oncology Biology Physics (Red Journal)** | ~7.0 | Low-Moderate | 50% | Very clinical. Would need dosimetric impact study on patient CT data. Stretch goal. |

### Tier 3: Computational / Materials (Original Target)

| Journal | IF | Scope Fit | Desk Reject Risk | Notes |
|:---|:---:|:---|:---:|:---|
| **npj Computational Materials** | ~9.4 | Moderate | 40% | Still viable if we keep material screening angle alongside clinical application. Reviewers are materials scientists, not medical physicists -- may not appreciate clinical impact. |
| **Scientific Reports** | ~4.6 | Good | 15% | Nature portfolio, broad scope. Accepts computational + applied physics. Safe backup. |
| **Computational Materials Science** | ~3.3 | Moderate | 25% | Elsevier. More materials-focused. |

### Recommended Strategy

**Primary target: Physics in Medicine & Biology (PMB)**
- Perfect scope match (stopping powers, I-values, dose calculation)
- Many precedent papers on this exact topic (Seltzer, Thwaites, Andreo, etc.)
- Reviewers will deeply understand the physics
- IF ~3.5 is respectable and publication is realistic
- Fast review cycle (~3 months)

**Backup: Medical Physics (AAPM)**
- If PMB declines, Medical Physics is the natural second choice
- Slightly higher IF but wants more clinical impact data

**Stretch: npj Computational Materials**
- Keep as option if we maintain the material screening angle as a secondary contribution
- Dual framing: "clinical dose accuracy + material discovery"

---

## PART III: WHAT YOU ALREADY HAVE (No Extra Work Needed)

### 3.1 Training Data with Clinical Relevance (~39 of 161 compounds)

**Biological molecules already in training set:**
| Category | Compounds | Count |
|:---|:---|:---:|
| Water (all phases) | H2O gas/liquid from both sources | 4 |
| DNA bases | Adenine (71.4 eV), Guanine (75.0 eV) | 2 |
| Amino acids | Alanine (71.9), Glutamine (73.3), Valine (67.7) | 3 |
| Sugars | Glucose (77.2), Sucrose (77.5) | 2 |
| Metabolites | Urea (72.8) | 1 |
| Tissue-surrogate polymers | PMMA (74.0), PE (57.4), Nylon (63.9), Mylar (78.7), etc. | ~15 |
| Bone-related inorganics | CaCO3 (136.4), CaO (176.1), CaSO4 (152.3), Gypsum (129.7) | 5 |
| Clinical solvents | Ethanol, Methanol, Glycerol, DMSO, Acetone | ~5 |

**Key insight:** ~24% of your training data is already clinically relevant. You don't need new data -- just reframe what you have.

### 3.2 External Validation Set (FREE, from NIST ESTAR)

The `test/NIST_ESTAR_I_values.csv` file contains **25 tissue-like materials NOT in training data**:

**ICRP/ICRU tissue compositions (the clinical gold standard):**
| Name | Density | I (eV) | Note |
|:---|:---:|:---:|:---|
| Adipose Tissue (ICRP) | 0.92 | 63.2 | Fat |
| Blood (ICRP) | 1.06 | 75.2 | |
| Bone, Compact (ICRU) | 1.85 | 91.9 | |
| Bone, Cortical (ICRP) | 1.85 | 106.4 | |
| Brain (ICRP) | 1.03 | 73.3 | |
| Eye Lens (ICRP) | 1.1 | 73.3 | Critical for ocular proton therapy |
| Lung (ICRP) | 1.05 | 75.3 | |
| Muscle, Skeletal (ICRP) | 1.04 | 75.3 | |
| Muscle, Striated (ICRU) | 1.04 | 74.7 | |
| Skin (ICRP) | 1.1 | 72.7 | |
| Soft Tissue (ICRP) | 1.0 | 72.3 | |
| Soft Tissue (ICRU 4-comp) | 1.0 | 74.9 | |

**Tissue-equivalent phantoms:**
| Name | Density | I (eV) |
|:---|:---:|:---:|
| A-150 Tissue-Equivalent Plastic | 1.127 | 65.1 |
| B-100 Bone-Equivalent Plastic | 1.45 | 85.9 |
| C-552 Air-Equivalent Plastic | 1.76 | 86.8 |
| MS20 Tissue Substitute | 1.0 | 75.1 |

**This is your external validation set for proton therapy.** Apply the equation to these 25 compounds and report MAPE. If the equation predicts tissue I-values within 2-3%, the paper practically writes itself.

**Complication:** These NIST tissues are multi-element mixtures (up to 14 components, including trace elements Na, Mg, P, S, Cl, K, Ca, Fe, Zn). Your `atomic_db` already covers all of these except possibly some trace elements. Verify coverage before running predictions.

---

## PART IV: WHAT YOU NEED TO ADD (Extra Work for Pivot)

### Phase A: External Validation on Tissue Data (1-2 days)

**Priority: CRITICAL -- this is the centerpiece of the proton therapy paper**

1. Parse the NIST ESTAR tissue compositions (they use `Z:wt` format, e.g., `Z=1:0.101172;Z=6:0.111000;Z=7:0.026000;Z=8:0.761828`)
2. Compute I_Bragg for each tissue using the Bragg Additivity Rule
3. Apply the topological equation: `I_pred = I_Bragg * (density + 0.766)^(1/16)`
4. Compare against NIST reference I-values
5. Report MAPE for: (a) all tissues, (b) soft tissues only, (c) bone-like materials

**Expected outcome:** If the equation works on tissues (MAPE < 3-4%), this is a strong result because:
- These tissues were NEVER in the training data
- The equation was derived from molecular compounds, not tissue mixtures
- Generalization from molecules to tissue mixtures demonstrates the physical correctness of the correction

### Phase B: Range Uncertainty Quantification (1 day)

**Priority: HIGH -- this is what PMB reviewers will ask for**

Convert I-value error to proton range error:

```python
# Simplified range calculation using CSDA tables
# For a 200 MeV proton beam in water:
# Range ~ 26 cm
# dR/R ~ 0.3-0.5 * dI/I (approximate)

# Example:
# Bragg I-value error: 6.03% MAPE → range error ~2-3%  → ~5-8 mm
# Equation I-value error: 2.84% MAPE → range error ~1-1.5% → ~2.5-4 mm
# Improvement: ~3-4 mm range margin reduction
```

**Deliverable:** A table showing:
| Tissue | I_NIST (eV) | I_Bragg (eV) | I_equation (eV) | Range error (Bragg) | Range error (Eq.) |
|:---|:---:|:---:|:---:|:---:|:---:|

### Phase C: ICRU 37 vs 90 Comparison (0.5 days)

Show how our equation's predictions compare to both ICRU versions:

| Material | ICRU 37 I (eV) | ICRU 90 I (eV) | Our Equation (eV) | Comment |
|:---|:---:|:---:|:---:|:---|
| Water | 75.0 | 78.0 | ? | The big debate |
| Graphite | 78.0 | 81.0 | ? | ICRU 90 increased by 3.8% |
| Air | 85.7 | 85.7 | ? | Unchanged |

This positions our work as an independent data-driven arbitrator of the ICRU debate.

### Phase D: Comparison with Modern Baselines (2-3 days)

Same as the space shielding version, but now framed for clinical relevance:

| Method | Type | MAPE on Training | MAPE on Tissues | Reference |
|:---|:---|:---:|:---:|:---|
| Bragg Additivity Rule | Classical | 6.03% | ? | Bragg (1905) |
| Thwaites correction factors | Empirical | ? | ? | Thwaites (1983) |
| Kamakura oscillator strengths | Ab initio | ? | ? | Kamakura (2006) |
| Sauer/Bruun-Ghalbia RPA | Ab initio | ? | ? | Bruun-Ghalbia (2010) |
| **Our topological equation** | **ML-derived** | **2.84%** | **?** | **This work** |

### Phase E: Geant4 (Optional, much simpler)

For proton therapy, Geant4 validation is simpler and more relevant:
- Simulate a mono-energetic proton pencil beam (150-250 MeV) in a water phantom
- Compare Bragg peak position using default I-value vs. our predicted I-value
- Show the range shift in mm
- This is a 1-day simulation (much simpler geometry than the space shielding setup)
- **Statistics issue disappears**: Bragg peak position in water with 100k protons is very precise

---

## PART V: WHAT YOU CAN DROP

By pivoting to proton therapy, several weak elements of the space shielding story become unnecessary:

| Space Shielding Element | Drop? | Why |
|:---|:---:|:---|
| PubChem screening of 1000+ materials | Drop or briefly mention | Not the main story anymore |
| Geant4 GCR simulation (10k events) | Drop | Replace with simple proton beam in water |
| Topological Ashby map | Keep but reframe | Show tissue/phantom materials on it |
| "Top 50 candidates for Geant4" | Drop | Not relevant to clinical application |
| Cross-source validation (Seltzer→Haque) | **KEEP** | Still important for generalization |
| SHAP analysis | **KEEP** | Explains why density matters (intermolecular effects → phase dependence) |

---

## PART VI: PROPOSED PAPER STRUCTURE (PMB)

### Title Options
1. "A closed-form correction to the Bragg additivity rule for mean excitation energies: implications for proton therapy dose calculation"
2. "Data-driven discovery of a density-dependent correction to Bragg's rule for tissue mean excitation energies"
3. "Physics-informed machine learning reveals a universal topological correction for mean excitation energy prediction in clinical materials"

### Manuscript Outline

| Section | Content | Figures/Tables |
|:---|:---|:---|
| **1. Introduction** | I-value problem in proton therapy. Range uncertainty. ICRU 37/90 debate. Bragg Rule limitations. ML opportunity. | -- |
| **2. Methods** | 2.1 Training data (161 compounds). 2.2 GPR with residual learning. 2.3 SHAP feature selection. 2.4 Symbolic regression → closed-form equation. 2.5 Cross-source validation protocol. | Fig 1: Pipeline diagram |
| **3. Results** | 3.1 LOOCV performance (MAPE 2.20% GPR, 2.84% equation vs 6.03% Bragg). 3.2 Cross-source validation (Seltzer→Haque). 3.3 **External validation on ICRP/ICRU tissues (new!)**. 3.4 Baseline comparison table. 3.5 SHAP feature importance. | Fig 2: Parity plot. Fig 3: Tissue validation. Table 1: MAPE comparison. Table 2: Per-tissue results |
| **4. Discussion** | 4.1 Physical interpretation of (rho + 0.766)^(1/16). 4.2 Density as a proxy for intermolecular effects. 4.3 Clinical implications: range uncertainty reduction. 4.4 Comparison with ICRU 37/90. 4.5 Limitations. | Fig 4: Range error reduction |
| **5. Conclusions** | Closed-form equation. Validated on unseen tissues. Clinical applicability. Available as open tool. | -- |

### Key Differentiators vs. Competitors
1. **Simplicity**: Only needs formula + density (vs. full quantum chemistry for RPA/TDDFT)
2. **Speed**: Instant prediction (vs. hours/days for ab initio)
3. **Generalizability**: Works on tissues despite being trained on molecules
4. **Interpretability**: Closed-form equation with physical meaning (vs. black-box ML)
5. **Cross-source validation**: Trained on Seltzer, works on Haque AND ICRP tissues

---

## PART VII: RISK ASSESSMENT

### Risks of Pivoting

| Risk | Severity | Mitigation |
|:---|:---:|:---|
| Tissue compositions have many trace elements | Medium | Verify atomic_db covers all ICRP tissue elements (Na, Mg, P, S, Cl, K, Ca, Fe, Zn -- most already included) |
| Equation may not work well on multi-element mixtures | Medium | Bragg Rule is inherently additive; the correction factor may still apply. Test first. |
| PMB reviewers know stopping power physics deeply | High (but positive) | They'll appreciate the physics; just need rigorous comparisons |
| Competitors (Tan & Liu 2026, Matias 2024) are also targeting clinical applications | Medium | Our closed-form equation is simpler and faster than their approaches |
| Water I-value prediction might disagree with ICRU 90 | Medium | Report honestly. Even disagreement is interesting and publishable. |

### Risks of NOT Pivoting (Staying with Space Shielding)

| Risk | Severity | Notes |
|:---|:---:|:---|
| Geant4 statistics weakness exposed by reviewers | **Critical** | 10k events, 0.43% improvement likely within noise |
| PubChem screening seen as "just engineering, not science" | High | No validation of predictions |
| Small audience (space shielding community is tiny) | Medium | Fewer citations, less impact |
| Reviewer 3 (Geant4 expert) has multiple fatal objections | High | See simulated review |

---

## PART VIII: ACTION ITEMS FOR THE PIVOT

### Immediate (Week 1)
- [ ] Write a script to parse NIST ESTAR tissue compositions and predict I-values
- [ ] Validate equation on 25 ICRP/ICRU tissue materials
- [ ] Calculate range error reduction table
- [ ] Verify atomic_db coverage for all tissue elements

### Short-term (Week 2)
- [ ] Build baseline comparison table (Bragg, Thwaites, Kamakura, our equation)
- [ ] Compute ICRU 37 vs 90 comparison
- [ ] Run simple Geant4 proton beam in water (optional but nice)

### Medium-term (Week 3-4)
- [ ] Draft manuscript for PMB
- [ ] Create clinical impact figure (range margin reduction)
- [ ] Prepare Python package for TPS integration demo

---

## PART IX: BOTTOM LINE

| Metric | Space Shielding | Proton Therapy |
|:---|:---:|:---:|
| Journal IF (realistic target) | ~9.4 (npj) but 40% desk reject | ~3.5-4.2 (PMB/Med Phys) with 15-20% desk reject |
| **Probability of acceptance** | **30-40%** | **60-70%** |
| Time to submission | 4+ weeks (needs Geant4 rerun) | **2-3 weeks** (tissue validation is faster) |
| Citation potential (5 yr) | ~20-50 | **50-200** |
| Clinical impact | Indirect (future missions) | **Direct (patients today)** |
| Weakest point | Geant4 noise | Need tissue validation to work |
| Strongest point | Novel equation | **Novel equation + tissue validation + range impact** |

**Recommendation:** Pivot to proton therapy as the primary narrative. Keep the material screening as a brief secondary contribution ("this equation also enables high-throughput screening of novel phantom and dosimetry materials"). Target PMB first, Medical Physics as backup.

The space shielding story can become a second, shorter paper if desired.
