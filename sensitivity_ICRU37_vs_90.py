"""
Sensitivity Analysis: ICRU 37 vs ICRU 90 Elemental I-values

ICRU 90 (2016) changed only 2 elemental/compound values relative to ICRU 37 (1984):
  - Carbon (graphite): 78.0 → 81.0 eV
  - Water (compound):  75.0 → 78.0 eV  (compound value, not elemental H/O)
  - Air:               85.7 → 85.7 eV  (unchanged, uncertainty reduced)

All other elemental I-values (H=19.2, N=82.0, O=95.0, ...) are identical.

This script quantifies the impact of the carbon I-value change on:
  1. I_Bragg for all 161 training compounds
  2. Equation predictions for all training compounds
  3. Equation predictions for 27 NIST tissue compositions
  4. Per-regime breakdown (gases, organics, heavy inorganics)

Source: NIST ESTAR update (2017), https://physics.nist.gov/PhysRefData/XrayMassCoef/tab1.html
"""

import pandas as pd
import numpy as np
import re
import os
import warnings

warnings.filterwarnings("ignore")

if '__file__' in globals():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
else:
    BASE_DIR = os.getcwd()

TRAIN_FILE = os.path.join(BASE_DIR, "train_data_cleaned_NISTupdate.csv")
NIST_FILE = os.path.join(BASE_DIR, "test", "NIST_ESTAR_I_values.csv")
PLOT_FILE = os.path.join(BASE_DIR, "Figure_ICRU37_vs_90_Sensitivity.png")

# ==========================================
# 1. Two versions of atomic_db
# ==========================================
# ICRU 37 (current — used in training)
atomic_db_ICRU37 = {
    'H': {'Z': 1, 'A': 1.008, 'I': 19.2},
    'He': {'Z': 2, 'A': 4.003, 'I': 41.8},
    'Li': {'Z': 3, 'A': 6.94, 'I': 40.0},
    'Be': {'Z': 4, 'A': 9.01, 'I': 63.7},
    'B': {'Z': 5, 'A': 10.81, 'I': 76.0},
    'C': {'Z': 6, 'A': 12.01, 'I': 78.0},   # <-- ICRU 37
    'N': {'Z': 7, 'A': 14.01, 'I': 82.0},
    'O': {'Z': 8, 'A': 16.00, 'I': 95.0},
    'F': {'Z': 9, 'A': 19.00, 'I': 115.0},
    'Ne': {'Z': 10, 'A': 20.18, 'I': 137.0},
    'Na': {'Z': 11, 'A': 22.99, 'I': 149.0},
    'Mg': {'Z': 12, 'A': 24.30, 'I': 156.0},
    'Al': {'Z': 13, 'A': 26.98, 'I': 166.0},
    'Si': {'Z': 14, 'A': 28.09, 'I': 173.0},
    'P': {'Z': 15, 'A': 30.97, 'I': 173.0},
    'S': {'Z': 16, 'A': 32.06, 'I': 180.0},
    'Cl': {'Z': 17, 'A': 35.45, 'I': 174.0},
    'Ar': {'Z': 18, 'A': 39.95, 'I': 188.0},
    'K': {'Z': 19, 'A': 39.10, 'I': 190.0},
    'Ca': {'Z': 20, 'A': 40.08, 'I': 191.0},
    'Ti': {'Z': 22, 'A': 47.87, 'I': 233.0},
    'Fe': {'Z': 26, 'A': 55.85, 'I': 286.0},
    'Cu': {'Z': 29, 'A': 63.55, 'I': 322.0},
    'Zn': {'Z': 30, 'A': 65.38, 'I': 330.0},
    'Ge': {'Z': 32, 'A': 72.64, 'I': 350.0},
    'Br': {'Z': 35, 'A': 79.90, 'I': 343.0},
    'Ag': {'Z': 47, 'A': 107.87, 'I': 470.0},
    'Sn': {'Z': 50, 'A': 118.71, 'I': 488.0},
    'I': {'Z': 53, 'A': 126.90, 'I': 491.0},
    'Xe': {'Z': 54, 'A': 131.29, 'I': 482.0},
    'Ba': {'Z': 56, 'A': 137.33, 'I': 491.0},
    'La': {'Z': 57, 'A': 138.91, 'I': 501.0},
    'Ce': {'Z': 58, 'A': 140.12, 'I': 523.0},
    'Gd': {'Z': 64, 'A': 157.25, 'I': 591.0},
    'W': {'Z': 74, 'A': 183.84, 'I': 727.0},
    'Pt': {'Z': 78, 'A': 195.08, 'I': 790.0},
    'Au': {'Z': 79, 'A': 196.97, 'I': 790.0},
    'Pb': {'Z': 82, 'A': 207.2, 'I': 823.0},
    'U': {'Z': 92, 'A': 238.03, 'I': 890.0},
}

# ICRU 90 — only carbon changes
atomic_db_ICRU90 = {k: dict(v) for k, v in atomic_db_ICRU37.items()}
atomic_db_ICRU90['C']['I'] = 81.0  # <-- ICRU 90 change

# Z-indexed versions for NIST tissue parsing
atomic_db_by_Z_37 = {v['Z']: {'sym': k, 'A': v['A'], 'I': v['I']} for k, v in atomic_db_ICRU37.items()}
atomic_db_by_Z_90 = {v['Z']: {'sym': k, 'A': v['A'], 'I': v['I']} for k, v in atomic_db_ICRU90.items()}


# ==========================================
# 2. Shared functions
# ==========================================
def parse_formula(formula):
    """Parse chemical formula like 'C6H12O6' into {'C': 6, 'H': 12, 'O': 6}"""
    pattern = re.findall(r'([A-Z][a-z]*)(\d*\.?\d*)', str(formula))
    elements = {}
    for sym, count in pattern:
        cnt = float(count) if count else 1.0
        elements[sym] = elements.get(sym, 0) + cnt
    return elements


def compute_I_bragg_formula(formula, atomic_db):
    """Compute Bragg Rule I-value from chemical formula."""
    elements = parse_formula(formula)
    num, den = 0.0, 0.0
    for sym, count in elements.items():
        if sym not in atomic_db:
            return None
        info = atomic_db[sym]
        w = count * info['A']  # proportional to mass
        term = w * (info['Z'] / info['A'])
        num += term * np.log(info['I'])
        den += term
    if den == 0:
        return None
    return np.exp(num / den)


def parse_nist_composition(comp_str):
    """Parse 'Z=1:0.101866; Z=6:0.100020; ...' into {Z: weight_fraction}"""
    comp = {}
    for pair in comp_str.split(';'):
        pair = pair.strip()
        if not pair:
            continue
        match = re.match(r'Z=(\d+):([\d.]+)', pair)
        if match:
            comp[int(match.group(1))] = float(match.group(2))
    return comp


def compute_I_bragg_nist(composition, atomic_db_by_Z):
    """Compute Bragg Rule I-value from NIST Z:wt composition."""
    num, den = 0.0, 0.0
    for Z, wt in composition.items():
        if Z not in atomic_db_by_Z:
            continue
        info = atomic_db_by_Z[Z]
        term = wt * (Z / info['A'])
        num += term * np.log(info['I'])
        den += term
    if den == 0:
        return None
    return np.exp(num / den)


def topological_equation(I_bragg, density):
    """I_pred = I_Bragg * (rho + 0.766)^(1/16)"""
    return I_bragg * (density + 0.766) ** (1.0 / 16.0)


def contains_carbon_formula(formula):
    """Check if formula contains carbon."""
    elements = parse_formula(formula)
    return 'C' in elements


def carbon_weight_fraction_formula(formula, atomic_db):
    """Get carbon weight fraction from formula."""
    elements = parse_formula(formula)
    if 'C' not in elements:
        return 0.0
    total_mass = sum(cnt * atomic_db[sym]['A'] for sym, cnt in elements.items() if sym in atomic_db)
    if total_mass == 0:
        return 0.0
    return elements['C'] * atomic_db['C']['A'] / total_mass


# ==========================================
# 3. Analysis on Training Compounds
# ==========================================
def analyze_training():
    """Compare ICRU 37 vs 90 on 161 training compounds."""
    df = pd.read_csv(TRAIN_FILE)
    print(f"Training compounds loaded: {len(df)}")

    results = []
    for _, row in df.iterrows():
        formula = row['Formula']
        density = float(row['Density'])
        I_exp = float(row['I_exp'])
        state = str(row['State']).strip().lower()

        I_bragg_37 = compute_I_bragg_formula(formula, atomic_db_ICRU37)
        I_bragg_90 = compute_I_bragg_formula(formula, atomic_db_ICRU90)

        if I_bragg_37 is None or I_bragg_90 is None:
            continue

        I_eq_37 = topological_equation(I_bragg_37, density)
        I_eq_90 = topological_equation(I_bragg_90, density)

        has_C = contains_carbon_formula(formula)
        C_frac = carbon_weight_fraction_formula(formula, atomic_db_ICRU37)

        # Classify regime
        if density < 0.01:
            regime = 'Gas'
        elif density <= 2.0:
            regime = 'Organic/Light'
        else:
            regime = 'Heavy Inorganic'

        results.append({
            'Name': row['Name'],
            'Formula': formula,
            'Density': density,
            'State': state,
            'I_exp': I_exp,
            'Regime': regime,
            'Has_Carbon': has_C,
            'C_wt_frac': C_frac,
            'I_Bragg_37': I_bragg_37,
            'I_Bragg_90': I_bragg_90,
            'I_Eq_37': I_eq_37,
            'I_Eq_90': I_eq_90,
            'dI_Bragg': I_bragg_90 - I_bragg_37,
            'dI_Bragg_%': (I_bragg_90 - I_bragg_37) / I_bragg_37 * 100,
            'dI_Eq': I_eq_90 - I_eq_37,
            'dI_Eq_%': (I_eq_90 - I_eq_37) / I_eq_37 * 100,
            'Err_37_%': abs(I_eq_37 - I_exp) / I_exp * 100,
            'Err_90_%': abs(I_eq_90 - I_exp) / I_exp * 100,
        })

    return pd.DataFrame(results)


# ==========================================
# 4. Analysis on NIST Tissues
# ==========================================
TISSUE_TARGETS = [99, 103, 111, 118, 119, 120, 123, 126, 139, 156, 160,
                  190, 191, 199, 200, 201, 202, 203, 204, 250, 258, 261,
                  262, 263, 264, 276, 277]

def analyze_tissues():
    """Compare ICRU 37 vs 90 on 27 NIST tissue compositions."""
    df = pd.read_csv(NIST_FILE)
    df_tissues = df[df['matno'].isin(TISSUE_TARGETS)].copy()

    results = []
    for _, row in df_tissues.iterrows():
        name = row['Name']
        density = float(row['Density (g/cm3)'])
        I_nist = float(row['Mean Excitation Energy I (eV)'])
        comp = parse_nist_composition(row['Composition (Z:wt)'])

        # Carbon weight fraction
        C_frac = comp.get(6, 0.0)
        has_C = C_frac > 0

        I_bragg_37 = compute_I_bragg_nist(comp, atomic_db_by_Z_37)
        I_bragg_90 = compute_I_bragg_nist(comp, atomic_db_by_Z_90)

        if I_bragg_37 is None:
            continue

        I_eq_37 = topological_equation(I_bragg_37, density)
        I_eq_90 = topological_equation(I_bragg_90, density)

        results.append({
            'Name': name,
            'Density': density,
            'I_NIST': I_nist,
            'Has_Carbon': has_C,
            'C_wt_frac': C_frac,
            'I_Bragg_37': I_bragg_37,
            'I_Bragg_90': I_bragg_90,
            'I_Eq_37': I_eq_37,
            'I_Eq_90': I_eq_90,
            'dI_Bragg': I_bragg_90 - I_bragg_37,
            'dI_Bragg_%': (I_bragg_90 - I_bragg_37) / I_bragg_37 * 100,
            'dI_Eq': I_eq_90 - I_eq_37,
            'dI_Eq_%': (I_eq_90 - I_eq_37) / I_eq_37 * 100,
            'Err_37_%': abs(I_eq_37 - I_nist) / I_nist * 100,
            'Err_90_%': abs(I_eq_90 - I_nist) / I_nist * 100,
        })

    return pd.DataFrame(results)


# ==========================================
# 5. Main
# ==========================================
def main():
    print("=" * 90)
    print("SENSITIVITY ANALYSIS: ICRU 37 vs ICRU 90 Elemental I-values")
    print("Only change: Carbon 78.0 eV (ICRU 37) → 81.0 eV (ICRU 90)")
    print("All other elemental I-values are identical between ICRU 37 and ICRU 90.")
    print("=" * 90)

    # ---- Training compounds ----
    print("\n" + "=" * 90)
    print("PART 1: IMPACT ON 161 TRAINING COMPOUNDS")
    print("=" * 90)

    df_train = analyze_training()

    n_with_C = df_train['Has_Carbon'].sum()
    n_without_C = len(df_train) - n_with_C
    print(f"\n  Compounds containing carbon: {n_with_C}/{len(df_train)}")
    print(f"  Compounds without carbon:    {n_without_C}/{len(df_train)} (unaffected)")

    # Overall shift statistics
    df_C = df_train[df_train['Has_Carbon']].copy()
    print(f"\n  For {n_with_C} carbon-containing compounds:")
    print(f"    I_Bragg shift:   mean = +{df_C['dI_Bragg_%'].mean():.3f}%, "
          f"max = +{df_C['dI_Bragg_%'].max():.3f}%")
    print(f"    I_Equation shift: mean = +{df_C['dI_Eq_%'].mean():.3f}%, "
          f"max = +{df_C['dI_Eq_%'].max():.3f}%")

    # MAPE comparison
    mape_37 = df_train['Err_37_%'].mean()
    mape_90 = df_train['Err_90_%'].mean()
    print(f"\n  Equation MAPE (ICRU 37): {mape_37:.3f}%")
    print(f"  Equation MAPE (ICRU 90): {mape_90:.3f}%")
    print(f"  Difference:              {mape_90 - mape_37:+.3f}%")

    # Per-regime breakdown
    print(f"\n  {'Regime':<20} | {'N':>4} | {'MAPE(37)':>9} | {'MAPE(90)':>9} | {'Δ':>7}")
    print("  " + "-" * 60)
    for regime in ['Gas', 'Organic/Light', 'Heavy Inorganic']:
        df_r = df_train[df_train['Regime'] == regime]
        if len(df_r) == 0:
            continue
        m37 = df_r['Err_37_%'].mean()
        m90 = df_r['Err_90_%'].mean()
        print(f"  {regime:<20} | {len(df_r):>4} | {m37:>8.3f}% | {m90:>8.3f}% | {m90 - m37:>+6.3f}%")

    # Top 10 most affected compounds
    print(f"\n  Top 10 Most Affected Compounds (by I_Bragg shift):")
    print(f"  {'Name':<35} | {'C wt%':>5} | {'I_B(37)':>7} | {'I_B(90)':>7} | {'Shift':>7} | {'Err37':>6} | {'Err90':>6}")
    print("  " + "-" * 90)
    top10 = df_C.nlargest(10, 'dI_Bragg_%')
    for _, r in top10.iterrows():
        name = str(r['Name'])[:33]
        print(f"  {name:<35} | {r['C_wt_frac']*100:>4.1f}% | {r['I_Bragg_37']:>7.1f} | {r['I_Bragg_90']:>7.1f} | "
              f"+{r['dI_Bragg_%']:>5.2f}% | {r['Err_37_%']:>5.2f}% | {r['Err_90_%']:>5.2f}%")

    # ---- NIST tissues ----
    print("\n" + "=" * 90)
    print("PART 2: IMPACT ON 27 NIST TISSUE COMPOSITIONS")
    print("=" * 90)

    df_tissue = analyze_tissues()

    n_with_C_t = df_tissue['Has_Carbon'].sum()
    print(f"\n  Tissues containing carbon: {n_with_C_t}/{len(df_tissue)}")

    df_C_t = df_tissue[df_tissue['Has_Carbon']].copy()
    if len(df_C_t) > 0:
        print(f"    I_Bragg shift:   mean = +{df_C_t['dI_Bragg_%'].mean():.3f}%, "
              f"max = +{df_C_t['dI_Bragg_%'].max():.3f}%")

    mape_37_t = df_tissue['Err_37_%'].mean()
    mape_90_t = df_tissue['Err_90_%'].mean()
    print(f"\n  Tissue Equation MAPE (ICRU 37): {mape_37_t:.3f}%")
    print(f"  Tissue Equation MAPE (ICRU 90): {mape_90_t:.3f}%")
    print(f"  Difference:                     {mape_90_t - mape_37_t:+.3f}%")

    # Per-tissue comparison
    print(f"\n  {'Tissue':<42} | {'C wt%':>5} | {'I_NIST':>6} | {'Eq(37)':>6} | {'Eq(90)':>6} | {'Err37':>6} | {'Err90':>6} | {'Better':>6}")
    print("  " + "-" * 105)
    for _, r in df_tissue.iterrows():
        name = str(r['Name'])[:40]
        better = "ICRU90" if r['Err_90_%'] < r['Err_37_%'] else "ICRU37" if r['Err_37_%'] < r['Err_90_%'] else "same"
        print(f"  {name:<42} | {r['C_wt_frac']*100:>4.1f}% | {r['I_NIST']:>6.1f} | {r['I_Eq_37']:>6.1f} | "
              f"{r['I_Eq_90']:>6.1f} | {r['Err_37_%']:>5.2f}% | {r['Err_90_%']:>5.2f}% | {better}")

    # ---- Key finding: does ICRU 90 reduce tissue bias? ----
    print("\n" + "=" * 90)
    print("PART 3: DOES ICRU 90 REDUCE THE SYSTEMATIC TISSUE UNDERESTIMATION?")
    print("=" * 90)

    # Signed errors (positive = overshoot, negative = undershoot)
    df_tissue['SignedErr_37'] = (df_tissue['I_Eq_37'] - df_tissue['I_NIST']) / df_tissue['I_NIST'] * 100
    df_tissue['SignedErr_90'] = (df_tissue['I_Eq_90'] - df_tissue['I_NIST']) / df_tissue['I_NIST'] * 100

    # Soft tissues (water-rich, density ~1.0)
    soft_names = ['ADIPOSE', 'BLOOD', 'BRAIN', 'EYE LENS', 'LUNG', 'MUSCLE', 'SKIN',
                  'TESTES', 'TISSUE, SOFT', 'WATER']
    df_soft = df_tissue[df_tissue['Name'].str.upper().apply(
        lambda n: any(s in n for s in soft_names))]

    if len(df_soft) > 0:
        mean_signed_37 = df_soft['SignedErr_37'].mean()
        mean_signed_90 = df_soft['SignedErr_90'].mean()
        mape_soft_37 = df_soft['Err_37_%'].mean()
        mape_soft_90 = df_soft['Err_90_%'].mean()

        print(f"\n  Soft tissues ({len(df_soft)} materials):")
        print(f"    Mean signed error (ICRU 37): {mean_signed_37:+.2f}%  {'← systematic undershoot' if mean_signed_37 < -1 else ''}")
        print(f"    Mean signed error (ICRU 90): {mean_signed_90:+.2f}%  {'← closer to zero' if abs(mean_signed_90) < abs(mean_signed_37) else ''}")
        print(f"    MAPE (ICRU 37):              {mape_soft_37:.2f}%")
        print(f"    MAPE (ICRU 90):              {mape_soft_90:.2f}%")

    # Overall signed error
    mean_all_37 = df_tissue['SignedErr_37'].mean()
    mean_all_90 = df_tissue['SignedErr_90'].mean()
    print(f"\n  All tissues ({len(df_tissue)} materials):")
    print(f"    Mean signed error (ICRU 37): {mean_all_37:+.2f}%")
    print(f"    Mean signed error (ICRU 90): {mean_all_90:+.2f}%")

    # ---- Proton range error comparison ----
    print("\n" + "=" * 90)
    print("PART 4: RANGE ERROR IMPLICATIONS (dR/R ~ 0.8 * dI/I)")
    print("=" * 90)

    if len(df_soft) > 0:
        for depth_cm in [10, 20, 30]:
            dR_37 = 0.8 * (mape_soft_37 / 100) * depth_cm * 10  # mm
            dR_90 = 0.8 * (mape_soft_90 / 100) * depth_cm * 10
            print(f"  At {depth_cm} cm depth: ICRU37 range error = {dR_37:.2f} mm, ICRU90 = {dR_90:.2f} mm")

    # ---- Summary ----
    print("\n" + "=" * 90)
    print("SUMMARY")
    print("=" * 90)
    print(f"""
  ICRU 90 changes only carbon: 78.0 → 81.0 eV (+3.8%)

  Impact on training compounds (161):
    MAPE changes from {mape_37:.3f}% to {mape_90:.3f}% ({mape_90 - mape_37:+.3f}%)

  Impact on tissues (27):
    MAPE changes from {mape_37_t:.3f}% to {mape_90_t:.3f}% ({mape_90_t - mape_37_t:+.3f}%)

  The equation is {'ROBUST' if abs(mape_90 - mape_37) < 0.3 else 'SENSITIVE'} to ICRU version choice.
  Maximum I_Bragg shift from ICRU 37→90: +{df_C['dI_Bragg_%'].max():.2f}% (pure carbon compounds).
  For typical tissues (C ~10%): I_Bragg shifts by ~{df_C_t['dI_Bragg_%'].mean():.2f}%.

  Note: NIST ESTAR reference I-values for tissues are computed using ICRU 37
  elemental inputs. A fair ICRU 90 comparison would require ICRU 90 reference
  tissue I-values, which are not publicly available. The analysis above shows
  the equation's sensitivity to the input elemental I-values.
""")

    # ==========================================
    # 6. Figure
    # ==========================================
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

        # --- Panel A: I_Bragg shift vs carbon fraction ---
        ax = axes[0]
        sc = ax.scatter(df_train['C_wt_frac'] * 100, df_train['dI_Bragg_%'],
                        c=df_train['Density'], cmap='viridis', s=40, alpha=0.7,
                        edgecolors='black', linewidth=0.4)
        ax.set_xlabel('Carbon Weight Fraction (%)', fontsize=12, fontweight='bold')
        ax.set_ylabel('$\\Delta I_{Bragg}$ ICRU 37→90 (%)', fontsize=12, fontweight='bold')
        ax.set_title('(a) Training Compounds: $I_{Bragg}$ Shift', fontsize=13)
        ax.axhline(y=0, color='gray', linestyle='--', lw=1)
        cbar = plt.colorbar(sc, ax=ax, shrink=0.8)
        cbar.set_label('Density (g/cm³)', fontsize=10)
        ax.grid(True, linestyle=':', alpha=0.5)

        # --- Panel B: Per-tissue MAPE comparison ---
        ax2 = axes[1]
        df_tissue_sorted = df_tissue.sort_values('I_NIST')
        x = np.arange(len(df_tissue_sorted))
        w = 0.35
        ax2.barh(x - w/2, df_tissue_sorted['Err_37_%'].values, w,
                 label='ICRU 37 (C=78 eV)', color='steelblue', alpha=0.8, edgecolor='black', linewidth=0.4)
        ax2.barh(x + w/2, df_tissue_sorted['Err_90_%'].values, w,
                 label='ICRU 90 (C=81 eV)', color='coral', alpha=0.8, edgecolor='black', linewidth=0.4)
        ax2.set_yticks(x)
        ax2.set_yticklabels([n[:25] for n in df_tissue_sorted['Name'].values], fontsize=6)
        ax2.set_xlabel('Equation Error vs NIST (%)', fontsize=12, fontweight='bold')
        ax2.set_title('(b) Tissue Errors: ICRU 37 vs 90', fontsize=13)
        ax2.legend(fontsize=9, loc='lower right')
        ax2.grid(True, axis='x', linestyle=':', alpha=0.5)

        # --- Panel C: Signed error shift for soft tissues ---
        ax3 = axes[2]
        if len(df_soft) > 0:
            df_soft_sorted = df_soft.sort_values('I_NIST')
            x3 = np.arange(len(df_soft_sorted))
            ax3.barh(x3 - w/2, df_soft_sorted['SignedErr_37'].values, w,
                     label='ICRU 37', color='steelblue', alpha=0.8, edgecolor='black', linewidth=0.4)
            ax3.barh(x3 + w/2, df_soft_sorted['SignedErr_90'].values, w,
                     label='ICRU 90', color='coral', alpha=0.8, edgecolor='black', linewidth=0.4)
            ax3.set_yticks(x3)
            ax3.set_yticklabels([n[:25] for n in df_soft_sorted['Name'].values], fontsize=7)
            ax3.axvline(x=0, color='black', lw=1.5)
            ax3.set_xlabel('Signed Error (%)', fontsize=12, fontweight='bold')
            ax3.set_title('(c) Soft Tissue Bias: ICRU 37 vs 90', fontsize=13)
            ax3.legend(fontsize=9)
            ax3.grid(True, axis='x', linestyle=':', alpha=0.5)

        plt.tight_layout()
        plt.savefig(PLOT_FILE, dpi=300, bbox_inches='tight')
        print(f"Figure saved as '{PLOT_FILE}'")

    except Exception as e:
        print(f"Plot skipped: {e}")


if __name__ == "__main__":
    main()
