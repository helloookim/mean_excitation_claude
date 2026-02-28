"""
Tissue Validation: Apply the Topological Equation to ICRP/ICRU Tissue Compositions

This script is the centerpiece of the PMB (Physics in Medicine & Biology) submission.
It validates the equation I = I_Bragg * (rho + 0.766)^(1/16) on tissue-equivalent
materials from NIST ESTAR that were NEVER in the training set.

Input:  test/NIST_ESTAR_I_values.csv  (Z:wt composition format)
Output: Per-tissue predictions, MAPE by category, range error conversion
"""

import pandas as pd
import numpy as np
import re
import os
import warnings
from sklearn.metrics import mean_absolute_percentage_error

warnings.filterwarnings("ignore")

if '__file__' in globals():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
else:
    BASE_DIR = os.getcwd()

NIST_FILE = os.path.join(BASE_DIR, "test", "NIST_ESTAR_I_values.csv")
PLOT_FILE = os.path.join(BASE_DIR, "Figure_Tissue_Validation.png")

# ==========================================
# 1. Atomic Database (indexed by Z for NIST format)
# ==========================================
# Elemental I-values from ICRU 37 / NIST ESTAR
atomic_db_by_Z = {
    1:  {'sym': 'H',  'A': 1.008,  'I': 19.2},
    2:  {'sym': 'He', 'A': 4.003,  'I': 41.8},
    3:  {'sym': 'Li', 'A': 6.94,   'I': 40.0},
    4:  {'sym': 'Be', 'A': 9.01,   'I': 63.7},
    5:  {'sym': 'B',  'A': 10.81,  'I': 76.0},
    6:  {'sym': 'C',  'A': 12.01,  'I': 78.0},
    7:  {'sym': 'N',  'A': 14.01,  'I': 82.0},
    8:  {'sym': 'O',  'A': 16.00,  'I': 95.0},
    9:  {'sym': 'F',  'A': 19.00,  'I': 115.0},
    10: {'sym': 'Ne', 'A': 20.18,  'I': 137.0},
    11: {'sym': 'Na', 'A': 22.99,  'I': 149.0},
    12: {'sym': 'Mg', 'A': 24.30,  'I': 156.0},
    13: {'sym': 'Al', 'A': 26.98,  'I': 166.0},
    14: {'sym': 'Si', 'A': 28.09,  'I': 173.0},
    15: {'sym': 'P',  'A': 30.97,  'I': 173.0},
    16: {'sym': 'S',  'A': 32.06,  'I': 180.0},
    17: {'sym': 'Cl', 'A': 35.45,  'I': 174.0},
    18: {'sym': 'Ar', 'A': 39.95,  'I': 188.0},
    19: {'sym': 'K',  'A': 39.10,  'I': 190.0},
    20: {'sym': 'Ca', 'A': 40.08,  'I': 191.0},
    22: {'sym': 'Ti', 'A': 47.87,  'I': 233.0},
    26: {'sym': 'Fe', 'A': 55.85,  'I': 286.0},
    30: {'sym': 'Zn', 'A': 65.38,  'I': 330.0},
    58: {'sym': 'Ce', 'A': 140.12, 'I': 523.0},
}

# ==========================================
# 2. Target tissue material numbers from NIST ESTAR
# ==========================================
# Grouped by clinical category
TISSUE_TARGETS = {
    'Biological Tissues (ICRP)': [103, 118, 119, 120, 123, 156, 190, 201, 202, 250, 258, 261],
    'Tissue-Equivalent Phantoms': [99, 111, 126, 191, 199, 200, 203, 204, 262],
    'Dosimeters': [139, 160],
    'Tissue-Equivalent Gases': [263, 264],
    'Water': [276, 277],
}

ALL_TARGETS = []
for v in TISSUE_TARGETS.values():
    ALL_TARGETS.extend(v)


# ==========================================
# 3. Parse NIST composition string
# ==========================================
def parse_nist_composition(comp_str):
    """Parse 'Z=1:0.101866; Z=6:0.100020; ...' into {Z: weight_fraction}"""
    comp = {}
    pairs = comp_str.split(';')
    for pair in pairs:
        pair = pair.strip()
        if not pair:
            continue
        match = re.match(r'Z=(\d+):([\d.]+)', pair)
        if match:
            Z = int(match.group(1))
            wt = float(match.group(2))
            comp[Z] = wt
    return comp


def compute_I_bragg(composition):
    """
    Compute Bragg Rule I-value from weight fractions.

    ln(I_Bragg) = sum(w_i * Z_i/A_i * ln(I_i)) / sum(w_i * Z_i/A_i)

    where w_i = weight fraction, Z_i = atomic number, A_i = atomic mass,
    I_i = elemental mean excitation energy.
    """
    num = 0.0  # numerator: sum(w_i * Z_i/A_i * ln(I_i))
    den = 0.0  # denominator: sum(w_i * Z_i/A_i)

    for Z, wt in composition.items():
        if Z not in atomic_db_by_Z:
            print(f"  WARNING: Z={Z} not in atomic_db, skipping (wt={wt:.6f})")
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


# ==========================================
# 4. Main
# ==========================================
def main():
    print("=" * 80)
    print("TISSUE VALIDATION: Topological Equation on ICRP/ICRU Tissue Compositions")
    print("Data source: NIST ESTAR (ICRU Report 37)")
    print("These materials are NOT in the training set.")
    print("=" * 80)

    df = pd.read_csv(NIST_FILE)

    # Filter to target materials
    df_tissues = df[df['matno'].isin(ALL_TARGETS)].copy()
    print(f"\nFound {len(df_tissues)} tissue materials in NIST ESTAR.\n")

    results = []

    for _, row in df_tissues.iterrows():
        matno = row['matno']
        name = row['Name']
        density = float(row['Density (g/cm3)'])
        I_nist = float(row['Mean Excitation Energy I (eV)'])
        comp_str = row['Composition (Z:wt)']

        comp = parse_nist_composition(comp_str)
        I_bragg = compute_I_bragg(comp)

        if I_bragg is None:
            print(f"  SKIP: {name} (could not compute I_Bragg)")
            continue

        I_pred = topological_equation(I_bragg, density)

        err_bragg = abs(I_bragg - I_nist) / I_nist * 100
        err_eq = abs(I_pred - I_nist) / I_nist * 100

        # Determine category
        category = 'Other'
        for cat, matnos in TISSUE_TARGETS.items():
            if matno in matnos:
                category = cat
                break

        results.append({
            'matno': matno,
            'Name': name,
            'Category': category,
            'Density': density,
            'I_NIST': I_nist,
            'I_Bragg': I_bragg,
            'I_Equation': I_pred,
            'Error_Bragg_%': err_bragg,
            'Error_Eq_%': err_eq,
        })

    df_results = pd.DataFrame(results)

    # ==========================================
    # 5. Print per-tissue results
    # ==========================================
    print(f"{'Name':<42} | {'rho':>5} | {'I_NIST':>6} | {'I_Bragg':>7} | {'I_Eq':>6} | {'Err_B':>6} | {'Err_E':>6}")
    print("-" * 95)

    for cat in TISSUE_TARGETS.keys():
        df_cat = df_results[df_results['Category'] == cat]
        if len(df_cat) == 0:
            continue
        print(f"\n  --- {cat} ---")
        for _, r in df_cat.iterrows():
            better = '<--' if r['Error_Eq_%'] < r['Error_Bragg_%'] else ''
            print(f"  {r['Name']:<40} | {r['Density']:>5.3f} | {r['I_NIST']:>6.1f} | {r['I_Bragg']:>7.1f} | {r['I_Equation']:>6.1f} | {r['Error_Bragg_%']:>5.2f}% | {r['Error_Eq_%']:>5.2f}% {better}")

    # ==========================================
    # 6. MAPE by category and overall
    # ==========================================
    print("\n" + "=" * 80)
    print("MAPE SUMMARY")
    print("=" * 80)
    print(f"{'Category':<40} | {'N':>3} | {'Bragg MAPE':>10} | {'Eq MAPE':>10} | {'Improvement':>11}")
    print("-" * 85)

    for cat in TISSUE_TARGETS.keys():
        df_cat = df_results[df_results['Category'] == cat]
        if len(df_cat) == 0:
            continue
        mape_b = df_cat['Error_Bragg_%'].mean()
        mape_e = df_cat['Error_Eq_%'].mean()
        improvement = mape_b - mape_e
        sign = '+' if improvement > 0 else ''
        print(f"  {cat:<38} | {len(df_cat):>3} | {mape_b:>9.2f}% | {mape_e:>9.2f}% | {sign}{improvement:>9.2f}%")

    # Overall
    mape_bragg_all = df_results['Error_Bragg_%'].mean()
    mape_eq_all = df_results['Error_Eq_%'].mean()
    improvement_all = mape_bragg_all - mape_eq_all
    print("-" * 85)
    print(f"  {'OVERALL':<38} | {len(df_results):>3} | {mape_bragg_all:>9.2f}% | {mape_eq_all:>9.2f}% | +{improvement_all:>9.2f}%")

    # Soft tissues only (the clinically most important group)
    soft_tissue_matnos = [103, 118, 123, 156, 190, 201, 202, 250, 258, 261, 262]
    df_soft = df_results[df_results['matno'].isin(soft_tissue_matnos)]
    if len(df_soft) > 0:
        mape_b_soft = df_soft['Error_Bragg_%'].mean()
        mape_e_soft = df_soft['Error_Eq_%'].mean()
        print(f"  {'SOFT TISSUES ONLY':<38} | {len(df_soft):>3} | {mape_b_soft:>9.2f}% | {mape_e_soft:>9.2f}% | +{mape_b_soft - mape_e_soft:>9.2f}%")

    # ==========================================
    # 7. Range Error Conversion (Proton Therapy)
    # ==========================================
    print("\n" + "=" * 80)
    print("PROTON RANGE ERROR CONVERSION")
    print("Using dR/R ~ 0.8 * dI/I  (Andreo 2009)")
    print("=" * 80)

    depths_cm = [10, 20, 30]
    print(f"\n{'Tissue':<30} | {'dI/I Bragg':>9} | {'dI/I Eq':>8} |", end="")
    for d in depths_cm:
        print(f" dR@{d}cm(B) | dR@{d}cm(E) |", end="")
    print()
    print("-" * 130)

    # Focus on key clinical tissues
    key_tissues = [118, 119, 120, 123, 156, 190, 201, 250, 261]
    df_key = df_results[df_results['matno'].isin(key_tissues)]

    for _, r in df_key.iterrows():
        dI_bragg = r['Error_Bragg_%'] / 100.0
        dI_eq = r['Error_Eq_%'] / 100.0
        name_short = r['Name'][:28]
        print(f"  {name_short:<28} | {dI_bragg*100:>8.2f}% | {dI_eq*100:>7.2f}% |", end="")
        for d in depths_cm:
            dR_bragg_mm = 0.8 * dI_bragg * d * 10  # convert cm to mm
            dR_eq_mm = 0.8 * dI_eq * d * 10
            print(f" {dR_bragg_mm:>7.2f}mm | {dR_eq_mm:>7.2f}mm |", end="")
        print()

    # Average range improvement
    print("\n--- Average Range Error Improvement (soft tissues) ---")
    if len(df_soft) > 0:
        avg_dI_bragg = df_soft['Error_Bragg_%'].mean() / 100.0
        avg_dI_eq = df_soft['Error_Eq_%'].mean() / 100.0
        for d in depths_cm:
            dR_b = 0.8 * avg_dI_bragg * d * 10
            dR_e = 0.8 * avg_dI_eq * d * 10
            improvement_mm = dR_b - dR_e
            print(f"  At {d} cm depth: Bragg = {dR_b:.2f} mm, Equation = {dR_e:.2f} mm, Improvement = {improvement_mm:.2f} mm")

    # ==========================================
    # 8. Parity Plot (Figure for manuscript)
    # ==========================================
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # --- Panel A: Tissue parity plot ---
        ax = axes[0]
        I_nist_all = df_results['I_NIST'].values
        I_bragg_all = df_results['I_Bragg'].values
        I_eq_all = df_results['I_Equation'].values

        max_val = max(I_nist_all.max(), I_bragg_all.max(), I_eq_all.max()) + 5
        ax.plot([0, max_val], [0, max_val], 'k--', lw=2, label='Perfect Agreement', zorder=1)

        # Color by category
        colors = {
            'Biological Tissues (ICRP)': ('royalblue', 'crimson'),
            'Tissue-Equivalent Phantoms': ('steelblue', 'orangered'),
            'Dosimeters': ('cadetblue', 'salmon'),
            'Tissue-Equivalent Gases': ('lightblue', 'lightsalmon'),
            'Water': ('navy', 'darkred'),
        }

        for cat in TISSUE_TARGETS.keys():
            df_cat = df_results[df_results['Category'] == cat]
            if len(df_cat) == 0:
                continue
            c_b, c_e = colors.get(cat, ('blue', 'red'))
            ax.scatter(df_cat['I_NIST'], df_cat['I_Bragg'], alpha=0.5, marker='s', s=50,
                       c=c_b, edgecolors='none', zorder=2)
            ax.scatter(df_cat['I_NIST'], df_cat['I_Equation'], alpha=0.8, marker='o', s=60,
                       c=c_e, edgecolors='black', linewidth=0.8, zorder=3)

        # Dummy entries for legend
        ax.scatter([], [], marker='s', c='royalblue', s=50, label=f'Bragg Rule (MAPE: {mape_bragg_all:.2f}%)')
        ax.scatter([], [], marker='o', c='crimson', s=60, edgecolors='black', label=f'Topological Eq. (MAPE: {mape_eq_all:.2f}%)')

        ax.set_xlabel('NIST/ICRU Reference $I$-value (eV)', fontsize=13, fontweight='bold')
        ax.set_ylabel('Predicted $I$-value (eV)', fontsize=13, fontweight='bold')
        ax.set_title('(a) External Validation on ICRP/ICRU Tissues', fontsize=14)
        ax.legend(fontsize=10, loc='upper left', framealpha=0.9)
        ax.grid(True, linestyle=':', alpha=0.6)

        # --- Panel B: Per-tissue error comparison ---
        ax2 = axes[1]
        # Sort by I_NIST for visual clarity
        df_sorted = df_results.sort_values('I_NIST')
        x_pos = np.arange(len(df_sorted))
        bar_width = 0.35

        bars1 = ax2.bar(x_pos - bar_width/2, df_sorted['Error_Bragg_%'].values, bar_width,
                        label='Bragg Rule', color='royalblue', alpha=0.7, edgecolor='black', linewidth=0.5)
        bars2 = ax2.bar(x_pos + bar_width/2, df_sorted['Error_Eq_%'].values, bar_width,
                        label='Topological Eq.', color='crimson', alpha=0.7, edgecolor='black', linewidth=0.5)

        ax2.set_ylabel('Absolute Percentage Error (%)', fontsize=13, fontweight='bold')
        ax2.set_title('(b) Per-Tissue Error Comparison', fontsize=14)
        ax2.set_xticks(x_pos)
        short_names = [n[:18] for n in df_sorted['Name'].values]
        ax2.set_xticklabels(short_names, rotation=60, ha='right', fontsize=6)
        ax2.legend(fontsize=10, loc='upper right')
        ax2.grid(True, axis='y', linestyle=':', alpha=0.6)

        plt.tight_layout()
        plt.savefig(PLOT_FILE, dpi=300, bbox_inches='tight')
        print(f"\nFigure saved as '{PLOT_FILE}'")

    except Exception as e:
        print(f"\nPlot skipped: {e}")

    # ==========================================
    # 9. GO / NO-GO Assessment
    # ==========================================
    print("\n" + "=" * 80)
    print("GO / NO-GO ASSESSMENT FOR PMB SUBMISSION")
    print("=" * 80)

    if mape_eq_all < 2:
        verdict = "EXCEPTIONAL -- PMB is almost guaranteed"
    elif mape_eq_all < 4:
        verdict = "GOOD -- proceed with full PMB plan"
    elif mape_eq_all < 6:
        verdict = "MARGINAL -- needs strengtheners, consider backup journals"
    else:
        verdict = "EQUATION DOES NOT GENERALIZE -- pivot back to npj Comp Mat"

    print(f"\n  Overall Tissue MAPE (Equation): {mape_eq_all:.2f}%")
    print(f"  Overall Tissue MAPE (Bragg):    {mape_bragg_all:.2f}%")
    print(f"\n  Verdict: {verdict}")
    print("=" * 80)


if __name__ == "__main__":
    main()
