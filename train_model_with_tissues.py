"""
Extended GPR Training: Molecular compounds (161) + NIST Tissue compositions (27)
Validates via LOOCV that the GPR model works for tissues when included in training.

This addresses the clinical reviewer concern: "3% error is not good enough for
proton therapy — can your model do better when trained on tissues?"

Two datasets merged:
  1. train_data_cleaned_NISTupdate.csv  (161 molecular compounds, Formula-based)
  2. test/NIST_ESTAR_I_values.csv       (27 tissue materials, Z:wt composition)
"""

import pandas as pd
import numpy as np
import re
import os
import warnings
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import mean_absolute_percentage_error

warnings.filterwarnings("ignore")

if '__file__' in globals():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
else:
    BASE_DIR = os.getcwd()

MOLECULAR_FILE = os.path.join(BASE_DIR, "train_data_cleaned_NISTupdate.csv")
NIST_FILE = os.path.join(BASE_DIR, "test", "NIST_ESTAR_I_values.csv")
PLOT_FILE = os.path.join(BASE_DIR, "Figure_LOOCV_With_Tissues.png")

# ==========================================
# 1. Atomic Database (dual-indexed: by symbol and by Z)
# ==========================================
atomic_db = {
    'H':  {'Z': 1,  'A': 1.008,  'I': 19.2,  'Paul': 2.20, 'V': 1},
    'He': {'Z': 2,  'A': 4.003,  'I': 41.8,  'Paul': 0.00, 'V': 2},
    'Li': {'Z': 3,  'A': 6.94,   'I': 40.0,  'Paul': 0.98, 'V': 1},
    'Be': {'Z': 4,  'A': 9.01,   'I': 63.7,  'Paul': 1.57, 'V': 2},
    'B':  {'Z': 5,  'A': 10.81,  'I': 76.0,  'Paul': 2.04, 'V': 3},
    'C':  {'Z': 6,  'A': 12.01,  'I': 78.0,  'Paul': 2.55, 'V': 4},
    'N':  {'Z': 7,  'A': 14.01,  'I': 82.0,  'Paul': 3.04, 'V': 5},
    'O':  {'Z': 8,  'A': 16.00,  'I': 95.0,  'Paul': 3.44, 'V': 6},
    'F':  {'Z': 9,  'A': 19.00,  'I': 115.0, 'Paul': 3.98, 'V': 7},
    'Ne': {'Z': 10, 'A': 20.18,  'I': 137.0, 'Paul': 0.00, 'V': 8},
    'Na': {'Z': 11, 'A': 22.99,  'I': 149.0, 'Paul': 0.93, 'V': 1},
    'Mg': {'Z': 12, 'A': 24.30,  'I': 156.0, 'Paul': 1.31, 'V': 2},
    'Al': {'Z': 13, 'A': 26.98,  'I': 166.0, 'Paul': 1.61, 'V': 3},
    'Si': {'Z': 14, 'A': 28.09,  'I': 173.0, 'Paul': 1.90, 'V': 4},
    'P':  {'Z': 15, 'A': 30.97,  'I': 173.0, 'Paul': 2.19, 'V': 5},
    'S':  {'Z': 16, 'A': 32.06,  'I': 180.0, 'Paul': 2.58, 'V': 6},
    'Cl': {'Z': 17, 'A': 35.45,  'I': 174.0, 'Paul': 3.16, 'V': 7},
    'Ar': {'Z': 18, 'A': 39.95,  'I': 188.0, 'Paul': 0.00, 'V': 8},
    'K':  {'Z': 19, 'A': 39.10,  'I': 190.0, 'Paul': 0.82, 'V': 1},
    'Ca': {'Z': 20, 'A': 40.08,  'I': 191.0, 'Paul': 1.00, 'V': 2},
    'Ti': {'Z': 22, 'A': 47.87,  'I': 233.0, 'Paul': 1.54, 'V': 4},
    'Fe': {'Z': 26, 'A': 55.85,  'I': 286.0, 'Paul': 1.83, 'V': 8},
    'Cu': {'Z': 29, 'A': 63.55,  'I': 322.0, 'Paul': 1.90, 'V': 11},
    'Zn': {'Z': 30, 'A': 65.38,  'I': 330.0, 'Paul': 1.65, 'V': 2},
    'Ge': {'Z': 32, 'A': 72.64,  'I': 350.0, 'Paul': 2.01, 'V': 4},
    'Ag': {'Z': 47, 'A': 107.87, 'I': 470.0, 'Paul': 1.93, 'V': 11},
    'Sn': {'Z': 50, 'A': 118.71, 'I': 488.0, 'Paul': 1.96, 'V': 4},
    'I':  {'Z': 53, 'A': 126.90, 'I': 491.0, 'Paul': 2.66, 'V': 7},
    'Xe': {'Z': 54, 'A': 131.29, 'I': 482.0, 'Paul': 2.60, 'V': 8},
    'Ba': {'Z': 56, 'A': 137.33, 'I': 491.0, 'Paul': 0.89, 'V': 2},
    'Gd': {'Z': 64, 'A': 157.25, 'I': 591.0, 'Paul': 1.20, 'V': 3},
    'W':  {'Z': 74, 'A': 183.84, 'I': 727.0, 'Paul': 2.36, 'V': 6},
    'Pt': {'Z': 78, 'A': 195.08, 'I': 790.0, 'Paul': 2.28, 'V': 10},
    'Au': {'Z': 79, 'A': 196.97, 'I': 790.0, 'Paul': 2.54, 'V': 11},
    'Pb': {'Z': 82, 'A': 207.2,  'I': 823.0, 'Paul': 2.33, 'V': 4},
    'U':  {'Z': 92, 'A': 238.03, 'I': 890.0, 'Paul': 1.38, 'V': 6},
    'Ce': {'Z': 58, 'A': 140.12, 'I': 523.0, 'Paul': 1.12, 'V': 4},
}

# Build Z-to-symbol lookup
Z_to_sym = {}
for sym, info in atomic_db.items():
    Z_to_sym[info['Z']] = sym

# Target tissue matno list
TISSUE_TARGETS = [99, 103, 105, 111, 118, 119, 120, 123, 126, 139, 156, 160,
                  190, 191, 199, 200, 201, 202, 203, 204, 250, 258, 261, 262,
                  263, 264, 276, 277]


# ==========================================
# 2. Feature Extraction from Chemical Formula (molecular compounds)
# ==========================================
def parse_formula(formula):
    pattern = re.findall(r'([A-Z][a-z]*)(\d*\.?\d*)', str(formula))
    comp = {}
    total_mass = 0.0
    for elem, count in pattern:
        if elem not in atomic_db:
            return None
        count = float(count) if count else 1.0
        mass = atomic_db[elem]['A'] * count
        comp[elem] = comp.get(elem, 0) + mass
        total_mass += mass
    if total_mass == 0:
        return None
    return {k: v / total_mass for k, v in comp.items()}


def calculate_features_from_formula(row):
    comp = parse_formula(row['Formula'])
    if comp is None:
        return None

    rho = float(row['Density'])
    state_code = 1 if str(row.get('State', '')).strip().lower() == 'gas' else 0

    num, den = 0.0, 0.0
    h_electrons = 0.0
    total_en, total_val, total_atoms = 0.0, 0.0, 0.0

    for elem, weight in comp.items():
        info = atomic_db[elem]
        n_atoms = weight / info['A']
        total_atoms += n_atoms
        term = weight * (info['Z'] / info['A'])
        num += term * np.log(info['I'])
        den += term
        if elem == 'H':
            h_electrons += term
        total_en += n_atoms * info['Paul']
        total_val += n_atoms * info['V']

    if den == 0 or total_atoms == 0:
        return None

    I_Bragg = np.exp(num / den)

    return np.array([
        I_Bragg,
        rho,
        state_code,
        h_electrons / den,
        total_en / total_atoms,
        (total_val / total_atoms) * rho
    ])


# ==========================================
# 3. Feature Extraction from Z:wt Composition (NIST tissues)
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


def calculate_features_from_nist(row):
    """Calculate same 6 features from NIST Z:wt composition format."""
    comp_str = row['Composition (Z:wt)']
    comp_z = parse_nist_composition(comp_str)

    rho = float(row['Density (g/cm3)'])
    # Classify gas if density < 0.01
    state_code = 1 if rho < 0.01 else 0

    num, den = 0.0, 0.0
    h_electrons = 0.0
    total_en, total_val, total_atoms = 0.0, 0.0, 0.0

    for Z, weight in comp_z.items():
        if Z not in Z_to_sym:
            continue
        sym = Z_to_sym[Z]
        info = atomic_db[sym]
        n_atoms = weight / info['A']
        total_atoms += n_atoms
        term = weight * (Z / info['A'])
        num += term * np.log(info['I'])
        den += term
        if Z == 1:
            h_electrons += term
        total_en += n_atoms * info['Paul']
        total_val += n_atoms * info['V']

    if den == 0 or total_atoms == 0:
        return None

    I_Bragg = np.exp(num / den)

    return np.array([
        I_Bragg,
        rho,
        state_code,
        h_electrons / den,
        total_en / total_atoms,
        (total_val / total_atoms) * rho
    ])


# ==========================================
# 4. Topological Equation (for comparison)
# ==========================================
def topological_equation(I_bragg, density):
    return I_bragg * (density + 0.766) ** (1.0 / 16.0)


# ==========================================
# 5. Main
# ==========================================
def main():
    print("=" * 80)
    print("EXTENDED TRAINING: Molecular Compounds + NIST Tissue Compositions")
    print("Validation: Leave-One-Out Cross-Validation on combined dataset")
    print("=" * 80)

    # --- Load molecular compounds ---
    df_mol = pd.read_csv(MOLECULAR_FILE)
    X_mol, y_mol, I_bragg_mol, I_exp_mol, names_mol, sources_mol = [], [], [], [], [], []

    for _, row in df_mol.iterrows():
        feat = calculate_features_from_formula(row)
        if feat is not None:
            I_bragg = feat[0]
            I_exp = row['I_exp']
            X_mol.append(feat)
            y_mol.append(I_exp / I_bragg)
            I_bragg_mol.append(I_bragg)
            I_exp_mol.append(I_exp)
            name = row['Name'] if pd.notna(row['Name']) else row['Formula']
            names_mol.append(name)
            sources_mol.append('Molecular')

    print(f"\nMolecular compounds loaded: {len(X_mol)}")

    # --- Load NIST tissue compositions ---
    df_nist = pd.read_csv(NIST_FILE)
    df_tissues = df_nist[df_nist['matno'].isin(TISSUE_TARGETS)].copy()

    X_tis, y_tis, I_bragg_tis, I_exp_tis, names_tis, sources_tis = [], [], [], [], [], []

    for _, row in df_tissues.iterrows():
        feat = calculate_features_from_nist(row)
        if feat is not None:
            I_bragg = feat[0]
            I_exp = float(row['Mean Excitation Energy I (eV)'])
            X_tis.append(feat)
            y_tis.append(I_exp / I_bragg)
            I_bragg_tis.append(I_bragg)
            I_exp_tis.append(I_exp)
            names_tis.append(row['Name'])
            sources_tis.append('Tissue')

    print(f"Tissue materials loaded: {len(X_tis)}")

    # --- Merge datasets ---
    X_all = np.array(X_mol + X_tis)
    y_all = np.array(y_mol + y_tis)
    I_bragg_all = np.array(I_bragg_mol + I_bragg_tis)
    I_exp_all = np.array(I_exp_mol + I_exp_tis)
    names_all = np.array(names_mol + names_tis)
    sources_all = np.array(sources_mol + sources_tis)

    n_total = len(X_all)
    n_mol = len(X_mol)
    n_tis = len(X_tis)
    print(f"Combined dataset: {n_total} compounds ({n_mol} molecular + {n_tis} tissue)")

    # --- Scale features ---
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_all)

    # --- LOOCV ---
    print("\nRunning Leave-One-Out Cross-Validation on combined dataset...")

    kernel = ConstantKernel(1.0, constant_value_bounds=(1e-3, 1e3)) * \
             Matern(length_scale=1.0, length_scale_bounds=(0.2, 50.0), nu=2.5) + \
             WhiteKernel(noise_level=0.01, noise_level_bounds=(1e-4, 0.5))

    loo = LeaveOneOut()
    y_pred_cv = np.zeros(n_total)
    y_std_cv = np.zeros(n_total)

    for i, (train_idx, test_idx) in enumerate(loo.split(X_scaled)):
        if (i + 1) % 20 == 0:
            print(f"  LOOCV fold {i + 1}/{n_total}...")
        model = GaussianProcessRegressor(
            kernel=kernel, n_restarts_optimizer=5,
            normalize_y=True, random_state=42
        )
        model.fit(X_scaled[train_idx], y_all[train_idx])
        pred, std = model.predict(X_scaled[test_idx], return_std=True)
        y_pred_cv[test_idx] = pred
        y_std_cv[test_idx] = std

    # --- Convert ratio predictions to I-values ---
    I_pred_gpr = y_pred_cv * I_bragg_all
    I_pred_eq = np.array([topological_equation(I_bragg_all[i], X_all[i, 1]) for i in range(n_total)])

    # --- Compute errors ---
    mask_mol = sources_all == 'Molecular'
    mask_tis = sources_all == 'Tissue'

    mape_bragg_all = mean_absolute_percentage_error(I_exp_all, I_bragg_all) * 100
    mape_gpr_all = mean_absolute_percentage_error(I_exp_all, I_pred_gpr) * 100
    mape_eq_all = mean_absolute_percentage_error(I_exp_all, I_pred_eq) * 100

    mape_bragg_mol = mean_absolute_percentage_error(I_exp_all[mask_mol], I_bragg_all[mask_mol]) * 100
    mape_gpr_mol = mean_absolute_percentage_error(I_exp_all[mask_mol], I_pred_gpr[mask_mol]) * 100
    mape_eq_mol = mean_absolute_percentage_error(I_exp_all[mask_mol], I_pred_eq[mask_mol]) * 100

    mape_bragg_tis = mean_absolute_percentage_error(I_exp_all[mask_tis], I_bragg_all[mask_tis]) * 100
    mape_gpr_tis = mean_absolute_percentage_error(I_exp_all[mask_tis], I_pred_gpr[mask_tis]) * 100
    mape_eq_tis = mean_absolute_percentage_error(I_exp_all[mask_tis], I_pred_eq[mask_tis]) * 100

    print("\n" + "=" * 80)
    print("LOOCV RESULTS (Combined Dataset)")
    print("=" * 80)
    print(f"{'Subset':<25} | {'N':>4} | {'Bragg MAPE':>10} | {'Equation':>10} | {'GPR (LOOCV)':>12}")
    print("-" * 75)
    print(f"{'Molecular compounds':<25} | {mask_mol.sum():>4} | {mape_bragg_mol:>9.2f}% | {mape_eq_mol:>9.2f}% | {mape_gpr_mol:>10.2f}%")
    print(f"{'Tissue materials':<25} | {mask_tis.sum():>4} | {mape_bragg_tis:>9.2f}% | {mape_eq_tis:>9.2f}% | {mape_gpr_tis:>10.2f}%")
    print("-" * 75)
    print(f"{'COMBINED':<25} | {n_total:>4} | {mape_bragg_all:>9.2f}% | {mape_eq_all:>9.2f}% | {mape_gpr_all:>10.2f}%")

    # --- Per-tissue breakdown ---
    print("\n" + "=" * 80)
    print("PER-TISSUE LOOCV PREDICTIONS (GPR trained on combined dataset)")
    print("=" * 80)
    print(f"{'Name':<42} | {'I_ref':>5} | {'I_GPR':>5} | {'+-':>4} | {'I_Eq':>5} | {'GPR%':>5} | {'Eq%':>5}")
    print("-" * 90)

    tissue_indices = np.where(mask_tis)[0]
    for idx in tissue_indices:
        err_gpr = abs(I_pred_gpr[idx] - I_exp_all[idx]) / I_exp_all[idx] * 100
        err_eq = abs(I_pred_eq[idx] - I_exp_all[idx]) / I_exp_all[idx] * 100
        unc = y_std_cv[idx] * I_bragg_all[idx]
        better = '<--' if err_gpr < err_eq else ''
        print(f"  {names_all[idx]:<40} | {I_exp_all[idx]:>5.1f} | {I_pred_gpr[idx]:>5.1f} | {unc:>4.1f} | {I_pred_eq[idx]:>5.1f} | {err_gpr:>4.1f}% | {err_eq:>4.1f}% {better}")

    # --- Range error comparison (GPR vs Equation) ---
    print("\n" + "=" * 80)
    print("PROTON RANGE ERROR: GPR vs Equation (soft tissues, at 20 cm depth)")
    print("Using dR/R ~ 0.8 * dI/I")
    print("=" * 80)

    soft_tissue_names = ['ADIPOSE', 'BLOOD', 'BRAIN', 'EYE', 'LUNG', 'MUSCLE', 'SKIN', 'TESTES', 'TISSUE, SOFT']
    for idx in tissue_indices:
        name = names_all[idx]
        if not any(st in name for st in soft_tissue_names):
            continue
        err_gpr_frac = abs(I_pred_gpr[idx] - I_exp_all[idx]) / I_exp_all[idx]
        err_eq_frac = abs(I_pred_eq[idx] - I_exp_all[idx]) / I_exp_all[idx]
        dR_gpr = 0.8 * err_gpr_frac * 200  # 20cm = 200mm
        dR_eq = 0.8 * err_eq_frac * 200
        print(f"  {name:<40} | GPR: {dR_gpr:>5.2f} mm | Eq: {dR_eq:>5.2f} mm")

    # --- Plot ---
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # Panel A: Parity plot
        ax = axes[0]
        max_val = max(I_exp_all.max(), I_pred_gpr.max()) + 20
        ax.plot([0, max_val], [0, max_val], 'k--', lw=2, label='Perfect Agreement', zorder=1)

        ax.scatter(I_exp_all[mask_mol], I_pred_gpr[mask_mol], alpha=0.4, marker='o', s=30,
                   c='steelblue', edgecolors='none', label=f'Molecular (MAPE: {mape_gpr_mol:.2f}%)', zorder=2)
        ax.scatter(I_exp_all[mask_tis], I_pred_gpr[mask_tis], alpha=0.9, marker='D', s=60,
                   c='crimson', edgecolors='black', linewidth=0.8,
                   label=f'Tissue (MAPE: {mape_gpr_tis:.2f}%)', zorder=3)

        ax.set_xlabel('Reference $I$-value (eV)', fontsize=13, fontweight='bold')
        ax.set_ylabel('GPR Predicted $I$-value (eV) [LOOCV]', fontsize=13, fontweight='bold')
        ax.set_title('(a) GPR LOOCV: Molecular + Tissue Data', fontsize=14)
        ax.legend(fontsize=10, loc='upper left')
        ax.grid(True, linestyle=':', alpha=0.6)

        # Panel B: Tissue-only error comparison (GPR vs Equation)
        ax2 = axes[1]
        tissue_names_short = [names_all[i][:20] for i in tissue_indices]
        err_gpr_tis_arr = np.abs(I_pred_gpr[tissue_indices] - I_exp_all[tissue_indices]) / I_exp_all[tissue_indices] * 100
        err_eq_tis_arr = np.abs(I_pred_eq[tissue_indices] - I_exp_all[tissue_indices]) / I_exp_all[tissue_indices] * 100

        x_pos = np.arange(len(tissue_indices))
        bar_w = 0.35
        ax2.bar(x_pos - bar_w / 2, err_eq_tis_arr, bar_w, label='Topological Eq.', color='forestgreen', alpha=0.7, edgecolor='black', linewidth=0.5)
        ax2.bar(x_pos + bar_w / 2, err_gpr_tis_arr, bar_w, label='GPR (LOOCV)', color='crimson', alpha=0.7, edgecolor='black', linewidth=0.5)

        ax2.set_ylabel('Absolute Percentage Error (%)', fontsize=13, fontweight='bold')
        ax2.set_title('(b) Tissue I-value Error: Equation vs GPR', fontsize=14)
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(tissue_names_short, rotation=60, ha='right', fontsize=6)
        ax2.legend(fontsize=10, loc='upper right')
        ax2.grid(True, axis='y', linestyle=':', alpha=0.6)

        plt.tight_layout()
        plt.savefig(PLOT_FILE, dpi=300, bbox_inches='tight')
        print(f"\nFigure saved as '{PLOT_FILE}'")

    except Exception as e:
        print(f"\nPlot skipped: {e}")

    print("\n" + "=" * 80)
    print("CONCLUSION")
    print("=" * 80)
    print(f"  Equation MAPE on tissues (no training):   {mape_eq_tis:.2f}%  (generalization proof)")
    print(f"  GPR MAPE on tissues (LOOCV, with training): {mape_gpr_tis:.2f}%  (clinical tool)")
    print(f"  Improvement from including tissues: {mape_eq_tis - mape_gpr_tis:+.2f} percentage points")


if __name__ == "__main__":
    main()
