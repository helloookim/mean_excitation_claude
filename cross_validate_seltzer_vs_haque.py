"""
Cross-Source Validation: Train on Seltzer (1982) → Predict Haque (1991)

This script demonstrates generalization across independent data sources.
The GPR model is trained EXCLUSIVELY on Seltzer 1982 data and tested
on the completely held-out Haque 1991 gas/liquid phase-pair data.

This is the strongest form of validation for the npj Comp. Mat. submission:
it proves the model generalizes to unseen compounds from a different lab.

NOTE on State labels:
  Seltzer (1982) did NOT provide phase/state information. The State column
  in train_data_cleaned.csv was auto-assigned: density < 0.01 → "gas", else → "solid".
  This means ~14 room-temperature liquids (acetone, benzene, methanol, etc.) are
  mislabeled as "solid". However, in the GPR feature space, State is encoded as
  gas=1 / non-gas=0, so liquid vs solid distinction does NOT affect the model.
  The gas-phase compounds ARE correctly identified.
  Haque (1991) provides correct phase labels (gas/liquid).
"""

import pandas as pd
import numpy as np
import re
import os
import matplotlib.pyplot as plt
import warnings
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import mean_absolute_percentage_error

warnings.filterwarnings("ignore")

# ==========================================
# 0. File Paths
# ==========================================
if '__file__' in globals():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
else:
    BASE_DIR = os.getcwd()

INPUT_FILE = os.path.join(BASE_DIR, "train_data_cleaned_NISTupdate.csv")
PLOT_FILE = os.path.join(BASE_DIR, "Figure_Cross_Validation_Seltzer_vs_Haque.png")

# ==========================================
# 1. Atomic Database
# ==========================================
atomic_db = {
    'H': {'Z': 1, 'A': 1.008, 'I': 19.2, 'Paul': 2.20, 'V': 1},
    'He': {'Z': 2, 'A': 4.003, 'I': 41.8, 'Paul': 0.00, 'V': 2},
    'Li': {'Z': 3, 'A': 6.94, 'I': 40.0, 'Paul': 0.98, 'V': 1},
    'Be': {'Z': 4, 'A': 9.01, 'I': 63.7, 'Paul': 1.57, 'V': 2},
    'B': {'Z': 5, 'A': 10.81, 'I': 76.0, 'Paul': 2.04, 'V': 3},
    'C': {'Z': 6, 'A': 12.01, 'I': 78.0, 'Paul': 2.55, 'V': 4},
    'N': {'Z': 7, 'A': 14.01, 'I': 82.0, 'Paul': 3.04, 'V': 5},
    'O': {'Z': 8, 'A': 16.00, 'I': 95.0, 'Paul': 3.44, 'V': 6},
    'F': {'Z': 9, 'A': 19.00, 'I': 115.0, 'Paul': 3.98, 'V': 7},
    'Ne': {'Z': 10, 'A': 20.18, 'I': 137.0, 'Paul': 0.00, 'V': 8},
    'Na': {'Z': 11, 'A': 22.99, 'I': 149.0, 'Paul': 0.93, 'V': 1},
    'Mg': {'Z': 12, 'A': 24.30, 'I': 156.0, 'Paul': 1.31, 'V': 2},
    'Al': {'Z': 13, 'A': 26.98, 'I': 166.0, 'Paul': 1.61, 'V': 3},
    'Si': {'Z': 14, 'A': 28.09, 'I': 173.0, 'Paul': 1.90, 'V': 4},
    'P': {'Z': 15, 'A': 30.97, 'I': 173.0, 'Paul': 2.19, 'V': 5},
    'S': {'Z': 16, 'A': 32.06, 'I': 180.0, 'Paul': 2.58, 'V': 6},
    'Cl': {'Z': 17, 'A': 35.45, 'I': 174.0, 'Paul': 3.16, 'V': 7},
    'Br': {'Z': 35, 'A': 79.90, 'I': 343.0, 'Paul': 2.96, 'V': 7},
    'Ar': {'Z': 18, 'A': 39.95, 'I': 188.0, 'Paul': 0.00, 'V': 8},
    'K': {'Z': 19, 'A': 39.10, 'I': 190.0, 'Paul': 0.82, 'V': 1},
    'Ca': {'Z': 20, 'A': 40.08, 'I': 191.0, 'Paul': 1.00, 'V': 2},
    'Ti': {'Z': 22, 'A': 47.87, 'I': 233.0, 'Paul': 1.54, 'V': 4},
    'Fe': {'Z': 26, 'A': 55.85, 'I': 286.0, 'Paul': 1.83, 'V': 8},
    'Cu': {'Z': 29, 'A': 63.55, 'I': 322.0, 'Paul': 1.90, 'V': 11},
    'Zn': {'Z': 30, 'A': 65.38, 'I': 330.0, 'Paul': 1.65, 'V': 2},
    'Ge': {'Z': 32, 'A': 72.64, 'I': 350.0, 'Paul': 2.01, 'V': 4},
    'Ag': {'Z': 47, 'A': 107.87, 'I': 470.0, 'Paul': 1.93, 'V': 11},
    'Sn': {'Z': 50, 'A': 118.71, 'I': 488.0, 'Paul': 1.96, 'V': 4},
    'I': {'Z': 53, 'A': 126.90, 'I': 491.0, 'Paul': 2.66, 'V': 7},
    'Xe': {'Z': 54, 'A': 131.29, 'I': 482.0, 'Paul': 2.60, 'V': 8},
    'Ba': {'Z': 56, 'A': 137.33, 'I': 491.0, 'Paul': 0.89, 'V': 2},
    'Gd': {'Z': 64, 'A': 157.25, 'I': 591.0, 'Paul': 1.20, 'V': 3},
    'W': {'Z': 74, 'A': 183.84, 'I': 727.0, 'Paul': 2.36, 'V': 6},
    'Pt': {'Z': 78, 'A': 195.08, 'I': 790.0, 'Paul': 2.28, 'V': 10},
    'Au': {'Z': 79, 'A': 196.97, 'I': 790.0, 'Paul': 2.54, 'V': 11},
    'Pb': {'Z': 82, 'A': 207.2, 'I': 823.0, 'Paul': 2.33, 'V': 4},
    'U': {'Z': 92, 'A': 238.03, 'I': 890.0, 'Paul': 1.38, 'V': 6}
}

# ==========================================
# 2. Feature Extraction (identical to training pipeline)
# ==========================================
def parse_formula(formula):
    pattern = re.findall(r'([A-Z][a-z]*)(\d*\.?\d*)', str(formula))
    comp = {}
    total_mass = 0.0
    for elem, count in pattern:
        if elem not in atomic_db: return None
        count = float(count) if count else 1.0
        mass = atomic_db[elem]['A'] * count
        comp[elem] = comp.get(elem, 0) + mass
        total_mass += mass
    if total_mass == 0: return None
    return {k: v / total_mass for k, v in comp.items()}


def calculate_features(row):
    comp = parse_formula(row['Formula'])
    if comp is None: return None

    rho = float(row['Density'])
    state_code = 1 if str(row['State']).strip().lower() == 'gas' else 0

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
        if elem == 'H': h_electrons += term
        total_en += n_atoms * info['Paul']
        total_val += n_atoms * info['V']

    if den == 0 or total_atoms == 0: return None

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
# 3. Topological Equation (for comparison)
# ==========================================
def topological_equation(features):
    """Apply I = I_Bragg * (density + 0.766)^(1/16)"""
    I_Bragg = features[0]
    rho = features[1]  # Bulk density
    return I_Bragg * (rho + 0.766) ** (1.0 / 16.0)


# ==========================================
# 4. Main: Split by Source, Train, Predict
# ==========================================
def main():
    df = pd.read_csv(INPUT_FILE)
    df = df.dropna(subset=['Formula'])

    # ---- Split by Source ----
    df_seltzer = df[df['Source'].str.contains('Seltzer', case=False, na=False)].copy()
    df_haque = df[df['Source'].str.contains('Haque', case=False, na=False)].copy()

    print("=" * 65)
    print("CROSS-SOURCE VALIDATION: Train on Seltzer → Predict Haque")
    print("=" * 65)
    print(f"Training set (Seltzer 1982): {len(df_seltzer)} rows")
    print(f"Test set     (Haque 1991):   {len(df_haque)} rows")

    # ---- Extract features for Seltzer (TRAIN) ----
    X_train, y_train, I_bragg_train, I_exp_train, names_train = [], [], [], [], []
    for _, row in df_seltzer.iterrows():
        feat = calculate_features(row)
        if feat is not None:
            I_bragg = feat[0]
            X_train.append(feat)
            y_train.append(row['I_exp'] / I_bragg)
            I_bragg_train.append(I_bragg)
            I_exp_train.append(row['I_exp'])
            names_train.append(row['Name'] if pd.notna(row['Name']) else row['Formula'])

    X_train = np.array(X_train)
    y_train = np.array(y_train)

    # ---- Extract features for Haque (TEST) ----
    X_test, y_test_exp, I_bragg_test, names_test = [], [], [], []
    for _, row in df_haque.iterrows():
        feat = calculate_features(row)
        if feat is not None:
            X_test.append(feat)
            y_test_exp.append(row['I_exp'])
            I_bragg_test.append(feat[0])
            name = row['Name'] if pd.notna(row['Name']) else row['Formula']
            state = row['State'] if pd.notna(row['State']) else ''
            names_test.append(f"{name} ({state})")

    X_test = np.array(X_test)
    I_bragg_test = np.array(I_bragg_test)
    I_exp_test = np.array(y_test_exp)

    # ---- Scale & Train GPR on Seltzer only ----
    print(f"\nTraining GPR on {len(X_train)} Seltzer compounds...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    kernel = ConstantKernel(1.0, constant_value_bounds=(1e-3, 1e3)) * \
             Matern(length_scale=1.0, length_scale_bounds=(0.2, 50.0), nu=2.5) + \
             WhiteKernel(noise_level=0.01, noise_level_bounds=(1e-4, 0.5))

    model = GaussianProcessRegressor(
        kernel=kernel, n_restarts_optimizer=5,
        normalize_y=True, random_state=42
    )
    model.fit(X_train_scaled, y_train)

    # ---- Predict on Haque ----
    pred_ratios, pred_stds = model.predict(X_test_scaled, return_std=True)
    I_pred_gpr = pred_ratios * I_bragg_test
    I_unc_gpr = pred_stds * I_bragg_test

    # ---- Topological Equation predictions ----
    I_pred_eq = np.array([topological_equation(feat) for feat in X_test])

    # ---- Evaluate ----
    mape_bragg = mean_absolute_percentage_error(I_exp_test, I_bragg_test) * 100
    mape_gpr = mean_absolute_percentage_error(I_exp_test, I_pred_gpr) * 100
    mape_eq = mean_absolute_percentage_error(I_exp_test, I_pred_eq) * 100

    print("\n" + "=" * 65)
    print("RESULTS ON HELD-OUT HAQUE 1991 DATA (never seen during training)")
    print("=" * 65)
    print(f"{'Method':<35} | {'MAPE':>8}")
    print("-" * 50)
    print(f"{'Bragg Additivity Rule':<35} | {mape_bragg:>7.2f}%")
    print(f"{'Topological Equation':<35} | {mape_eq:>7.2f}%")
    print(f"{'GPR Model (trained on Seltzer)':<35} | {mape_gpr:>7.2f}%")
    print("=" * 65)

    # ---- Per-compound breakdown ----
    print(f"\n{'Compound':<28} | {'I_exp':>6} | {'Bragg':>6} | {'Eq.':>6} | {'GPR':>6} | {'+-':>5} | {'GPR Err':>7}")
    print("-" * 90)
    errors_gpr = []
    for i in range(len(names_test)):
        err_pct = abs(I_pred_gpr[i] - I_exp_test[i]) / I_exp_test[i] * 100
        errors_gpr.append(err_pct)
        print(f"{names_test[i]:<28} | {I_exp_test[i]:>6.1f} | {I_bragg_test[i]:>6.1f} | "
              f"{I_pred_eq[i]:>6.1f} | {I_pred_gpr[i]:>6.1f} | {I_unc_gpr[i]:>5.1f} | {err_pct:>6.2f}%")

    # ---- LOOCV on Seltzer training set (for comparison) ----
    # Commented out: takes ~15 min (145 GPR fits). Uncomment if needed.
    # print("\n" + "=" * 65)
    # print("LOOCV PERFORMANCE ON SELTZER TRAINING SET (for reference)")
    # print("=" * 65)
    #
    # loo = LeaveOneOut()
    # y_pred_cv = np.zeros(len(y_train))
    # for train_idx, test_idx in loo.split(X_train_scaled):
    #     model_cv = GaussianProcessRegressor(
    #         kernel=kernel, n_restarts_optimizer=5,
    #         normalize_y=True, random_state=42
    #     )
    #     model_cv.fit(X_train_scaled[train_idx], y_train[train_idx])
    #     y_pred_cv[test_idx] = model_cv.predict(X_train_scaled[test_idx])
    #
    # I_pred_cv = y_pred_cv * np.array(I_bragg_train)
    # mape_loocv = mean_absolute_percentage_error(I_exp_train, I_pred_cv) * 100
    # mape_bragg_train = mean_absolute_percentage_error(I_exp_train, I_bragg_train) * 100
    # print(f"Bragg MAPE (Seltzer only): {mape_bragg_train:.2f}%")
    # print(f"GPR LOOCV MAPE (Seltzer):  {mape_loocv:.2f}%")

    # ==========================================
    # 5. Publication Figure
    # ==========================================
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # --- Panel A: Parity plot on Haque test set ---
    ax = axes[0]
    max_val = max(max(I_exp_test), max(I_bragg_test)) + 5

    ax.plot([0, max_val], [0, max_val], 'k--', lw=2, label='Perfect Agreement', zorder=1)

    ax.scatter(I_exp_test, I_bragg_test, alpha=0.5, marker='s', s=60,
               c='royalblue', edgecolors='none',
               label=f'Bragg Rule (MAPE: {mape_bragg:.2f}%)', zorder=2)

    ax.scatter(I_exp_test, I_pred_eq, alpha=0.7, marker='D', s=50,
               c='forestgreen', edgecolors='darkgreen', linewidth=0.8,
               label=f'Topological Eq. (MAPE: {mape_eq:.2f}%)', zorder=3)

    ax.errorbar(I_exp_test, I_pred_gpr, yerr=I_unc_gpr,
                fmt='o', markersize=7, color='crimson', ecolor='gray',
                elinewidth=1.5, capsize=3, markeredgecolor='black',
                markeredgewidth=0.8,
                label=f'GPR Model (MAPE: {mape_gpr:.2f}%)', zorder=4)

    ax.set_xlabel('Experimental $I$-value (eV) [Haque 1991]', fontsize=13, fontweight='bold')
    ax.set_ylabel('Predicted $I$-value (eV)', fontsize=13, fontweight='bold')
    ax.set_title('(a) Cross-Source Validation: Seltzer $\\rightarrow$ Haque', fontsize=14)
    ax.legend(fontsize=10, loc='upper left', framealpha=0.9)
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.set_xlim(0, max_val)
    ax.set_ylim(0, max_val)

    # --- Panel B: Per-compound error bar chart ---
    ax2 = axes[1]
    x_pos = np.arange(len(names_test))
    bar_width = 0.3

    err_bragg = np.abs(I_bragg_test - I_exp_test) / I_exp_test * 100
    err_eq = np.abs(I_pred_eq - I_exp_test) / I_exp_test * 100
    err_gpr = np.array(errors_gpr)

    bars1 = ax2.bar(x_pos - bar_width, err_bragg, bar_width, label='Bragg Rule',
                     color='royalblue', alpha=0.7, edgecolor='black', linewidth=0.5)
    bars2 = ax2.bar(x_pos, err_eq, bar_width, label='Topological Eq.',
                     color='forestgreen', alpha=0.7, edgecolor='black', linewidth=0.5)
    bars3 = ax2.bar(x_pos + bar_width, err_gpr, bar_width, label='GPR Model',
                     color='crimson', alpha=0.7, edgecolor='black', linewidth=0.5)

    ax2.set_ylabel('Absolute Percentage Error (%)', fontsize=13, fontweight='bold')
    ax2.set_title('(b) Per-Compound Error Comparison', fontsize=14)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([n.replace(' (', '\n(') for n in names_test],
                         rotation=45, ha='right', fontsize=7)
    ax2.legend(fontsize=10, loc='upper right')
    ax2.grid(True, axis='y', linestyle=':', alpha=0.6)

    plt.tight_layout()
    plt.savefig(PLOT_FILE, dpi=300, bbox_inches='tight')
    print(f"\n[OK] Cross-validation figure saved as '{PLOT_FILE}'")
    plt.show()


if __name__ == "__main__":
    main()
