"""
Statistical Validation: k-Fold CV, Bootstrap CI, and Comprehensive Metrics

Addresses PMB reviewer concerns:
  R3-M1: LOOCV is the only validation → add 5-fold, 10-fold CV
  R3-m1: Only MAPE reported → add R², RMSE, MAE, MaxAE
  R3-M5: No uncertainty quantification → GPR calibration plot
  R1-M4: Per-regime MAPE breakdown

Outputs:
  - k-fold CV results with 95% bootstrap CI
  - LOOCV for comparison
  - Comprehensive metrics table (MAPE, RMSE, MAE, R², MaxAE)
  - Per-regime breakdown (gas / organic / heavy inorganic)
  - GPR calibration plot (predicted sigma vs actual error)
  - Figure_Statistical_Validation.png
"""

import pandas as pd
import numpy as np
import re
import os
import warnings
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut, KFold
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, r2_score, mean_absolute_error

warnings.filterwarnings("ignore")

if '__file__' in globals():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
else:
    BASE_DIR = os.getcwd()

CLEANED_FILE = os.path.join(BASE_DIR, "train_data_cleaned_NISTupdate.csv")
PLOT_FILE = os.path.join(BASE_DIR, "Figure_Statistical_Validation.png")

# ==========================================
# 1. Atomic Database (same as train_model_LOOCV_GPRbound.py)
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
    'U': {'Z': 92, 'A': 238.03, 'I': 890.0, 'Paul': 1.38, 'V': 6},
}


# ==========================================
# 2. Feature extraction (same as training script)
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


def calculate_features(row):
    comp = parse_formula(row['Formula'])
    if comp is None:
        return None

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
        (total_val / total_atoms) * rho,
    ])


def topological_equation(I_bragg, density):
    return I_bragg * (density + 0.766) ** (1.0 / 16.0)


def classify_regime(density):
    if density < 0.01:
        return 'Gas'
    elif density <= 2.0:
        return 'Organic/Light'
    else:
        return 'Heavy Inorganic'


# ==========================================
# 3. Compute all metrics
# ==========================================
def compute_metrics(y_true, y_pred):
    """Return dict of MAPE, RMSE, MAE, R², MaxAE."""
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    max_ae = np.max(np.abs(y_true - y_pred))
    return {
        'MAPE (%)': mape,
        'RMSE (eV)': rmse,
        'MAE (eV)': mae,
        'R²': r2,
        'MaxAE (eV)': max_ae,
    }


def bootstrap_ci(y_true, y_pred, metric_fn, n_boot=2000, ci=95):
    """Bootstrap 95% CI for a metric. metric_fn(y_true, y_pred) -> scalar."""
    rng = np.random.RandomState(42)
    n = len(y_true)
    boot_vals = np.zeros(n_boot)
    for b in range(n_boot):
        idx = rng.randint(0, n, size=n)
        boot_vals[b] = metric_fn(y_true[idx], y_pred[idx])
    lo = np.percentile(boot_vals, (100 - ci) / 2)
    hi = np.percentile(boot_vals, 100 - (100 - ci) / 2)
    return lo, hi


# ==========================================
# 4. Main
# ==========================================
def main():
    print("=" * 90)
    print("STATISTICAL VALIDATION: k-Fold CV, Bootstrap CI, Comprehensive Metrics")
    print("Addresses: R3-M1 (k-fold), R3-m1 (metrics), R3-M5 (UQ), R1-M4 (per-regime)")
    print("=" * 90)

    # --- Load and prepare data ---
    df = pd.read_csv(CLEANED_FILE)
    X, y, I_exp_arr, I_bragg_arr, densities, names = [], [], [], [], [], []

    for _, row in df.iterrows():
        feat = calculate_features(row)
        if feat is not None:
            X.append(feat)
            I_bragg = feat[0]
            I_exp = float(row['I_exp'])
            y.append(I_exp / I_bragg)  # correction factor
            I_exp_arr.append(I_exp)
            I_bragg_arr.append(I_bragg)
            densities.append(float(row['Density']))
            name_val = row['Name'] if pd.notna(row['Name']) else row['Formula']
            names.append(name_val)

    X = np.array(X)
    y = np.array(y)
    I_exp_arr = np.array(I_exp_arr)
    I_bragg_arr = np.array(I_bragg_arr)
    densities = np.array(densities)
    names = np.array(names)
    N = len(y)

    print(f"\nDataset: {N} compounds")

    # Equation predictions (no CV needed — deterministic)
    I_eq_arr = np.array([topological_equation(ib, d) for ib, d in zip(I_bragg_arr, densities)])

    # Regime labels
    regimes = np.array([classify_regime(d) for d in densities])

    # --- GPR setup ---
    kernel = ConstantKernel(1.0, constant_value_bounds=(1e-3, 1e3)) * \
             Matern(length_scale=1.0, length_scale_bounds=(0.2, 50.0), nu=2.5) + \
             WhiteKernel(noise_level=0.01, noise_level_bounds=(1e-4, 0.5))

    # ==========================================
    # PART 1: LOOCV (baseline comparison)
    # ==========================================
    print("\n" + "=" * 90)
    print("PART 1: LEAVE-ONE-OUT CROSS-VALIDATION (LOOCV)")
    print("=" * 90)

    scaler_loo = StandardScaler()
    X_scaled_loo = scaler_loo.fit_transform(X)

    loo = LeaveOneOut()
    y_pred_loo = np.zeros(N)
    y_std_loo = np.zeros(N)

    print(f"  Running LOOCV ({N} folds)...")
    for i, (train_idx, test_idx) in enumerate(loo.split(X_scaled_loo)):
        if (i + 1) % 30 == 0:
            print(f"    Fold {i+1}/{N}...")
        model = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5,
                                         normalize_y=True, random_state=42)
        model.fit(X_scaled_loo[train_idx], y[train_idx])
        pred, std = model.predict(X_scaled_loo[test_idx], return_std=True)
        y_pred_loo[test_idx] = pred
        y_std_loo[test_idx] = std

    I_pred_loo = y_pred_loo * I_bragg_arr

    metrics_bragg = compute_metrics(I_exp_arr, I_bragg_arr)
    metrics_eq = compute_metrics(I_exp_arr, I_eq_arr)
    metrics_gpr_loo = compute_metrics(I_exp_arr, I_pred_loo)

    # Bootstrap CI for MAPE
    mape_fn = lambda yt, yp: np.mean(np.abs((yt - yp) / yt)) * 100
    ci_bragg = bootstrap_ci(I_exp_arr, I_bragg_arr, mape_fn)
    ci_eq = bootstrap_ci(I_exp_arr, I_eq_arr, mape_fn)
    ci_gpr_loo = bootstrap_ci(I_exp_arr, I_pred_loo, mape_fn)

    print(f"\n  {'Metric':<15} | {'Bragg Rule':>15} | {'Equation':>15} | {'GPR (LOOCV)':>15}")
    print("  " + "-" * 70)
    for metric in ['MAPE (%)', 'RMSE (eV)', 'MAE (eV)', 'R²', 'MaxAE (eV)']:
        print(f"  {metric:<15} | {metrics_bragg[metric]:>15.3f} | {metrics_eq[metric]:>15.3f} | {metrics_gpr_loo[metric]:>15.3f}")

    print(f"\n  MAPE 95% Bootstrap CI (2000 samples):")
    print(f"    Bragg:    {metrics_bragg['MAPE (%)']:.2f}% [{ci_bragg[0]:.2f}%, {ci_bragg[1]:.2f}%]")
    print(f"    Equation: {metrics_eq['MAPE (%)']:.2f}% [{ci_eq[0]:.2f}%, {ci_eq[1]:.2f}%]")
    print(f"    GPR:      {metrics_gpr_loo['MAPE (%)']:.2f}% [{ci_gpr_loo[0]:.2f}%, {ci_gpr_loo[1]:.2f}%]")

    # ==========================================
    # PART 2: k-FOLD CROSS-VALIDATION
    # ==========================================
    print("\n" + "=" * 90)
    print("PART 2: k-FOLD CROSS-VALIDATION (5-fold and 10-fold)")
    print("=" * 90)

    for k in [5, 10]:
        print(f"\n  --- {k}-Fold CV (10 random shuffles) ---")

        all_mapes = []
        for seed in range(10):
            kf = KFold(n_splits=k, shuffle=True, random_state=seed)
            I_pred_kf = np.zeros(N)

            for train_idx, test_idx in kf.split(X):
                scaler_kf = StandardScaler()
                X_train_s = scaler_kf.fit_transform(X[train_idx])
                X_test_s = scaler_kf.transform(X[test_idx])

                model = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5,
                                                 normalize_y=True, random_state=42)
                model.fit(X_train_s, y[train_idx])
                pred = model.predict(X_test_s)
                I_pred_kf[test_idx] = pred * I_bragg_arr[test_idx]

            mape_kf = np.mean(np.abs((I_exp_arr - I_pred_kf) / I_exp_arr)) * 100
            all_mapes.append(mape_kf)

        mean_mape = np.mean(all_mapes)
        std_mape = np.std(all_mapes)
        print(f"    GPR MAPE: {mean_mape:.3f}% +/- {std_mape:.3f}% (mean +/- std over 10 shuffles)")
        print(f"    Range: [{min(all_mapes):.3f}%, {max(all_mapes):.3f}%]")
        print(f"    Equation MAPE (deterministic): {metrics_eq['MAPE (%)']:.3f}%")

    # ==========================================
    # PART 3: PER-REGIME BREAKDOWN
    # ==========================================
    print("\n" + "=" * 90)
    print("PART 3: PER-REGIME MAPE BREAKDOWN")
    print("=" * 90)

    print(f"\n  {'Regime':<20} | {'N':>4} | {'Bragg':>8} | {'Equation':>9} | {'GPR(LOOCV)':>10}")
    print("  " + "-" * 62)
    for regime in ['Gas', 'Organic/Light', 'Heavy Inorganic']:
        mask = regimes == regime
        if mask.sum() == 0:
            continue
        m_b = np.mean(np.abs((I_exp_arr[mask] - I_bragg_arr[mask]) / I_exp_arr[mask])) * 100
        m_e = np.mean(np.abs((I_exp_arr[mask] - I_eq_arr[mask]) / I_exp_arr[mask])) * 100
        m_g = np.mean(np.abs((I_exp_arr[mask] - I_pred_loo[mask]) / I_exp_arr[mask])) * 100
        print(f"  {regime:<20} | {mask.sum():>4} | {m_b:>7.2f}% | {m_e:>8.2f}% | {m_g:>9.2f}%")

    # Condensed-phase only
    mask_cond = densities >= 0.01
    m_b_cond = np.mean(np.abs((I_exp_arr[mask_cond] - I_bragg_arr[mask_cond]) / I_exp_arr[mask_cond])) * 100
    m_e_cond = np.mean(np.abs((I_exp_arr[mask_cond] - I_eq_arr[mask_cond]) / I_exp_arr[mask_cond])) * 100
    m_g_cond = np.mean(np.abs((I_exp_arr[mask_cond] - I_pred_loo[mask_cond]) / I_exp_arr[mask_cond])) * 100
    print("  " + "-" * 62)
    print(f"  {'Condensed only':<20} | {mask_cond.sum():>4} | {m_b_cond:>7.2f}% | {m_e_cond:>8.2f}% | {m_g_cond:>9.2f}%")
    print(f"  {'ALL':<20} | {N:>4} | {metrics_bragg['MAPE (%)']:>7.2f}% | {metrics_eq['MAPE (%)']:>8.2f}% | {metrics_gpr_loo['MAPE (%)']:>9.2f}%")

    # ==========================================
    # PART 4: GPR CALIBRATION (predicted sigma vs actual error)
    # ==========================================
    print("\n" + "=" * 90)
    print("PART 4: GPR UNCERTAINTY CALIBRATION")
    print("=" * 90)

    # Convert correction-factor sigma to I-value sigma
    sigma_I = y_std_loo * I_bragg_arr
    actual_error = np.abs(I_exp_arr - I_pred_loo)

    within_1sigma = np.mean(actual_error <= sigma_I) * 100
    within_2sigma = np.mean(actual_error <= 2 * sigma_I) * 100
    within_3sigma = np.mean(actual_error <= 3 * sigma_I) * 100

    print(f"\n  Compounds within 1-sigma: {within_1sigma:.1f}% (expected: 68.3%)")
    print(f"  Compounds within 2-sigma: {within_2sigma:.1f}% (expected: 95.4%)")
    print(f"  Compounds within 3-sigma: {within_3sigma:.1f}% (expected: 99.7%)")

    if within_1sigma > 80:
        calib_status = "OVERCONFIDENT intervals (sigma too wide)"
    elif within_1sigma < 55:
        calib_status = "UNDERCONFIDENT intervals (sigma too narrow)"
    else:
        calib_status = "WELL-CALIBRATED"
    print(f"  Assessment: {calib_status}")

    # ==========================================
    # PART 5: SUMMARY TABLE
    # ==========================================
    print("\n" + "=" * 90)
    print("SUMMARY TABLE (for manuscript)")
    print("=" * 90)
    print(f"""
  ┌─────────────────┬────────────┬────────────┬──────────────┐
  │ Metric          │ Bragg Rule │  Equation  │  GPR (LOOCV) │
  ├─────────────────┼────────────┼────────────┼──────────────┤
  │ MAPE            │  {metrics_bragg['MAPE (%)']:>7.2f}%  │  {metrics_eq['MAPE (%)']:>7.2f}%  │   {metrics_gpr_loo['MAPE (%)']:>7.2f}%   │
  │  95% CI         │ [{ci_bragg[0]:.1f},{ci_bragg[1]:.1f}]% │ [{ci_eq[0]:.1f},{ci_eq[1]:.1f}]% │  [{ci_gpr_loo[0]:.1f},{ci_gpr_loo[1]:.1f}]%  │
  │ RMSE (eV)       │  {metrics_bragg['RMSE (eV)']:>8.2f}  │  {metrics_eq['RMSE (eV)']:>8.2f}  │   {metrics_gpr_loo['RMSE (eV)']:>8.2f}    │
  │ MAE (eV)        │  {metrics_bragg['MAE (eV)']:>8.2f}  │  {metrics_eq['MAE (eV)']:>8.2f}  │   {metrics_gpr_loo['MAE (eV)']:>8.2f}    │
  │ R²              │  {metrics_bragg['R²']:>8.5f} │  {metrics_eq['R²']:>8.5f} │   {metrics_gpr_loo['R²']:>8.5f}  │
  │ Max Error (eV)  │  {metrics_bragg['MaxAE (eV)']:>8.2f}  │  {metrics_eq['MaxAE (eV)']:>8.2f}  │   {metrics_gpr_loo['MaxAE (eV)']:>8.2f}    │
  └─────────────────┴────────────┴────────────┴──────────────┘
""")

    # ==========================================
    # 6. Figure
    # ==========================================
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(14, 12))

        # --- Panel A: LOOCV parity plot (GPR) ---
        ax = axes[0, 0]
        max_val = max(I_exp_arr.max(), I_pred_loo.max()) * 1.05
        ax.plot([0, max_val], [0, max_val], 'k--', lw=2, label='Perfect', zorder=1)
        for regime, color, marker in [('Gas', 'green', '^'),
                                       ('Organic/Light', 'royalblue', 'o'),
                                       ('Heavy Inorganic', 'crimson', 's')]:
            mask = regimes == regime
            ax.scatter(I_exp_arr[mask], I_pred_loo[mask], c=color, marker=marker,
                       s=40, alpha=0.7, label=f'{regime} (n={mask.sum()})',
                       edgecolors='black', linewidth=0.3, zorder=2)
        ax.set_xlabel('Experimental $I$ (eV)', fontsize=12, fontweight='bold')
        ax.set_ylabel('GPR Predicted $I$ (eV)', fontsize=12, fontweight='bold')
        ax.set_title(f'(a) GPR LOOCV Parity (MAPE={metrics_gpr_loo["MAPE (%)"]:.2f}%)', fontsize=13)
        ax.legend(fontsize=9, loc='upper left')
        ax.grid(True, linestyle=':', alpha=0.5)

        # --- Panel B: Per-regime MAPE bar chart ---
        ax2 = axes[0, 1]
        regime_list = ['Gas', 'Organic/Light', 'Heavy Inorganic', 'Condensed', 'ALL']
        bragg_mapes, eq_mapes, gpr_mapes = [], [], []
        for regime in regime_list:
            if regime == 'ALL':
                mask = np.ones(N, dtype=bool)
            elif regime == 'Condensed':
                mask = densities >= 0.01
            else:
                mask = regimes == regime
            bragg_mapes.append(np.mean(np.abs((I_exp_arr[mask] - I_bragg_arr[mask]) / I_exp_arr[mask])) * 100)
            eq_mapes.append(np.mean(np.abs((I_exp_arr[mask] - I_eq_arr[mask]) / I_exp_arr[mask])) * 100)
            gpr_mapes.append(np.mean(np.abs((I_exp_arr[mask] - I_pred_loo[mask]) / I_exp_arr[mask])) * 100)

        x2 = np.arange(len(regime_list))
        w = 0.25
        ax2.bar(x2 - w, bragg_mapes, w, label='Bragg Rule', color='gray', alpha=0.7, edgecolor='black', linewidth=0.4)
        ax2.bar(x2, eq_mapes, w, label='Equation', color='steelblue', alpha=0.8, edgecolor='black', linewidth=0.4)
        ax2.bar(x2 + w, gpr_mapes, w, label='GPR (LOOCV)', color='coral', alpha=0.8, edgecolor='black', linewidth=0.4)
        ax2.set_xticks(x2)
        ax2.set_xticklabels(regime_list, fontsize=9)
        ax2.set_ylabel('MAPE (%)', fontsize=12, fontweight='bold')
        ax2.set_title('(b) Per-Regime MAPE Breakdown', fontsize=13)
        ax2.legend(fontsize=9)
        ax2.grid(True, axis='y', linestyle=':', alpha=0.5)

        # --- Panel C: GPR calibration plot ---
        ax3 = axes[1, 0]
        ax3.scatter(sigma_I, actual_error, c='steelblue', s=25, alpha=0.6,
                    edgecolors='black', linewidth=0.3)
        max_sig = max(sigma_I.max(), actual_error.max()) * 1.1
        ax3.plot([0, max_sig], [0, max_sig], 'k--', lw=2, label='Perfect calibration')
        ax3.plot([0, max_sig], [0, 2 * max_sig], 'r:', lw=1, alpha=0.5, label='2x underconfident')
        ax3.plot([0, max_sig], [0, 0.5 * max_sig], 'g:', lw=1, alpha=0.5, label='2x overconfident')
        ax3.set_xlabel('Predicted $\\sigma_I$ (eV)', fontsize=12, fontweight='bold')
        ax3.set_ylabel('Actual $|I_{exp} - I_{pred}|$ (eV)', fontsize=12, fontweight='bold')
        ax3.set_title(f'(c) GPR Calibration ({within_1sigma:.0f}% within 1$\\sigma$)', fontsize=13)
        ax3.legend(fontsize=9, loc='upper left')
        ax3.grid(True, linestyle=':', alpha=0.5)

        # --- Panel D: Residual distribution ---
        ax4 = axes[1, 1]
        residuals_eq = (I_eq_arr - I_exp_arr) / I_exp_arr * 100  # signed % error
        residuals_gpr = (I_pred_loo - I_exp_arr) / I_exp_arr * 100
        bins = np.linspace(-15, 15, 31)
        ax4.hist(residuals_eq, bins=bins, alpha=0.6, color='steelblue', edgecolor='black',
                 linewidth=0.4, label=f'Equation (bias={np.mean(residuals_eq):.2f}%)')
        ax4.hist(residuals_gpr, bins=bins, alpha=0.6, color='coral', edgecolor='black',
                 linewidth=0.4, label=f'GPR (bias={np.mean(residuals_gpr):.2f}%)')
        ax4.axvline(x=0, color='black', lw=1.5)
        ax4.set_xlabel('Signed Error (%)', fontsize=12, fontweight='bold')
        ax4.set_ylabel('Count', fontsize=12, fontweight='bold')
        ax4.set_title('(d) Residual Distribution', fontsize=13)
        ax4.legend(fontsize=9)
        ax4.grid(True, axis='y', linestyle=':', alpha=0.5)

        plt.tight_layout()
        plt.savefig(PLOT_FILE, dpi=300, bbox_inches='tight')
        print(f"Figure saved as '{PLOT_FILE}'")

    except Exception as e:
        print(f"Plot skipped: {e}")


if __name__ == "__main__":
    main()
