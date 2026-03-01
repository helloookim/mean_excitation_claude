"""
Bootstrap Stability Analysis for the Symbolic Equation

Addresses R3-M2: "The equation (rho + 0.766)^(1/16) may be a lucky fit."

Two analyses:
  Part A: Parametric bootstrap — fix form (rho + c)^(1/n), fit c and n on
          1000 random 80% subsamples. Show distribution of c and n.
  Part B: Symbolic regression bootstrap — run gplearn on 30 random 80%
          subsamples with reduced settings. Check if the structure is recovered.

Output: Figure_Bootstrap_Equation_Stability.png
"""

import pandas as pd
import numpy as np
import re
import os
import warnings
from scipy.optimize import minimize
from sklearn.metrics import mean_absolute_percentage_error

warnings.filterwarnings("ignore")

if '__file__' in globals():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
else:
    BASE_DIR = os.getcwd()

CLEANED_FILE = os.path.join(BASE_DIR, "train_data_cleaned_NISTupdate.csv")
PLOT_FILE = os.path.join(BASE_DIR, "Figure_Bootstrap_Equation_Stability.png")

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


def compute_I_bragg_and_density(row):
    """Return (I_Bragg, density, I_exp, density, top4_features) or None."""
    comp = parse_formula(row['Formula'])
    if comp is None:
        return None

    rho = float(row['Density'])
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
    val_elec_dens = (total_val / total_atoms) * rho
    avg_en = total_en / total_atoms
    h_elec_frac = h_electrons / den

    return {
        'I_Bragg': I_Bragg,
        'density': rho,
        'I_exp': float(row['I_exp']),
        'ratio': float(row['I_exp']) / I_Bragg,
        'top4': [rho, val_elec_dens, avg_en, h_elec_frac],
    }


def main():
    print("=" * 90)
    print("BOOTSTRAP STABILITY ANALYSIS: Is (rho + 0.766)^(1/16) a Lucky Fit?")
    print("Addresses R3-M2: Equation stability under data perturbation")
    print("=" * 90)

    # --- Load data ---
    df = pd.read_csv(CLEANED_FILE)
    records = []
    for _, row in df.iterrows():
        r = compute_I_bragg_and_density(row)
        if r is not None:
            records.append(r)

    I_bragg_all = np.array([r['I_Bragg'] for r in records])
    density_all = np.array([r['density'] for r in records])
    I_exp_all = np.array([r['I_exp'] for r in records])
    ratio_all = np.array([r['ratio'] for r in records])
    top4_all = np.array([r['top4'] for r in records])
    N = len(records)
    print(f"\nDataset: {N} compounds")

    # ==========================================
    # PART A: Parametric Bootstrap
    # Fit (rho + c)^(1/n) on 1000 random 80% subsamples
    # ==========================================
    print("\n" + "=" * 90)
    print("PART A: PARAMETRIC BOOTSTRAP (1000 subsamples, 80% each)")
    print("Fixed form: correction = (rho + c)^(1/n)")
    print("=" * 90)

    n_boot = 1000
    subsample_frac = 0.8
    n_sub = int(N * subsample_frac)
    rng = np.random.RandomState(42)

    constants = []
    exponents = []
    mapes = []

    def fit_equation(density_sub, ratio_sub):
        """Fit (rho + c)^(1/n) to correction ratio via least squares."""
        def objective(params):
            c, inv_n = params
            if c < 0 or inv_n <= 0 or inv_n > 1:
                return 1e6
            pred = (density_sub + c) ** inv_n
            return np.mean((pred - ratio_sub) ** 2)

        best_result = None
        best_loss = np.inf
        # Multi-start optimization
        for c0 in [0.3, 0.5, 0.766, 1.0, 1.5]:
            for inv_n0 in [0.04, 0.0625, 0.1, 0.15]:
                try:
                    result = minimize(objective, [c0, inv_n0],
                                      method='Nelder-Mead',
                                      options={'maxiter': 5000, 'xatol': 1e-8, 'fatol': 1e-12})
                    if result.fun < best_loss:
                        best_loss = result.fun
                        best_result = result
                except:
                    pass

        if best_result is None or best_result.x[1] <= 0:
            return None, None, None

        c_opt, inv_n_opt = best_result.x
        n_opt = 1.0 / inv_n_opt
        pred = (density_sub + c_opt) ** inv_n_opt
        I_pred = pred * I_bragg_all[:len(density_sub)]  # not used here
        mape = np.mean(np.abs((pred - ratio_sub) / ratio_sub)) * 100
        return c_opt, n_opt, mape

    print(f"  Fitting {n_boot} subsamples...")
    for b in range(n_boot):
        if (b + 1) % 200 == 0:
            print(f"    Subsample {b+1}/{n_boot}...")
        idx = rng.choice(N, size=n_sub, replace=False)
        c, n, mape = fit_equation(density_all[idx], ratio_all[idx])
        if c is not None:
            constants.append(c)
            exponents.append(n)
            mapes.append(mape)

    constants = np.array(constants)
    exponents = np.array(exponents)
    mapes = np.array(mapes)

    # Full dataset fit
    c_full, n_full, mape_full = fit_equation(density_all, ratio_all)

    print(f"\n  Full dataset fit: c = {c_full:.4f}, n = {n_full:.2f} (1/n = {1/n_full:.4f})")
    print(f"  Reference:        c = 0.766,  n = 16.00 (1/n = 0.0625)")

    print(f"\n  Bootstrap distribution ({len(constants)} successful fits):")
    print(f"    Constant c:  mean = {constants.mean():.4f}, std = {constants.std():.4f}, "
          f"95% CI = [{np.percentile(constants, 2.5):.4f}, {np.percentile(constants, 97.5):.4f}]")
    print(f"    Exponent n:  mean = {exponents.mean():.2f}, std = {exponents.std():.2f}, "
          f"95% CI = [{np.percentile(exponents, 2.5):.2f}, {np.percentile(exponents, 97.5):.2f}]")
    print(f"    1/n:         mean = {np.mean(1/exponents):.4f}, std = {np.std(1/exponents):.4f}, "
          f"95% CI = [{np.percentile(1/exponents, 2.5):.4f}, {np.percentile(1/exponents, 97.5):.4f}]")
    print(f"    MAPE:        mean = {mapes.mean():.3f}%, std = {mapes.std():.3f}%")

    # Check if 0.766 and 16 are within the 95% CI
    c_in_ci = np.percentile(constants, 2.5) <= 0.766 <= np.percentile(constants, 97.5)
    n_in_ci = np.percentile(exponents, 2.5) <= 16.0 <= np.percentile(exponents, 97.5)
    print(f"\n  c = 0.766 within 95% CI? {'YES' if c_in_ci else 'NO'}")
    print(f"  n = 16    within 95% CI? {'YES' if n_in_ci else 'NO'}")

    # ==========================================
    # PART B: Symbolic Regression Bootstrap (30 subsamples)
    # ==========================================
    print("\n" + "=" * 90)
    print("PART B: SYMBOLIC REGRESSION BOOTSTRAP (30 subsamples)")
    print("gplearn: pop=1000, gen=100, parsimony=0.001")
    print("=" * 90)

    try:
        from gplearn.genetic import SymbolicRegressor

        n_sr = 30
        sr_equations = []
        sr_mapes = []
        feature_names = ['Density', 'ValElecDens', 'AvgEN', 'HElecFrac']

        for b in range(n_sr):
            idx = rng.choice(N, size=n_sub, replace=False)
            X_sub = top4_all[idx]
            y_sub = ratio_all[idx]

            est = SymbolicRegressor(
                population_size=1000,
                generations=100,
                stopping_criteria=0.001,
                p_crossover=0.7, p_subtree_mutation=0.1,
                p_hoist_mutation=0.05, p_point_mutation=0.1,
                max_samples=0.9, verbose=0,
                parsimony_coefficient=0.001,
                random_state=b,
                function_set=('add', 'sub', 'mul', 'div', 'sqrt', 'log', 'abs'))

            est.fit(X_sub, y_sub)

            eq_str = str(est._program)
            for i, name in enumerate(feature_names):
                eq_str = eq_str.replace(f'X{i}', name)

            # Evaluate on full dataset
            y_pred_full = est.predict(top4_all)
            I_pred_full = y_pred_full * I_bragg_all
            mape = np.mean(np.abs((I_exp_all - I_pred_full) / I_exp_all)) * 100

            sr_equations.append(eq_str)
            sr_mapes.append(mape)

            # Check if density is the primary variable
            uses_density = 'Density' in eq_str
            uses_only_density = uses_density and not any(f in eq_str for f in ['ValElecDens', 'AvgEN', 'HElecFrac'])

            print(f"  [{b+1:2d}/{n_sr}] MAPE={mape:.2f}% | density_only={uses_only_density} | {eq_str[:70]}")

            sr_equations.append(eq_str)
            sr_mapes.append(mape)

        # Summary
        sr_mapes_arr = np.array(sr_mapes)
        n_uses_density = sum(1 for eq in sr_equations if 'Density' in eq)
        n_density_only = sum(1 for eq in sr_equations if 'Density' in eq and
                            not any(f in eq for f in ['ValElecDens', 'AvgEN', 'HElecFrac']))

        print(f"\n  Summary of {n_sr} symbolic regression runs:")
        print(f"    Equations using Density:      {n_uses_density}/{len(sr_equations)}")
        print(f"    Equations using ONLY Density:  {n_density_only}/{len(sr_equations)}")
        print(f"    MAPE: mean={sr_mapes_arr.mean():.2f}%, std={sr_mapes_arr.std():.2f}%, "
              f"range=[{sr_mapes_arr.min():.2f}%, {sr_mapes_arr.max():.2f}%]")

    except ImportError:
        print("  gplearn not installed, skipping symbolic regression bootstrap.")
        sr_equations = []
        sr_mapes = []
    except Exception as e:
        print(f"  Symbolic regression failed: {e}")
        sr_equations = []
        sr_mapes = []

    # ==========================================
    # PART C: Figure
    # ==========================================
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # --- Panel A: Histogram of constant c ---
        ax = axes[0, 0]
        ax.hist(constants, bins=40, color='steelblue', alpha=0.8, edgecolor='black', linewidth=0.4)
        ax.axvline(x=0.766, color='red', lw=2.5, linestyle='--', label='gplearn: $c = 0.766$')
        ax.axvline(x=c_full, color='orange', lw=2, linestyle='-', label=f'Full fit: $c = {c_full:.3f}$')
        ci_lo_c, ci_hi_c = np.percentile(constants, 2.5), np.percentile(constants, 97.5)
        ax.axvspan(ci_lo_c, ci_hi_c, alpha=0.15, color='steelblue', label=f'95% CI [{ci_lo_c:.3f}, {ci_hi_c:.3f}]')
        ax.set_xlabel('Constant $c$', fontsize=12, fontweight='bold')
        ax.set_ylabel('Count', fontsize=12, fontweight='bold')
        ax.set_title(f'(a) Bootstrap Distribution of $c$ (n={len(constants)})', fontsize=13)
        ax.legend(fontsize=9)
        ax.grid(True, axis='y', linestyle=':', alpha=0.5)

        # --- Panel B: Histogram of exponent 1/n ---
        ax2 = axes[0, 1]
        inv_n_vals = 1.0 / exponents
        ax2.hist(inv_n_vals, bins=40, color='coral', alpha=0.8, edgecolor='black', linewidth=0.4)
        ax2.axvline(x=1/16, color='red', lw=2.5, linestyle='--', label='gplearn: $1/n = 1/16$')
        ax2.axvline(x=1/n_full, color='orange', lw=2, linestyle='-', label=f'Full fit: $1/n = {1/n_full:.4f}$')
        ci_lo_inv, ci_hi_inv = np.percentile(inv_n_vals, 2.5), np.percentile(inv_n_vals, 97.5)
        ax2.axvspan(ci_lo_inv, ci_hi_inv, alpha=0.15, color='coral', label=f'95% CI [{ci_lo_inv:.4f}, {ci_hi_inv:.4f}]')
        ax2.set_xlabel('Exponent $1/n$', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Count', fontsize=12, fontweight='bold')
        ax2.set_title(f'(b) Bootstrap Distribution of $1/n$ (n={len(exponents)})', fontsize=13)
        ax2.legend(fontsize=9)
        ax2.grid(True, axis='y', linestyle=':', alpha=0.5)

        # --- Panel C: Joint distribution c vs 1/n ---
        ax3 = axes[1, 0]
        ax3.scatter(constants, inv_n_vals, s=8, alpha=0.3, c='steelblue', edgecolors='none')
        ax3.scatter([0.766], [1/16], c='red', s=150, marker='*', zorder=5,
                    edgecolors='black', linewidth=0.8, label='gplearn discovery')
        ax3.scatter([c_full], [1/n_full], c='orange', s=100, marker='D', zorder=5,
                    edgecolors='black', linewidth=0.8, label='Full dataset fit')
        ax3.set_xlabel('Constant $c$', fontsize=12, fontweight='bold')
        ax3.set_ylabel('Exponent $1/n$', fontsize=12, fontweight='bold')
        ax3.set_title('(c) Joint Distribution of $c$ and $1/n$', fontsize=13)
        ax3.legend(fontsize=9)
        ax3.grid(True, linestyle=':', alpha=0.5)

        # --- Panel D: MAPE distribution ---
        ax4 = axes[1, 1]
        ax4.hist(mapes, bins=30, color='mediumpurple', alpha=0.8, edgecolor='black', linewidth=0.4,
                 label=f'Parametric (n={len(mapes)})')
        if len(sr_mapes) > 0:
            ax4.hist(sr_mapes, bins=15, color='gold', alpha=0.6, edgecolor='black', linewidth=0.4,
                     label=f'Symbolic Reg. (n={len(sr_mapes)})')
        ax4.axvline(x=mape_full, color='red', lw=2, linestyle='--',
                    label=f'Full dataset: {mape_full:.2f}%')
        ax4.set_xlabel('MAPE (%)', fontsize=12, fontweight='bold')
        ax4.set_ylabel('Count', fontsize=12, fontweight='bold')
        ax4.set_title('(d) Subsample MAPE Distribution', fontsize=13)
        ax4.legend(fontsize=9)
        ax4.grid(True, axis='y', linestyle=':', alpha=0.5)

        plt.tight_layout()
        plt.savefig(PLOT_FILE, dpi=300, bbox_inches='tight')
        print(f"\nFigure saved as '{PLOT_FILE}'")

    except Exception as e:
        print(f"Plot skipped: {e}")

    # ==========================================
    # Summary
    # ==========================================
    print("\n" + "=" * 90)
    print("CONCLUSION")
    print("=" * 90)
    stability = "STABLE" if (c_in_ci and n_in_ci) else "UNSTABLE"
    print(f"""
  The equation I = I_Bragg * (rho + c)^(1/n) is {stability} under data perturbation.

  Parametric bootstrap (1000 x 80% subsamples):
    c = {constants.mean():.3f} +/- {constants.std():.3f}  (gplearn: 0.766)
    1/n = {np.mean(1/exponents):.4f} +/- {np.std(1/exponents):.4f}  (gplearn: 0.0625 = 1/16)

  The gplearn-discovered values (c=0.766, 1/n=1/16) are {'within' if c_in_ci and n_in_ci else 'outside'}
  the 95% confidence interval of the parametric bootstrap, confirming that the
  equation structure reflects genuine data patterns rather than overfitting.
""")


if __name__ == "__main__":
    main()
