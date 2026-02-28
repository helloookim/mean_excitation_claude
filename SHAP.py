import pandas as pd
import numpy as np
import re
import os
import shap
import matplotlib.pyplot as plt
import joblib
import warnings

warnings.filterwarnings("ignore")

# ==========================================
# 0. File Paths & Database
# ==========================================
BASE_DIR = os.getcwd()
CLEANED_FILE = os.path.join(BASE_DIR, "train_data_cleaned_NISTupdate.csv")
MODEL_FILE = os.path.join(BASE_DIR, "gpr_model_final.pkl")
SCALER_FILE = os.path.join(BASE_DIR, "scaler_final.pkl")

# Atomic DB from your original code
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
    'U': {'Z': 92, 'A': 238.03, 'I': 890.0, 'Paul': 1.38, 'V': 6}
}
# Feature Names reflecting your exact calculate_features() output
feature_names = [
    'I_Bragg_Base', 
    'Density_(rho)', 
    'State_Code_(Gas=1)', 
    'H_Electron_Fraction', 
    'Avg_Electronegativity', 
    'Valence_Electron_Density'
]

# ==========================================
# 1. Feature Extraction (Identical to your logic)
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
    return {k: v/total_mass for k, v in comp.items()}

def calculate_features(row):
    comp = parse_formula(row['Formula'])
    if comp is None: return None
    rho = float(row['Density'])
    state_code = 1 if str(row['State']).strip().lower() == 'gas' else 0
    num, den, h_electrons, total_en, total_val, total_atoms = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    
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
        I_Bragg, rho, state_code, h_electrons / den, 
        total_en / total_atoms, (total_val / total_atoms) * rho
    ])

def main():
    print("Loading model and data...")
    gpr_model = joblib.load(MODEL_FILE)
    scaler = joblib.load(SCALER_FILE)
    
    df = pd.read_csv(CLEANED_FILE)
    X_raw, names = [], []
    for _, row in df.iterrows():
        feat = calculate_features(row)
        if feat is not None:
            X_raw.append(feat)
            names.append(row['Name'] if pd.notna(row['Name']) else row['Formula'])
    
    X_raw = np.array(X_raw)

    # ==========================================
    # 2. Custom Wrapper: Convert Ratio to actual eV
    # ==========================================
    def predict_actual_I_value(X_input_raw):
        """ Scales input, predicts ratio, and multiplies by I_Bragg to return eV """
        X_scaled = scaler.transform(X_input_raw)
        ratio_pred = gpr_model.predict(X_scaled)
        I_bragg = X_input_raw[:, 0]
        return ratio_pred * I_bragg

    # ==========================================
    # 3. Initialize SHAP
    # ==========================================
    print("\n🚀 Initializing SHAP Explainer (Running on raw physical values for interpretability)...")
    # Using K-means summary of the background to speed up KernelExplainer
    background = shap.kmeans(X_raw, 20) 
    explainer = shap.KernelExplainer(predict_actual_I_value, background)
    
    print("Calculating Global SHAP values...")
    shap_values = explainer.shap_values(X_raw)

    # ==========================================
    # 4. 🔥 AUTOMATED TEXT REPORT (For the Paper)
    # ==========================================
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Mean_Abs_Impact_(eV)': mean_abs_shap
    }).sort_values(by='Mean_Abs_Impact_(eV)', ascending=False)

    print("\n" + "="*60)
    print("🏆 GLOBAL FEATURE IMPORTANCE (Overall impact on I-value in eV)")
    print("="*60)
    for idx, row in importance_df.iterrows():
        print(f"{row['Feature']:>26} : Shifts I-value by {row['Mean_Abs_Impact_(eV)']:.2f} eV on average")

    # ==========================================
    # 5. Local Analysis for "The Fantastic 5"
    # ==========================================
    # You can add your actual top candidates here!
    candidates = [
        {'Name': '2,4-di(nonyl)phenol', 'Formula': 'C24H42O', 'Density': 0.912, 'State': 'solid'},
        {'Name': '3-methylcyclopentadecan-1-one', 'Formula': 'C16H30O', 'Density': 0.9921, 'State': 'solid'}
    ]
    
    print("\n" + "="*60)
    print("🔬 LOCAL SHAP ANALYSIS: WHY DID THE AI CHOOSE THESE?")
    print("="*60)
    
    X_target = []
    target_names = []
    for cand in candidates:
        feat = calculate_features(cand)
        if feat is not None:
            X_target.append(feat)
            target_names.append(cand['Name'])
            
    X_target = np.array(X_target)
    shap_values_target = explainer.shap_values(X_target)
    base_value = explainer.expected_value
    
    for i in range(len(target_names)):
        print(f"\n🎯 Target Molecule: {target_names[i]}")
        print(f"   Base Dataset Average I-value: {base_value:.2f} eV")
        total_effect = 0
        
        for j in range(len(feature_names)):
            effect = shap_values_target[i][j]
            total_effect += effect
            sign = "🔽" if effect < 0 else "🔼"
            print(f"   {sign} {feature_names[j]:>24} = {X_target[i][j]:.3f}  --> Impact: {effect:+.2f} eV")
            
        final_pred = base_value + total_effect
        print(f"   👉 Final AI Predicted I-value : {final_pred:.2f} eV")
        print("-" * 60)

    # ==========================================
    # 6. Save the required Figure for the Journal
    # ==========================================
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_raw, feature_names=feature_names, show=False)
    plt.title("Global Impact of Physical Features on $I$-value Predictions (eV)", fontsize=14)
    plt.tight_layout()
    plt.savefig("SHAP_Global_Summary.png", dpi=300)
    print("\n✅ SHAP_Global_Summary.png saved successfully for your manuscript.")

if __name__ == "__main__":
    main()