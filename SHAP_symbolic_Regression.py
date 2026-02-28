import pandas as pd
import numpy as np
import re
import os
import warnings
from gplearn.genetic import SymbolicRegressor
from sklearn.metrics import mean_absolute_percentage_error
import matplotlib.pyplot as plt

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
# ==========================================
# 1. Feature Extraction (Targeting Top 4)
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

def main():
    print("Loading cleaned dataset...")
    df = pd.read_csv(CLEANED_FILE)
    
    X_features, y_target, I_bragg_list, names = [], [], [], []
    
    for _, row in df.iterrows():
        comp = parse_formula(row['Formula'])
        if comp is None: continue
        
        rho = float(row['Density'])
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
    
        if den == 0 or total_atoms == 0: continue
        
        I_Bragg = np.exp(num / den)
        
        # Calculate the Top 4 Features from SHAP
        density = rho
        val_elec_dens = (total_val / total_atoms) * rho
        avg_en = total_en / total_atoms
        h_elec_frac = h_electrons / den
        
        # X variables (Top 4)
        X_features.append([density, val_elec_dens, avg_en, h_elec_frac])
        
        # y target: The ratio between Experimental and Bragg
        # We want the AI to learn how to correct the Bragg value
        y_target.append(row['I_exp'] / I_Bragg)
        
        I_bragg_list.append(I_Bragg)
        names.append(row['Name'] if pd.notna(row['Name']) else row['Formula'])
    
    X_features = np.array(X_features)
    y_target = np.array(y_target)
    I_bragg_list = np.array(I_bragg_list)
    
    # Feature mapping for final equation string
    feature_names = ['Density', 'ValenceElecDens', 'AvgElectronegativity', 'HElecFraction']
    
    # ==========================================
    # 2. Symbolic Regression (Evolutionary Algorithm)
    # ==========================================
    print("\n🚀 Starting Evolutionary Algorithm (Symbolic Regression)...")
    print("Objective: Discover a topological correction equation for the Bragg Rule.")
    print("Target Formula: I_actual = I_Bragg * f(Density, ValenceElecDens, AvgElectronegativity, HElecFraction)\n")
    
    # parsimony_coefficient is kept relatively high (0.01) to punish bloated, complex equations
    est_gp = SymbolicRegressor(population_size=5000,
                                generations=300,             # Increased from 50 to 100
                                stopping_criteria=0.001,
                                p_crossover=0.7, p_subtree_mutation=0.1,
                                p_hoist_mutation=0.05, p_point_mutation=0.1,
                                max_samples=0.9, verbose=1,
                                parsimony_coefficient=0.0005, # DRASTICALLY lowered (was 0.01)
                                random_state=42,
                                function_set=('add', 'sub', 'mul', 'div', 'sqrt', 'log', 'abs'))
    
    est_gp.fit(X_features, y_target)
    
    # ==========================================
    # 3. Output the Final Equation & Evaluate
    # ==========================================
    equation_str = str(est_gp._program)
    
    # Replace the generic X0, X1 placeholders with actual physical variable names
    for i, name in enumerate(feature_names):
        equation_str = equation_str.replace(f'X{i}', name)
        
    print("\n" + "="*80)
    print("🎉 [BREAKTHROUGH] AI-DISCOVERED NON-LOCAL TOPOLOGICAL CORRECTION EQUATION")
    print("="*80)
    print(f"\n I_actual = I_Bragg * [ {equation_str} ]\n")
    print("="*80)
    
    # Evaluate the performance
    y_pred_ratio = est_gp.predict(X_features)
    I_pred_eq = y_pred_ratio * I_bragg_list
    
    mape_bragg = mean_absolute_percentage_error(y_target * I_bragg_list, I_bragg_list) * 100
    mape_eq = mean_absolute_percentage_error(y_target * I_bragg_list, I_pred_eq) * 100
    
    print(f"\n📊 PERFORMANCE EVALUATION (OVER 160 COMPOUNDS):")
    print(f"Original Bragg Rule Error (MAPE) : {mape_bragg:.2f}%")
    print(f"New Symbolic Equation Error (MAPE): {mape_eq:.2f}%")
    print("\nIf the new equation's MAPE is significantly lower than the Bragg Rule,")
    print("you have successfully mathematically modeled the missing topological physics!")

if __name__ == "__main__":
    main()