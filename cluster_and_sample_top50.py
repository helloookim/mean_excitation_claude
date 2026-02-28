# File Name: cluster_and_sample_top50.py

import pandas as pd
import numpy as np
import re
import os
import warnings

warnings.filterwarnings("ignore")

BASE_DIR = os.getcwd()
INPUT_FILE = os.path.join(BASE_DIR, "PubChem_Night_Dataset_Optimized.csv")
OUTPUT_FILE = os.path.join(BASE_DIR, "Geant4_Batch_Targets_Top50.csv")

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
    'U': {'Z': 92, 'A': 238.03, 'I': 890.0, 'Paul': 1.38, 'V': 6}
}
def parse_formula(formula):
    pattern = re.findall(r'([A-Z][a-z]*)(\d*\.?\d*)', str(formula))
    comp = {}
    for elem, count in pattern:
        count = float(count) if count else 1.0
        comp[elem] = comp.get(elem, 0) + count
    return comp

# ==========================================
# 2. Topological Classification Logic
# ==========================================
def classify_structure(comp):
    C = comp.get('C', 0)
    H = comp.get('H', 0)
    N = comp.get('N', 0)
    O = comp.get('O', 0)
    
    if C == 0: return "Inorganic / Invalid"
    
    # Degree of Unsaturation (DBE) = C + 1 - H/2 + N/2
    dbe = C + 1 - (H / 2) + (N / 2)
    hc_ratio = H / C if C > 0 else 0
    
    if N > 1 or O > 2:
        return "Heteroatom-Rich (Epoxy/Polyamide precursor)"
    elif dbe >= 4 and hc_ratio < 1.5:
        return "Aromatic (Benzene rings / Highly cross-linked)"
    elif dbe > 0 and dbe < 4:
        return "Cycloaliphatic / Alkene"
    else:
        return "Pure Aliphatic (Linear/Branched)"

# ==========================================
# 3. Data Processing & Equation Application
# ==========================================
def main():
    if not os.path.exists(INPUT_FILE):
        print(f"❌ Error: '{INPUT_FILE}' not found. Please wait until the scraper collects the data.")
        return

    print("🚀 [Phase 2 Init] Loading 10,000+ candidates and applying AI Topological Equation...")
    df = pd.read_csv(INPUT_FILE)
    
    # Ensure necessary columns exist; adapt these names if your scraper uses different headers
    if 'Density' not in df.columns:
        print("❌ Error: 'Density' column is missing from the dataset.")
        return
        
    df = df.dropna(subset=['Formula', 'Density'])
    results = []
    
    for _, row in df.iterrows():
        comp = parse_formula(row['Formula'])
        if not comp or 'C' not in comp: continue 
        
        try:
            rho = float(row['Density'])
        except ValueError:
            continue
            
        # Filter realistically curable aerospace resins (Density between 0.85 and 2.0)
        if rho < 0.85 or rho > 2.0: continue 
        
        num, den, total_val, total_atoms = 0.0, 0.0, 0.0, 0.0
        valid = True
        
        for elem, n_atoms in comp.items():
            if elem not in atomic_db: 
                valid = False
                break
            info = atomic_db[elem]
            mass = n_atoms * info['A']
            total_atoms += n_atoms
            
            term = mass * (info['Z'] / info['A'])
            num += term * np.log(info['I'])
            den += term
            total_val += n_atoms * info['V']
            
        if not valid or den == 0 or total_atoms == 0: continue
        
        # Calculate Classical Bragg Rule
        I_Bragg = np.exp(num / den)

        # 1/16 Topological Correction Equation (density-only form)
        I_actual = I_Bragg * (rho + 0.766)**(1/16)
        
        group = classify_structure(comp)
        
        results.append({
            'CID': row.get('CID', 'Unknown'),
            'Name': row.get('Name', 'Unknown'),
            'Formula': row['Formula'],
            'Density': rho,
            'Structural_Group': group,
            'I_Bragg_eV': round(I_Bragg, 2),
            'AI_Predicted_I_eV': round(I_actual, 2)
        })

    eval_df = pd.DataFrame(results)
    eval_df = eval_df[eval_df['Structural_Group'] != "Inorganic / Invalid"]
    
    print(f"\n✅ Successfully evaluated {len(eval_df)} curable organic candidates.")
    print("\n📊 [Topological Cluster Distribution]")
    print(eval_df['Structural_Group'].value_counts())

    # ==========================================
    # 4. Smart Stratified Sampling (The Fantastic 50)
    # ==========================================
    print("\n🎯 Selecting the representative 'Fantastic 50' for Geant4 Batch Simulation...")
    
    sampled_targets = []
    groups = eval_df['Structural_Group'].unique()
    
    # Distribute the 50 slots evenly among the discovered structural groups
    samples_per_group = max(1, 50 // len(groups))
    
    for grp in groups:
        # Sort by the AI-predicted I-value
        subset = eval_df[eval_df['Structural_Group'] == grp].sort_values('AI_Predicted_I_eV')
        if len(subset) == 0: continue
        
        # Evenly sample across the spectrum: Best shielding (low I), Average, and Worst (high I)
        # This guarantees a beautiful, widespread scatter plot for your paper.
        idx_to_pick = np.linspace(0, len(subset)-1, min(samples_per_group, len(subset)), dtype=int)
        sampled_targets.append(subset.iloc[idx_to_pick])

    # Combine and sort the final 50 candidates
    final_50_df = pd.concat(sampled_targets).sort_values('AI_Predicted_I_eV')
    
    # If the total is slightly off from 50 due to rounding, adjust it
    if len(final_50_df) > 50:
        final_50_df = final_50_df.head(50)
        
    final_50_df.to_csv(OUTPUT_FILE, index=False)
    
    print(f"\n✅ Saved successfully as '{OUTPUT_FILE}'!")
    print(f"Total selected materials: {len(final_50_df)}")
    print("This dataset is now ready to be fed into your Geant4 Batch Automation script.")

if __name__ == "__main__":
    main()