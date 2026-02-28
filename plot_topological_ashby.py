# File Name: plot_topological_ashby.py

import pandas as pd
import numpy as np
import re
import os
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import warnings

warnings.filterwarnings("ignore")

BASE_DIR = os.getcwd()
RAW_DATA_FILE = os.path.join(BASE_DIR, "PubChem_Night_Dataset_Optimized.csv")
TARGETS_FILE = os.path.join(BASE_DIR, "Geant4_Batch_Targets_Top50.csv")
PLOT_FILE = os.path.join(BASE_DIR, "Figure_3a_Topological_Ashby_Plot.png")

# ==========================================
# 1. Atomic Database & Helpers (For Background Data)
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

def classify_structure(comp):
    C = comp.get('C', 0)
    H = comp.get('H', 0)
    N = comp.get('N', 0)
    O = comp.get('O', 0)
    if C == 0: return "Inorganic"
    dbe = C + 1 - (H / 2) + (N / 2)
    hc_ratio = H / C if C > 0 else 0
    if N > 1 or O > 2: return "Heteroatom-Rich"
    elif dbe >= 4 and hc_ratio < 1.5: return "Aromatic"
    elif dbe > 0 and dbe < 4: return "Cycloaliphatic / Alkene"
    else: return "Pure Aliphatic"

# ==========================================
# 2. Process Background Cloud (The 526 Materials)
# ==========================================
def generate_background_data():
    df = pd.read_csv(RAW_DATA_FILE).dropna(subset=['Formula', 'Density'])
    bg_data = []
    
    for _, row in df.iterrows():
        comp = parse_formula(row['Formula'])
        if not comp or 'C' not in comp: continue 
        try: rho = float(row['Density'])
        except: continue
        if rho < 0.85 or rho > 2.0: continue 
        
        num, den, total_val, total_atoms = 0.0, 0.0, 0.0, 0.0
        valid = True
        for elem, n_atoms in comp.items():
            if elem not in atomic_db: valid = False; break
            info = atomic_db[elem]
            term = (n_atoms * info['A']) * (info['Z'] / info['A'])
            num += term * np.log(info['I'])
            den += term
            total_val += n_atoms * info['V']
            total_atoms += n_atoms
            
        if not valid or den == 0 or total_atoms == 0: continue
        
        I_Bragg = np.exp(num / den)
        I_actual = I_Bragg * (rho + 0.766)**(1/16)
        
        bg_data.append({
            'Density': rho,
            'I_Predicted': I_actual,
            'Group': classify_structure(comp)
        })
    return pd.DataFrame(bg_data)

# ==========================================
# 3. Plotting the Ashby Map (Nature Portfolio Style)
# ==========================================
def main():
    print("Generating background topological data...")
    bg_df = generate_background_data()
    bg_df = bg_df[bg_df['Group'] != "Inorganic"]
    
    print("Loading Geant4 target selections...")
    target_df = pd.read_csv(TARGETS_FILE)
    
    # Define a highly professional, colorblind-friendly palette
    colors = {
        'Aromatic': '#D55E00',            # Vermillion (Red/Orange)
        'Pure Aliphatic': '#0072B2',      # Blue
        'Heteroatom-Rich': '#009E73',     # Green
        'Cycloaliphatic / Alkene': '#CC79A7' # Reddish Purple
    }
    
    # Mapping for your exact string outputs
    group_map = {
        'Aromatic (Benzene rings / Highly cross-linked)': 'Aromatic',
        'Pure Aliphatic (Linear/Branched)': 'Pure Aliphatic',
        'Heteroatom-Rich (Epoxy/Polyamide precursor)': 'Heteroatom-Rich',
        'Cycloaliphatic / Alkene': 'Cycloaliphatic / Alkene'
    }

    plt.figure(figsize=(10, 7))
    
    # 1. Plot the Background Cloud (The Design Space)
    for group_name, color in colors.items():
        subset = bg_df[bg_df['Group'] == group_name]
        plt.scatter(subset['Density'], subset['I_Predicted'], 
                    alpha=0.15, s=40, c=color, edgecolors='none', zorder=1)

    # 2. Plot the Geant4 Targets (The Fantastic 48)
    for index, row in target_df.iterrows():
        mapped_group = group_map.get(row['Structural_Group'], 'Pure Aliphatic')
        color = colors[mapped_group]
        
        # Add a label only for the first instance to populate the legend cleanly
        label = mapped_group if index < 4 else ""
        
        plt.scatter(row['Density'], row['AI_Predicted_I_eV'], 
                    alpha=1.0, s=250, c=color, marker='*', edgecolors='black', 
                    linewidths=1.2, label=label, zorder=5)

    # 3. Aesthetics & Formatting
    plt.xlabel(r'Macroscopic Density, $\rho$ (g/cm$^3$)', fontsize=15, fontweight='bold')
    plt.ylabel(r'AI-Predicted Mean Excitation Energy, $I_{pred}$ (eV)', fontsize=15, fontweight='bold')
    plt.title('Topological Ashby Map for Aerospace Shielding Resins', fontsize=16, pad=15)
    
    # Clean up the legend (remove duplicates)
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys(), title="Geant4 Simulation Targets", 
               title_fontsize='13', fontsize='12', loc='upper left', framealpha=0.9, shadow=True)

    plt.grid(True, linestyle='--', alpha=0.5, zorder=0)
    plt.tight_layout()
    
    plt.savefig(PLOT_FILE, dpi=300, bbox_inches='tight')
    print(f"✅ High-resolution Tier-1 ready plot saved as: {PLOT_FILE}")

if __name__ == "__main__":
    main()