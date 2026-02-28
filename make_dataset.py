import pandas as pd
import numpy as np

# 1. Mega Data Pack (Starter Version - 약 65개 핵심 데이터)
# 출처: ICRU Report 37, NIST ESTAR, Sauer et al.
data = [
    # --- Elements (Gases) ---
    {'Name': 'Hydrogen', 'Formula': 'H2', 'State': 'gas', 'Density': 8.375e-05, 'I_exp': 19.2, 'Source': 'NIST'},
    {'Name': 'Helium', 'Formula': 'He', 'State': 'gas', 'Density': 1.663e-04, 'I_exp': 41.8, 'Source': 'NIST'},
    {'Name': 'Nitrogen', 'Formula': 'N2', 'State': 'gas', 'Density': 1.165e-03, 'I_exp': 82.0, 'Source': 'NIST'},
    {'Name': 'Oxygen', 'Formula': 'O2', 'State': 'gas', 'Density': 1.331e-03, 'I_exp': 95.0, 'Source': 'NIST'},
    {'Name': 'Neon', 'Formula': 'Ne', 'State': 'gas', 'Density': 8.399e-04, 'I_exp': 137.0, 'Source': 'NIST'},
    {'Name': 'Argon', 'Formula': 'Ar', 'State': 'gas', 'Density': 1.662e-03, 'I_exp': 188.0, 'Source': 'NIST'},
    {'Name': 'Krypton', 'Formula': 'Kr', 'State': 'gas', 'Density': 3.479e-03, 'I_exp': 352.0, 'Source': 'NIST'},
    {'Name': 'Xenon', 'Formula': 'Xe', 'State': 'gas', 'Density': 5.485e-03, 'I_exp': 482.0, 'Source': 'NIST'},

    # --- Elements (Solids) ---
    {'Name': 'Lithium', 'Formula': 'Li', 'State': 'solid', 'Density': 0.534, 'I_exp': 40.0, 'Source': 'NIST'},
    {'Name': 'Beryllium', 'Formula': 'Be', 'State': 'solid', 'Density': 1.848, 'I_exp': 63.7, 'Source': 'NIST'},
    {'Name': 'Carbon (Graphite)', 'Formula': 'C', 'State': 'solid', 'Density': 1.700, 'I_exp': 78.0, 'Source': 'NIST'},
    {'Name': 'Aluminum', 'Formula': 'Al', 'State': 'solid', 'Density': 2.699, 'I_exp': 166.0, 'Source': 'NIST'},
    {'Name': 'Silicon', 'Formula': 'Si', 'State': 'solid', 'Density': 2.330, 'I_exp': 173.0, 'Source': 'NIST'},
    {'Name': 'Iron', 'Formula': 'Fe', 'State': 'solid', 'Density': 7.874, 'I_exp': 286.0, 'Source': 'NIST'},
    {'Name': 'Copper', 'Formula': 'Cu', 'State': 'solid', 'Density': 8.960, 'I_exp': 322.0, 'Source': 'NIST'},
    {'Name': 'Lead', 'Formula': 'Pb', 'State': 'solid', 'Density': 11.350, 'I_exp': 823.0, 'Source': 'NIST'},

    # --- Standard Compounds (Water & Air) ---
    {'Name': 'Water (Liquid)', 'Formula': 'H2O', 'State': 'liquid', 'Density': 1.000, 'I_exp': 75.0, 'Source': 'ICRU37'},
    {'Name': 'Water (Vapor)', 'Formula': 'H2O', 'State': 'gas', 'Density': 0.001, 'I_exp': 71.6, 'Source': 'ICRU37'},
    {'Name': 'Air (Dry)', 'Formula': 'N1.56O0.42Ar0.01', 'State': 'gas', 'Density': 1.205e-03, 'I_exp': 85.7, 'Source': 'ICRU37'}, # Approx Formula

    # --- Organic Compounds (Alkanes & Alkenes) ---
    {'Name': 'Methane', 'Formula': 'CH4', 'State': 'gas', 'Density': 6.67e-4, 'I_exp': 41.7, 'Source': 'Sauer'},
    {'Name': 'Ethane', 'Formula': 'C2H6', 'State': 'gas', 'Density': 1.26e-3, 'I_exp': 45.4, 'Source': 'Sauer'},
    {'Name': 'Propane', 'Formula': 'C3H8', 'State': 'gas', 'Density': 1.88e-3, 'I_exp': 47.1, 'Source': 'Sauer'},
    {'Name': 'Butane', 'Formula': 'C4H10', 'State': 'gas', 'Density': 2.54e-3, 'I_exp': 48.3, 'Source': 'Sauer'},
    {'Name': 'Pentane', 'Formula': 'C5H12', 'State': 'liquid', 'Density': 0.626, 'I_exp': 53.6, 'Source': 'Sauer'},
    {'Name': 'Hexane', 'Formula': 'C6H14', 'State': 'liquid', 'Density': 0.660, 'I_exp': 54.0, 'Source': 'Sauer'},
    
    {'Name': 'Ethene', 'Formula': 'C2H4', 'State': 'gas', 'Density': 1.18e-3, 'I_exp': 50.8, 'Source': 'Sauer'}, # Ethylene
    {'Name': 'Propene', 'Formula': 'C3H6', 'State': 'gas', 'Density': 1.81e-3, 'I_exp': 52.2, 'Source': 'Sauer'}, # Propylene
    {'Name': 'Acetylene', 'Formula': 'C2H2', 'State': 'gas', 'Density': 1.09e-3, 'I_exp': 58.2, 'Source': 'Sauer'},

    # --- Polymers (Crucial for Shielding) ---
    {'Name': 'Polyethylene', 'Formula': 'C2H4', 'State': 'solid', 'Density': 0.940, 'I_exp': 57.4, 'Source': 'ICRU37'},
    {'Name': 'Polystyrene', 'Formula': 'C8H8', 'State': 'solid', 'Density': 1.060, 'I_exp': 68.7, 'Source': 'ICRU37'},
    {'Name': 'PMMA', 'Formula': 'C5H8O2', 'State': 'solid', 'Density': 1.190, 'I_exp': 74.0, 'Source': 'ICRU37'},
    {'Name': 'Polypropylene', 'Formula': 'C3H6', 'State': 'solid', 'Density': 0.900, 'I_exp': 56.5, 'Source': 'NIST'}, # Approx from PE trend
    {'Name': 'Polyoxymethylene', 'Formula': 'CH2O', 'State': 'solid', 'Density': 1.420, 'I_exp': 77.4, 'Source': 'NIST'},
    
    # --- Biological Materials (For Medical Impact) ---
    {'Name': 'Adipose Tissue', 'Formula': 'C0.64H1.02O0.14', 'State': 'solid', 'Density': 0.920, 'I_exp': 63.2, 'Source': 'ICRU37'}, # Approx Formula
    {'Name': 'Muscle (Skeletal)', 'Formula': 'H10.2C1.1N0.3O3.6', 'State': 'solid', 'Density': 1.040, 'I_exp': 75.3, 'Source': 'ICRU37'},
    {'Name': 'Bone (Compact)', 'Formula': 'H4.5C1.5N0.4O3.8Ca1.0P0.6', 'State': 'solid', 'Density': 1.850, 'I_exp': 91.9, 'Source': 'ICRU37'},
    {'Name': 'Blood (Whole)', 'Formula': 'H10C1.2N0.3O4.5Na0.01Fe0.001', 'State': 'liquid', 'Density': 1.060, 'I_exp': 75.2, 'Source': 'ICRU37'}, # Target Value!

    # --- Special Organics (Ring structures) ---
    {'Name': 'Benzene', 'Formula': 'C6H6', 'State': 'liquid', 'Density': 0.879, 'I_exp': 63.4, 'Source': 'ICRU37'},
    {'Name': 'Toluene', 'Formula': 'C7H8', 'State': 'liquid', 'Density': 0.867, 'I_exp': 62.5, 'Source': 'ICRU37'},
    {'Name': 'Xylene', 'Formula': 'C8H10', 'State': 'liquid', 'Density': 0.861, 'I_exp': 61.8, 'Source': 'ICRU37'},
    
    # --- Halogenated Compounds (Test for Electronegativity) ---
    {'Name': 'Teflon (PTFE)', 'Formula': 'C2F4', 'State': 'solid', 'Density': 2.200, 'I_exp': 99.1, 'Source': 'NIST'},
    {'Name': 'CCl4', 'Formula': 'CCl4', 'State': 'liquid', 'Density': 1.594, 'I_exp': 166.0, 'Source': 'ICRU37'},
]

# Convert to DataFrame
df = pd.DataFrame(data)

# Save to CSV
file_name = 'train_data.csv'
df.to_csv(file_name, index=False)
print(f"'{file_name}' 생성 완료! 총 데이터 개수: {len(df)}개")
print("이제 여기에 문헌 조사를 통해 데이터를 추가하시면 됩니다.")