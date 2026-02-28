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
import joblib

warnings.filterwarnings("ignore")

# ==========================================
# 0. 파일 경로 자동 설정
# ==========================================
if '__file__' in globals():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
else:
    BASE_DIR = os.getcwd()

INPUT_FILE = os.path.join(BASE_DIR, "Manual_entry.csv")
#CLEANED_FILE = os.path.join(BASE_DIR, "train_data_cleaned.csv")
CLEANED_FILE = os.path.join(BASE_DIR, "train_data_cleaned_NISTupdate.csv")
PLOT_FILE = os.path.join(BASE_DIR, "Figure_1_LOOCV_Parity_Plot_Bounded.png")

# ==========================================
# 1. 원자 데이터베이스 (Atomic DB)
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

# ==========================================
# 2. 데이터 정제 함수 (수정 없음)
# ==========================================
def process_and_save_data():
    if not os.path.exists(INPUT_FILE):
        print(f"❌ Error: '{INPUT_FILE}' 파일을 찾을 수 없습니다.")
        return None

    df = pd.read_csv(INPUT_FILE)
    
    density_dict = {
        ('Water', 'gas'): 0.0008, ('Water', 'liquid'): 1.000,
        ('Methanol', 'gas'): 0.0013, ('Methanol', 'liquid'): 0.792,
        ('Ethanol', 'gas'): 0.0019, ('Ethanol', 'liquid'): 0.789,
        ('Propanol', 'gas'): 0.0024, ('Propanol', 'liquid'): 0.803,
        ('Pentane', 'gas'): 0.0029, ('Pentane', 'liquid'): 0.626,
        ('Cyclohexane', 'gas'): 0.0034, ('Cyclohexane', 'liquid'): 0.779,
        ('Heptane', 'gas'): 0.0041, ('Heptane', 'liquid'): 0.684,
        ('Octane', 'gas'): 0.0047, ('Octane', 'liquid'): 0.703,
    }
    
    for i, row in df.iterrows():
        if pd.isna(row['Density']):
            key = (row['Name'], row['State'])
            if key in density_dict:
                df.at[i, 'Density'] = density_dict[key]
                
    for i, row in df.iterrows():
        if pd.isna(row['State']) and not pd.isna(row['Density']):
            df.at[i, 'State'] = 'gas' if row['Density'] < 0.01 else 'solid'
            
    df_cleaned = df.dropna(subset=['Formula']).copy()
    df_cleaned.to_csv(CLEANED_FILE, index=False)
    return df_cleaned

# ==========================================
# 3. 특성 추출 로직 (수정 없음)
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
# 4. LOOCV 검증 (GPR Bounds 추가됨)
# ==========================================
def main():
    if os.path.exists(CLEANED_FILE):
        print(f"Loading already cleaned data from '{CLEANED_FILE}'...")
        df = pd.read_csv(CLEANED_FILE)
    else:
        df = process_and_save_data()
        if df is None: return
        
    X, y, I_exp_list, I_bragg_list, names = [], [], [], [], []
    
    for _, row in df.iterrows():
        feat = calculate_features(row)
        if feat is not None:
            X.append(feat)
            I_bragg = feat[0]
            I_exp = row['I_exp']
            y.append(I_exp / I_bragg) 
            I_exp_list.append(I_exp)
            I_bragg_list.append(I_bragg)
            name_val = row['Name'] if pd.notna(row['Name']) else row['Formula']
            names.append(name_val)

    X = np.array(X)
    y = np.array(y)
    I_bragg_list = np.array(I_bragg_list)
    I_exp_list = np.array(I_exp_list)
    names = np.array(names)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print("\nTraining GPR with Leave-One-Out Cross-Validation (Bounded Kernel)...")
    
    # ---------------------------------------------------------
    # [핵심 변경 사항] Kernel에 Bounds(경계)를 명시적으로 부여하여 과적합 방지
    # ---------------------------------------------------------
    kernel = ConstantKernel(1.0, constant_value_bounds=(1e-3, 1e3)) * \
             Matern(length_scale=1.0, length_scale_bounds=(0.2, 50.0), nu=2.5) + \
             WhiteKernel(noise_level=0.01, noise_level_bounds=(1e-4, 0.5))
             
    model = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5, normalize_y=True, random_state=42)
    
    loo = LeaveOneOut()
    y_pred_cv = np.zeros(len(y))
    y_std_cv = np.zeros(len(y))
    
    for train_index, test_index in loo.split(X_scaled):
        X_train, X_test = X_scaled[train_index], X_scaled[test_index]
        y_train, y_test = y[train_index], y[test_index]
        
        model.fit(X_train, y_train)
        pred, std = model.predict(X_test, return_std=True)
        y_pred_cv[test_index] = pred
        y_std_cv[test_index] = std

    I_pred_cv_list = y_pred_cv * I_bragg_list
    
    mape_bragg = mean_absolute_percentage_error(I_exp_list, I_bragg_list) * 100
    mape_ai_cv = mean_absolute_percentage_error(I_exp_list, I_pred_cv_list) * 100
    
    print("\n" + "="*45)
    print("🚀 [True Validation Performance (Bounded LOOCV)]")
    print(f"Bragg Rule MAPE:    {mape_bragg:.2f}%")
    print(f"AI Model (LOOCV):   {mape_ai_cv:.2f}%")
    print("="*45 + "\n")
    
    errors = np.abs(I_pred_cv_list - I_exp_list) / I_exp_list * 100
    worst_indices = errors.argsort()[-3:][::-1]
    print("🚨 [Top 3 Worst Predictions (Needs Attention)]")
    for idx in worst_indices:
        print(f"- {names[idx]}: Exp = {I_exp_list[idx]:.1f} eV, Pred = {I_pred_cv_list[idx]:.1f} eV (Error: {errors[idx]:.2f}%)")
    
    # ==========================================
    # 5. 시각화 (Parity Plot)
    # ==========================================
    plt.figure(figsize=(8, 6))
    plt.scatter(I_exp_list, I_bragg_list, alpha=0.5, marker='^', c='blue', label=f'Bragg Rule (MAPE: {mape_bragg:.1f}%)')
    plt.scatter(I_exp_list, I_pred_cv_list, alpha=0.8, marker='o', c='red', edgecolors='k', label=f'AI Predicted LOOCV (MAPE: {mape_ai_cv:.1f}%)')
    
    max_val = max(max(I_exp_list), max(I_bragg_list))
    plt.plot([0, max_val + 20], [0, max_val + 20], 'k--', lw=2, label='Ideal Perfect Fit')
    
    plt.xlabel('Experimental $I$-value (eV)', fontsize=14)
    plt.ylabel('Predicted $I$-value (eV)', fontsize=14)
    plt.title('Performance Comparison: Bragg Rule vs ML Model (Bounded LOOCV)', fontsize=16)
    plt.legend(fontsize=12, loc='upper left')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    plt.savefig(PLOT_FILE, dpi=300)
    print(f"\n✅ Plot saved successfully as '{PLOT_FILE}'.")
    plt.show()

    # ==========================================
    # 6. 전체 데이터로 최종 모델 학습 및 저장
    # ==========================================
    print("\n🔧 Training final model on ALL data...")
    model.fit(X_scaled, y)
    print(f"   Final kernel: {model.kernel_}")

    MODEL_FILE = os.path.join(BASE_DIR, "gpr_model_final.pkl")
    SCALER_FILE = os.path.join(BASE_DIR, "scaler_final.pkl")

    joblib.dump(model, MODEL_FILE)
    joblib.dump(scaler, SCALER_FILE)
    print(f"✅ 모델이 '{MODEL_FILE}' 에 저장되었습니다!")
    print(f"✅ 스케일러가 '{SCALER_FILE}' 에 저장되었습니다!")

if __name__ == "__main__":
    main()