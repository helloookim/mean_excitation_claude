import pandas as pd
import numpy as np
import re
import os
import joblib
import warnings

warnings.filterwarnings("ignore")

# ==========================================
# 1. 원자 데이터베이스 (스크래핑된 데이터 처리를 위해 Br 추가)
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
    'Br': {'Z': 35, 'A': 79.90, 'I': 343.0, 'Paul': 2.96, 'V': 7}, # 추가됨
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
# 2. 피처 추출 함수 (원본과 동일)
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
    state_code = 1 if str(row.get('State', 'solid')).strip().lower() == 'gas' else 0
    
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
    
    return [
        I_Bragg,                        
        rho,                            
        state_code,                     
        h_electrons / den,              
        total_en / total_atoms,         
        (total_val / total_atoms) * rho 
    ]

# ==========================================
# 3. 모델 로드 및 예측 파트
# ==========================================
def main():
    BASE_DIR = os.getcwd()
    #PUBCHEM_FILE = os.path.join(BASE_DIR, "PubChem_CID_Scanned.csv")
    PUBCHEM_FILE = os.path.join(BASE_DIR, "PubChem_Night_Dataset_Optimized.csv")
    MODEL_FILE = os.path.join(BASE_DIR, "gpr_model_final.pkl")
    SCALER_FILE = os.path.join(BASE_DIR, "scaler_final.pkl")

    # 1. 파일 존재 여부 확인
    for file_path in [PUBCHEM_FILE, MODEL_FILE, SCALER_FILE]:
        if not os.path.exists(file_path):
            print(f"❌ 오류: '{os.path.basename(file_path)}' 파일을 찾을 수 없습니다.")
            return

    # 2. 사전 학습된 모델과 스케일러 로드
    print("1. 학습된 GPR 모델 및 스케일러 불러오는 중...")
    scaler = joblib.load(SCALER_FILE)
    gpr_model = joblib.load(MODEL_FILE)
    print("✅ 로드 완료.")

    # 3. 데이터 로드 및 피처 계산
    print("2. 새로운 물질(PubChem 데이터) 피처 전처리 중...")
    df_pubchem = pd.read_csv(PUBCHEM_FILE)
    
    valid_indices = []
    features_list = []
    
    for idx, row in df_pubchem.iterrows():
        feat = calculate_features(row)
        if feat is not None:
            valid_indices.append(idx)
            features_list.append(feat)

    if not features_list:
        print("예측할 수 있는 유효한 데이터가 없습니다. (원자 DB에 없는 원소 포함 등)")
        return

    # 4. 스케일링 및 일괄 예측 (Vectorized Prediction)
    print(f"3. 총 {len(features_list)}개 물질에 대한 I-value 예측 수행 중...")
    X_new = np.array(features_list)
    X_new_scaled = scaler.transform(X_new)
    
    # 예측 수행 (Correction Factor 및 불확실성 반환)
    pred_ratios, stds = gpr_model.predict(X_new_scaled, return_std=True)
    
    # 5. 최종 I-value 계산 및 결과 저장
    # pred_ratios * I_Bragg (X_new[:, 0]은 I_Bragg 값)
    predicted_I_values = pred_ratios * X_new[:, 0]
    uncertainties = stds * X_new[:, 0] # 불확실성(sigma)을 eV 단위로 변환

    # 결과를 데이터프레임에 매핑
    df_valid = df_pubchem.loc[valid_indices].copy()
    df_valid['Predicted_I_value'] = predicted_I_values
    df_valid['Uncertainty_eV'] = uncertainties
    df_valid['I_Bragg'] = X_new[:, 0]

    # I-value가 낮은 순서대로 정렬
    df_sorted = df_valid.sort_values(by='Predicted_I_value', ascending=True)

    print("\n==========================================================")
    print("🏆 [이론적 한계치] 전체 차폐재 후보 Top 3 (기체/액체 포함)")
    print("==========================================================")
    print(df_sorted[['Name', 'Formula', 'Density', 'Predicted_I_value', 'Uncertainty_eV']].head(3).to_string(index=False))

    # ---------------------------------------------------------
    # [추가된 부분] 고체/수지형 신소재 필터링 로직
    # 우주선 차폐재로 쓸 수 있는 플라스틱/고분자류는 통상 밀도 0.85 이상
    # ---------------------------------------------------------
    df_solid = df_sorted[df_sorted['Density'] >= 0.85]
# ---------------------------------------------------------
    # [수정된 부분] 고체/수지형 신소재 필터링 로직 (아웃라이어 제거 및 Top 10 확대)
    # ---------------------------------------------------------
    # 밀도가 0.85 이상, 3.0 이하인 현실적인 고체/수지 전구체 후보군 추출
    df_solid = df_sorted[(df_sorted['Density'] >= 0.85) & (df_sorted['Density'] <= 3.0)]

    print("\n==========================================================")
    print("🚀 [실전 적용 가능] 고체/수지형 차폐재 후보 Top 20 (밀도 0.85 ~ 3.0)")
    print("==========================================================")
    if not df_solid.empty:
        print(df_solid[['Name', 'Formula', 'Density', 'Predicted_I_value', 'Uncertainty_eV']].head(20).to_string(index=False))
    else:
        print("해당 밀도 조건을 만족하는 고체 물질이 없습니다.")
    print("==========================================================\n")
    
    output_file = os.path.join(BASE_DIR, "Phase2_Inference_Results.csv")
    df_sorted.to_csv(output_file, index=False)
    print(f"✅ 전체 예측 결과가 '{os.path.basename(output_file)}'에 저장되었습니다.")

if __name__ == "__main__":
    main()