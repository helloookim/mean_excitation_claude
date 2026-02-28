import pandas as pd
import re

# 주요 원소들의 물리화학적 속성 사전 (원자량, 가전자 수, Pauling 전기음성도)
ELEMENT_PROPS = {
    'H':  {'mass': 1.008,  'val_e': 1, 'en': 2.20},
    'C':  {'mass': 12.011, 'val_e': 4, 'en': 2.55},
    'N':  {'mass': 14.007, 'val_e': 5, 'en': 3.04},
    'O':  {'mass': 15.999, 'val_e': 6, 'en': 3.44},
    'F':  {'mass': 18.998, 'val_e': 7, 'en': 3.98},
    'Cl': {'mass': 35.45,  'val_e': 7, 'en': 3.16},
    'Br': {'mass': 79.904, 'val_e': 7, 'en': 2.96},
    'S':  {'mass': 32.06,  'val_e': 6, 'en': 2.58},
    'P':  {'mass': 30.974, 'val_e': 5, 'en': 2.19}
}

def parse_formula(formula):
    """화학식(예: C3H6Br2)을 파싱하여 원소별 개수 딕셔너리로 반환"""
    # 정규표현식: 대문자+소문자(선택) 그리고 숫자(선택)
    pattern = r"([A-Z][a-z]*)(\d*)"
    matches = re.findall(pattern, formula)
    
    comp_dict = {}
    for element, count in matches:
        count = int(count) if count else 1
        comp_dict[element] = comp_dict.get(element, 0) + count
    return comp_dict

def calculate_features(row):
    formula = row['Formula']
    density = row['Density']
    
    comp_dict = parse_formula(formula)
    
    total_atoms = sum(comp_dict.values())
    total_mass = 0.0
    total_val_e = 0
    total_en = 0.0
    h_atoms = comp_dict.get('H', 0)
    
    for element, count in comp_dict.items():
        if element in ELEMENT_PROPS:
            props = ELEMENT_PROPS[element]
            total_mass += props['mass'] * count
            total_val_e += props['val_e'] * count
            total_en += props['en'] * count
        else:
            # 사전에 없는 희귀 원소(금속 등)가 포함된 경우 계산에서 제외 처리
            return pd.Series([None, None, None])

    # 1. 수소 분율 (Atomic H-fraction)
    h_fraction = h_atoms / total_atoms if total_atoms > 0 else 0
    
    # 2. 평균 전기음성도 (Mean Electronegativity)
    mean_en = total_en / total_atoms if total_atoms > 0 else 0
    
    # 3. 가전자 밀도 (Valence Electron Density, 단위 부피당 가전자 수에 비례하는 근사치)
    # n_e ~ (Z_val / MW) * 밀도
    val_e_density = (total_val_e / total_mass) * density if total_mass > 0 else 0

    return pd.Series([h_fraction, mean_en, val_e_density])

# --- 실행 부분 ---
# Step 1에서 생성된 CSV 파일을 불러옵니다.
df = pd.read_csv("PubChem_CID_Scanned.csv")

print("피처 엔지니어링 수행 중...")
# 계산된 피처들을 새로운 컬럼으로 추가
df[['H_Fraction', 'Mean_EN', 'Valence_e_Density']] = df.apply(calculate_features, axis=1)

# 계산에 실패한 행(사전에 없는 원소 포함) 제거
df = df.dropna(subset=['H_Fraction'])

print("\n[피처 엔지니어링 완료]")
print(df[['Name', 'Formula', 'Density', 'H_Fraction', 'Mean_EN', 'Valence_e_Density']].head())

# 최종 입력 데이터 저장
df.to_csv("GPR_Input_Features.csv", index=False)