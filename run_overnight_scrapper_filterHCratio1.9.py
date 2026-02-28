import pandas as pd
import requests
import re
import time
import os
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")

# ==========================================
# 🧪 1. 물리/화학적 필터링 함수
# ==========================================
def is_valid_formula(formula):
    """C, H, O로만 구성되어 있으며, H/C 비율이 1.9 이상인지 검증"""
    if not formula:
        return False, "화학식 없음"
        
    elements = re.findall(r'([A-Z][a-z]*)(\d*)', formula)
    c_count, h_count = 0, 0
    
    for el, count_str in elements:
        if el not in ['C', 'H', 'O']:
            return False, f"불순물({el}) 포함"
            
        count = int(count_str) if count_str else 1
        if el == 'C': c_count = count
        if el == 'H': h_count = count
        
    if c_count == 0:
        return False, "무기물(탄소 없음)"
        
    hc_ratio = h_count / c_count
    if hc_ratio < 1.9:
        return False, f"H/C 비율 미달 ({hc_ratio:.2f})"
        
    return True, f"H/C = {hc_ratio:.2f}"

def is_valid_density(density):
    """밀도가 우주항공 구조재 수지(Resin) 기준(0.85 ~ 1.5 g/cm3)에 맞는지 검증"""
    if density is None:
        return False
    return 0.85 <= density <= 1.5

# ==========================================
# 🌐 2. API 호출 함수 (가벼운 것과 무거운 것 분리)
# ==========================================
def get_basic_info(cid):
    """가벼운 API: 이름과 화학식만 먼저 빠르게 가져옴"""
    name, formula = f"Unknown_{cid}", None
    try:
        prop_url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/property/MolecularFormula,IUPACName/JSON"
        prop_res = requests.get(prop_url, timeout=5)
        if prop_res.status_code == 200:
            props = prop_res.json()['PropertyTable']['Properties'][0]
            formula = props.get('MolecularFormula')
            name = props.get('IUPACName', name)
    except Exception:
        pass
    return name, formula

def extract_density_from_text(text):
    pattern = r"(\d+\.?\d*)\s*(g/cm3|g/mL|g/cc|g/cu cm)"
    match = re.search(pattern, text, re.IGNORECASE)
    return float(match.group(1)) if match else None

def extract_strings_from_json(obj):
    strings = []
    if isinstance(obj, dict):
        if 'StringWithMarkup' in obj:
            for item in obj['StringWithMarkup']:
                if 'String' in item:
                    strings.append(item['String'])
        for key, value in obj.items():
            strings.extend(extract_strings_from_json(value))
    elif isinstance(obj, list):
        for item in obj:
            strings.extend(extract_strings_from_json(item))
    return strings

def get_density(cid):
    """무거운 API: 1차 필터를 통과한 물질만 밀도를 파싱함"""
    try:
        view_url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/{cid}/JSON?heading=Density"
        view_res = requests.get(view_url, timeout=5)
        if view_res.status_code == 200:
            all_texts = extract_strings_from_json(view_res.json())
            for text in all_texts:
                density = extract_density_from_text(text)
                if density: return density
    except Exception:
        pass
    return None

# ==========================================
# 🚀 3. 메인 스크래핑 루프
# ==========================================
def main():
    BASE_DIR = os.getcwd()
    # 💡 직관적인 파일명으로 변경
    OUTPUT_FILE = os.path.join(BASE_DIR, "PubChem_Filtered_HC1.9_Density0.85-1.5.csv")
    
    START_CID = 5000
    END_CID = 30000 
    SAVE_INTERVAL = 50 

    print(f"\n🌙 [최적화된 야간 무인 스크래핑 가동]")
    print(f"목표 범위: CID {START_CID} ~ {END_CID}")
    print(f"저장 파일: {os.path.basename(OUTPUT_FILE)}\n")
    
    results_buffer = []
    
    for cid in tqdm(range(START_CID, END_CID + 1), desc="Scraping"):
        # 1단계: 가벼운 API로 화학식 먼저 확인
        name, formula = get_basic_info(cid)
        
        # 2단계: 화학식 필터링 (통과 못하면 밀도 확인 안 함 -> 속도 향상!)
        valid_formula, formula_reason = is_valid_formula(formula)
        if not valid_formula:
            time.sleep(0.3) # API 과부하 방지
            continue
            
        # 3단계: 무거운 API로 밀도 확인 (엘리트 후보군만)
        density = get_density(cid)
        
        # 4단계: 밀도 필터링
        if is_valid_density(density):
            results_buffer.append({'CID': cid, 'Name': name, 'Formula': formula, 'Density': density})
            tqdm.write(f"🎯 잭팟! CID {cid}: {name} ({formula}) | {formula_reason} | 밀도: {density}")
            
        # 주기적 저장
        if cid % SAVE_INTERVAL == 0 and len(results_buffer) > 0:
            df_chunk = pd.DataFrame(results_buffer)
            df_chunk.to_csv(OUTPUT_FILE, mode='a', header=not os.path.exists(OUTPUT_FILE), index=False)
            results_buffer = [] 
            
        time.sleep(0.3) 

    # 남은 데이터 최종 저장
    if len(results_buffer) > 0:
        df_chunk = pd.DataFrame(results_buffer)
        df_chunk.to_csv(OUTPUT_FILE, mode='a', header=not os.path.exists(OUTPUT_FILE), index=False)
        print("\n✅ 최종 저장 완료!")

if __name__ == "__main__":
    main()