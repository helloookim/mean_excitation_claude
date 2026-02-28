import pandas as pd
import requests
import re
import time
import os
from tqdm import tqdm
import warnings
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

warnings.filterwarnings("ignore")

# ==========================================
# 💡 1. 고성능 세션(Session) 엔진 장착
# 매번 새로운 연결을 맺지 않고 기존 연결을 재사용하여 속도를 극대화합니다.
# ==========================================
session = requests.Session()
# 서버 불안정 시 자동 재시도 설정 (총 3번 시도, 0.5초 대기)
retry = Retry(total=3, connect=3, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504])
adapter = HTTPAdapter(max_retries=retry, pool_connections=10, pool_maxsize=10)
session.mount('http://', adapter)
session.mount('https://', adapter)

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

def get_compound_data_by_cid(cid):
    name, formula, density = f"Unknown_{cid}", None, None
    try:
        # requests.get -> session.get 으로 변경
        prop_url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/property/MolecularFormula,IUPACName/JSON"
        prop_res = session.get(prop_url, timeout=5)
        if prop_res.status_code == 200:
            props = prop_res.json()['PropertyTable']['Properties'][0]
            formula = props.get('MolecularFormula')
            name = props.get('IUPACName', name)
    except Exception:
        return None, None, None

    if formula:
        try:
            # requests.get -> session.get 으로 변경
            view_url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/{cid}/JSON?heading=Density"
            view_res = session.get(view_url, timeout=5)
            if view_res.status_code == 200:
                all_texts = extract_strings_from_json(view_res.json())
                for text in all_texts:
                    density = extract_density_from_text(text)
                    if density: break
        except Exception:
            pass
    return name, formula, density

def main():
    BASE_DIR = os.getcwd()
    OUTPUT_FILE = os.path.join(BASE_DIR, "PubChem_Night_Dataset_Optimized.csv")
    
    START_CID = 150001
    END_CID = 500000 
    SAVE_INTERVAL = 50 

    print(f"\n🚀 [초고속 세션 기반 무인 스크래핑 가동]")
    print(f"목표 범위: CID {START_CID} ~ {END_CID}")
    print(f"저장 파일: {os.path.basename(OUTPUT_FILE)}\n")
    
    results_buffer = []
    
    for cid in tqdm(range(START_CID, END_CID + 1), desc="Scraping"):
        name, formula, density = get_compound_data_by_cid(cid)
        
        if formula and density:
            results_buffer.append({'CID': cid, 'Name': name, 'Formula': formula, 'Density': density})
            tqdm.write(f"🎯 발견! CID {cid}: {name} ({formula}), 밀도: {density}")
            
        if cid % SAVE_INTERVAL == 0 and len(results_buffer) > 0:
            df_chunk = pd.DataFrame(results_buffer)
            df_chunk.to_csv(OUTPUT_FILE, mode='a', header=not os.path.exists(OUTPUT_FILE), index=False)
            results_buffer = [] 
            
        # 💡 PubChem API 제한(초당 5회) 준수를 위한 최소 대기 시간 (0.3 -> 0.22로 단축)
        # 세션을 사용하므로 네트워크 오버헤드가 줄어들어 0.22초로 타이트하게 잡아도 안전합니다.
        time.sleep(0.22) 

    if len(results_buffer) > 0:
        df_chunk = pd.DataFrame(results_buffer)
        df_chunk.to_csv(OUTPUT_FILE, mode='a', header=not os.path.exists(OUTPUT_FILE), index=False)
        print("\n✅ 최종 저장 완료!")

if __name__ == "__main__":
    main()