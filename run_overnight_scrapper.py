import pandas as pd
import requests
import re
import time
import os
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")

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
        prop_url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/property/MolecularFormula,IUPACName/JSON"
        prop_res = requests.get(prop_url, timeout=5)
        if prop_res.status_code == 200:
            props = prop_res.json()['PropertyTable']['Properties'][0]
            formula = props.get('MolecularFormula')
            name = props.get('IUPACName', name)
    except Exception:
        return None, None, None

    if formula:
        try:
            view_url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/{cid}/JSON?heading=Density"
            view_res = requests.get(view_url, timeout=5)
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
    OUTPUT_FILE = os.path.join(BASE_DIR, "PubChem_Night_Dataset.csv")
    
    # 💡 오늘 밤 현실적인 타겟으로 수정 (1만 개, 약 6~7시간 소요)
    START_CID = 20001
    END_CID = 30000 
    
    # 💡 50개 탐색마다 파일에 저장하도록 수정 (약 2분마다 파일 업데이트됨)
    SAVE_INTERVAL = 50 

    print(f"\n🌙 [야간 무인 스크래핑 재가동]")
    print(f"목표 범위: CID {START_CID} ~ {END_CID}")
    
    results_buffer = []
    
    for cid in tqdm(range(START_CID, END_CID + 1), desc="Scraping"):
        name, formula, density = get_compound_data_by_cid(cid)
        
        if formula and density:
            results_buffer.append({'CID': cid, 'Name': name, 'Formula': formula, 'Density': density})
            # 💡 찾을 때마다 프로그래스바 위로 텍스트 띄워주기 (tqdm.write 사용)
            tqdm.write(f"🎯 발견! CID {cid}: {name} ({formula}), 밀도: {density}")
            
        if cid % SAVE_INTERVAL == 0 and len(results_buffer) > 0:
            df_chunk = pd.DataFrame(results_buffer)
            df_chunk.to_csv(OUTPUT_FILE, mode='a', header=not os.path.exists(OUTPUT_FILE), index=False)
            results_buffer = [] 
            
        time.sleep(0.3) 

    if len(results_buffer) > 0:
        df_chunk = pd.DataFrame(results_buffer)
        df_chunk.to_csv(OUTPUT_FILE, mode='a', header=not os.path.exists(OUTPUT_FILE), index=False)

if __name__ == "__main__":
    main()