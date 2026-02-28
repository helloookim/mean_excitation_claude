import pandas as pd
import requests
import re
import time
from tqdm import tqdm

def extract_density_from_text(text):
    """정규표현식을 통해 텍스트에서 밀도 수치만 추출"""
    pattern = r"(\d+\.?\d*)\s*(g/cm3|g/mL|g/cc|g/cu cm)"
    match = re.search(pattern, text, re.IGNORECASE)
    if match:
        return float(match.group(1))
    return None

def extract_strings_from_json(obj):
    """JSON 구조의 깊이와 상관없이 모든 'String' 값을 재귀적으로 추출 (버그 해결의 핵심)"""
    strings = []
    if isinstance(obj, dict):
        # 'StringWithMarkup' 키가 있으면 내부의 텍스트를 수집
        if 'StringWithMarkup' in obj:
            for item in obj['StringWithMarkup']:
                if 'String' in item:
                    strings.append(item['String'])
        # 딕셔너리 내부를 계속 파고듦
        for key, value in obj.items():
            strings.extend(extract_strings_from_json(value))
    elif isinstance(obj, list):
        # 리스트 내부의 요소들을 순회
        for item in obj:
            strings.extend(extract_strings_from_json(item))
    return strings

def get_compound_data_by_cid(cid):
    name = f"Unknown_{cid}"
    formula = None
    density = None
    
    # 1. 분자식 및 이름 추출
    try:
        prop_url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/property/MolecularFormula,IUPACName/JSON"
        prop_res = requests.get(prop_url, timeout=5)
        if prop_res.status_code == 200:
            props = prop_res.json()['PropertyTable']['Properties'][0]
            formula = props.get('MolecularFormula')
            name = props.get('IUPACName', name)
    except Exception:
        return None, None, None

    # 2. 밀도 추출 (재귀 탐색 적용)
    if formula:
        try:
            view_url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/{cid}/JSON?heading=Density"
            view_res = requests.get(view_url, timeout=5)
            
            if view_res.status_code == 200:
                data = view_res.json()
                # 수정된 부분: JSON 내의 모든 텍스트를 무조건 다 뽑아냄
                all_texts = extract_strings_from_json(data)
                
                # 추출된 텍스트 중 밀도 값이 있는지 검사
                for text in all_texts:
                    density = extract_density_from_text(text)
                    if density: 
                        break # 유효한 밀도값을 찾으면 즉시 종료
        except Exception:
            pass

    return name, formula, density

def scan_cids_for_materials(start_cid, end_cid):
    results = []
    print(f"\n[CID {start_cid} ~ {end_cid} 스캐닝 시작]")
    
    for cid in tqdm(range(start_cid, end_cid + 1), desc="Scanning CIDs"):
        name, formula, density = get_compound_data_by_cid(cid)
        
        # 화학식과 밀도가 모두 존재하는 물질만 저장
        if formula and density:
            results.append({
                'CID': cid,
                'Name': name,
                'Formula': formula,
                'Density': density
            })
            
        time.sleep(0.2) 
        
    return pd.DataFrame(results)

if __name__ == "__main__":
    test_start = 8000
    test_end = 8200
    
    final_dataset = scan_cids_for_materials(test_start, test_end)
    
    if not final_dataset.empty:
        final_dataset.to_csv("PubChem_CID_Scanned.csv", index=False)
        print("\n[스크래핑 성공!]")
        print(f"총 확보된 물질 수: {len(final_dataset)} 개")
        print(final_dataset.head())
    else:
        print("\n[알림] 해당 CID 구간에서 밀도 데이터가 있는 물질을 찾지 못했습니다.")