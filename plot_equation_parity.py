# 파일명: plot_equation_parity.py

import pandas as pd
import numpy as np
import re
import os
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_percentage_error
import warnings

warnings.filterwarnings("ignore")

BASE_DIR = os.getcwd()
CLEANED_FILE = os.path.join(BASE_DIR, "train_data_cleaned_NISTupdate.csv")
PLOT_FILE = os.path.join(BASE_DIR, "Figure_2_Equation_Parity_Plot.png")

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

def parse_formula(formula):
    pattern = re.findall(r'([A-Z][a-z]*)(\d*\.?\d*)', str(formula))
    comp = {}
    for elem, count in pattern:
        if elem not in atomic_db: return None
        count = float(count) if count else 1.0
        comp[elem] = comp.get(elem, 0) + count * atomic_db[elem]['A']
    return {k: v/sum(comp.values()) for k, v in comp.items()} if sum(comp.values()) > 0 else None

# ==========================================
# 2. 데이터 처리 및 방정식 적용
# ==========================================
def main():
    print("Loading data and applying the Toplogical Equation...")
    df = pd.read_csv(CLEANED_FILE)
    
    I_exp_list, I_bragg_list, I_ai_list = [], [], []
    
    for _, row in df.iterrows():
        comp = parse_formula(row['Formula'])
        if comp is None: continue
        
        rho = float(row['Density'])
        num, den, total_val, total_atoms = 0.0, 0.0, 0.0, 0.0
        
        for elem, weight in comp.items():
            info = atomic_db[elem]
            n_atoms = weight / info['A']
            total_atoms += n_atoms
            
            term = weight * (info['Z'] / info['A'])
            num += term * np.log(info['I'])
            den += term
            total_val += n_atoms * info['V']
            
        if den == 0 or total_atoms == 0: continue
        
        # 기본 Bragg 예측값
        I_Bragg = np.exp(num / den)
        
        # 💡 1/16 Topological Correction Equation (density-only form)
        I_AI_Equation = I_Bragg * (rho + 0.766)**(1/16)
        
        I_exp_list.append(row['I_exp'])
        I_bragg_list.append(I_Bragg)
        I_ai_list.append(I_AI_Equation)

    I_exp_list = np.array(I_exp_list)
    I_bragg_list = np.array(I_bragg_list)
    I_ai_list = np.array(I_ai_list)

    # ==========================================
    # 3. 에러율(MAPE) 계산
    # ==========================================
    mape_bragg = mean_absolute_percentage_error(I_exp_list, I_bragg_list) * 100
    mape_ai = mean_absolute_percentage_error(I_exp_list, I_ai_list) * 100

    print(f"Bragg Rule MAPE: {mape_bragg:.2f}%")
    print(f"AI Equation MAPE: {mape_ai:.2f}%")

    # ==========================================
    # 4. 고해상도 논문용 그래프 생성 (Nature Portfolio Style)
    # ==========================================
    plt.figure(figsize=(9, 7))
    
    # y=x 완벽한 예측 기준선
    max_val = max(max(I_exp_list), max(I_bragg_list))
    plt.plot([0, max_val + 20], [0, max_val + 20], color='black', linestyle='--', linewidth=2, label='Perfect Agreement', zorder=1)
    
    # 1. 고전적인 Bragg 법칙 결과 (파란색, 오차가 큼을 보여줌)
    plt.scatter(I_exp_list, I_bragg_list, alpha=0.4, marker='s', s=50, c='royalblue', edgecolors='none', 
                label=f'Classical Bragg Rule (Error: {mape_bragg:.2f}%)', zorder=2)
    
    # 2. 우리의 새로운 방정식 결과 (빨간색, y=x 선에 완벽히 밀착됨을 보여줌)
    plt.scatter(I_exp_list, I_ai_list, alpha=0.8, marker='o', s=60, c='crimson', edgecolors='black', linewidth=0.8, 
                label=f'Topological Equation (Error: {mape_ai:.2f}%)', zorder=3)
    
    # 그래프 꾸미기
    plt.xlabel('Experimental Mean Excitation Energy, $I_{exp}$ (eV)', fontsize=15, fontweight='bold')
    plt.ylabel('Predicted Mean Excitation Energy, $I_{pred}$ (eV)', fontsize=15, fontweight='bold')
    plt.title('Performance of the Non-local Topological Equation', fontsize=16, pad=15)
    
    # 수식 텍스트 박스 삽입
    equation_text = r"$I_{pred} = I_{Bragg} \left( \rho + 0.766 \right)^{\frac{1}{16}}$"
    plt.text(0.05, 0.85, equation_text, transform=plt.gca().transAxes, fontsize=16,
             bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.5', alpha=0.9), zorder=4)

    plt.legend(fontsize=13, loc='lower right', frameon=True, shadow=True)
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.tight_layout()
    
    # 저장
    plt.savefig(PLOT_FILE, dpi=300, bbox_inches='tight')
    print(f"✅ 저널용 고해상도 그래프가 '{PLOT_FILE}'로 저장되었습니다.")

if __name__ == "__main__":
    main()