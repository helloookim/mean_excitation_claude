# 🚀 Geant4 우주 방사선 차폐 벤치마킹 마스터플랜 (Tier 1 타겟)

## 1. 지오메트리 및 물질 정의 (`DetectorConstruction.cc`)

단순한 두께 비교를 버리고, **동일 면적 밀도(Equal Areal Density, )** 기반의 실전 우주선 다중 레이어를 모사합니다.

* **대조군 1 (Baseline Metal):** * 물질: 우주선 표준 뼈대인 Aluminum 2219 합금.
* **대조군 2 (Baseline Composite):** * 물질: 상용 에폭시 기반 CFRP (탄소 섬유 65% + 상용 에폭시 수지 35%).
* **실험군 (Proposed Composite):** * 물질: AI 최적화 CFRP (탄소 섬유 65% + 발견된 AI 신소재 수지 35%).
* 핵심 로직: 복합재 혼합 시 Geant4의 기본 `AddMaterial`에 의존하지 않고, 질량비(, )를 바탕으로 도출한 전체 -value를 `SetMeanExcitationEnergy()`를 통해 강제 주입(Override)합니다.


* **제조 결함 모사 (공학적 디테일):** * 모든 CFRP 블록은 실제 오토클레이브 공정의 한계를 반영하여 이론적 밀도의 98%(기공률 2% 반영)로 세팅합니다.
* **인체 팬텀 (Phantom):** * 차폐재 블록 바로 뒤에 30cm 두께의 Water Box를 배치하여 실제 우주인의 인체를 모사합니다.

## 2. 물리 모델 세팅 (`PhysicsList.cc`)

우주 환경의 극한 입자 상호작용과 2차 입자(특히 중성자)를 완벽하게 추적하기 위한 최고 정밀도 물리 리스트를 가동합니다.

* **강입자 물리 (Hadronic Physics):** `QGSP_BIC_HP`
* 선택 이유: 양성자 및 중이온의 파쇄(Fragmentation) 현상과 2차 중성자의 생성 및 저에너지(HP, High Precision) 중성자 수송을 가장 정확하게 모사합니다.


* **전자기 물리 (EM Physics):** `G4EmStandardPhysics_option4`
* 선택 이유: 의료/우주 수준의 극정밀 EM 모델로, CFRP에서 발생하는 제동복사(Bremsstrahlung) X-ray를 정밀 추적합니다.



## 3. 우주선 선원 정의 (`PrimaryGeneratorAction.cc`)

단일 빔(Mono-energetic beam)의 한계를 벗어나, 실제 우주 공간의 입자 스펙트럼을 직접 쏟아붓습니다.

* **Source 1: 은하 우주선 양성자 (GCR Protons)**
* 에너지:  연속 스펙트럼.
* 구현: 태양 극소기(Solar Minimum) 기준의 GCR 양성자 플럭스 데이터를 CSV로 불러와 확률적으로 에너지를 샘플링하여 빔을 발사합니다.


* **Source 2: 치명적 중이온 (HZE Particles)**
* 입자: 철 이온 (Fe-56).
* 에너지: .
* 목적: 가벼운 원소 중심의 AI 신소재가 무거운 금속(Al) 대비 파쇄(Fragmentation) 부산물을 얼마나 덜 만들어내는지 증명합니다.



## 4. 데이터 추출 및 선량 평가 (`SteppingAction.cc` & `EventAction.cc`)

Bragg curve 도출을 넘어, 최종 목적지인 **유효 선량(Effective Dose)**을 시버트(Sv) 단위로 계산해 냅니다.

* **입자별 에너지 침착 스코어링 (Particle-ID Filtering):**
* Water Phantom 내부에 쌓이는 에너지(Energy Deposition)를 기록할 때, `Track->GetDefinition()`을 이용해 이것이 1차 양성자인지, 2차 중성자인지, 광자(X-ray)인지 분류하여 따로 저장합니다.


* **방사선 가중치 (Radiation Weighting Factor, ) 적용:**
* 단순 흡수 선량(Gy)이 아닌, ICRP 103 권고안에 따라 중성자의 에너지별 가중치(최대 20배)를 곱하여 유효 선량(Sv)으로 환산합니다.


* **최종 결과물 (논문의 Figure 4 & 5):**
* 각 물질별 (Al vs 상용 CFRP vs AI CFRP) 팬텀 내부의 깊이별 선량 분포 그래프.
* "AI 신소재 복합재가 동일 질량의 알루미늄 대비 전체 2차 중성자 유효 선량을 X% 감소시켰다"는 결정적 데이터 도출.

