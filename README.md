# 테니스 스윙 분류 (forehand / backhand / serve)

MediaPipe 3D 키포인트로 테니스 스윙 한 번을 **forehand / backhand / serve** 중 하나로 분류합니다.
인공지능과 머신러닝 기말 프로젝트 · 20242241 주희영

## 1. 환경과 설치

- **Python 3.11** (mediapipe 0.10.21이 Python 3.12까지만 지원하므로 3.11 권장)
  - Mac: `brew install python@3.11` 또는 python.org에서 3.11 설치
- 코드의 경로는 모두 레포 기준 상대 경로(`data/...`, `models/...`)이므로 **레포 폴더 안에서 실행**합니다.

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. 재실행 순서 (p1_2 → p2 → p3 → p4)

레포에는 영상이 없고 **키포인트(`data/keypoints/*.npz`), 라벨(`data/labels.csv`), 데이터셋(`data/dataset.npz`)**이 들어 있습니다.
그래서 **3단계(학습)부터 바로 실행할 수 있습니다.**

| 단계 | 명령 | 입력 → 출력 | 영상 필요 |
|---|---|---|---|
| p1_2 | `python p1_2_extract_keypoints.py` | `data/videos/*.mov` → `data/keypoints/*.npz` | O |
| p2 | `python p2_segment_swings.py detect` | 키포인트 → `data/swings_detected.csv`, `data/labels.csv`(라벨 빈칸) | 캡처 이미지에만 |
| p2 | `python p2_segment_swings.py build` | `data/labels.csv` → `data/dataset.npz` | X |
| p3 | `python p3_train.py` | `data/dataset.npz` → `results/experiments.csv`, `results/cm_*.png`, `models/E*.pt` | X |
| p4 | `python p4_demo.py --model models/E8.pt` | test 영상 + 모델 → `results/demo.mp4` | O |

### 학습 명령

```bash
python p3_train.py               # E0~E9 전체 (시드 3개씩, CPU 약 5분)
python p3_train.py --only E8     # 최종 모델만
```

### 데모 실행 방법

1. `data/sources.csv`의 URL에서 테스트 영상(`test_01_eala_mixed_L`)을 준비해 `data/videos/test_01_eala_mixed_L.mov`로 저장
2. `python p1_2_extract_keypoints.py` (이미 npz가 있으면 건너뜀)
3. `python p4_demo.py --model models/E8.pt --out results/demo.mp4`

화면에는 스켈레톤, 예측 라벨, 클래스별 확신도 막대가 보이고, 정답과 다르면 빨간 테두리와 `WRONG (true: ...)`가 표시됩니다.

### 재현 확인
GitHub에서 새로 받은 폴더에 Python 3.11 가상환경을 만들고 `pip install -r requirements.txt` → `python p2_segment_swings.py build` → `python p3_train.py`를 실행해,
`results/experiments.csv`의 E0~E9 수치가 이 README의 표와 소수점까지 같게 나오는 것을 확인했습니다 (CPU 약 5분).

## 3. 데이터

- 학습: 유튜브 연습 영상 11개를 화면 녹화 (출처: `data/sources.csv`)
- 테스트: 학습에 나오지 않은 선수(Alex Eala, 왼손잡이) 영상 1개
- 스윙 검출: 오른손목 속도 피크를 임팩트로 보고, 피크 앞뒤로 속도가 25% 아래로 떨어질 때까지를 한 스윙으로 자름
- 라벨: 검출된 스윙마다 캡처(`results/swing_sheets/`)를 보고 직접 지정. 장면 전환, 애매한 동작, 슬라이스는 `skip`
- 왼손잡이(`_L`)는 좌우 반전해서 오른손잡이처럼 맞춤
- 후처리(과제 3): visibility 0.5 미만 결측 처리 → 선형 보간 → 중앙값 필터(5) → Savitzky-Golay(9, 2차)
- 입력 텐서: 스윙마다 32프레임으로 리샘플 → `(N, 32, 33, 3)`. 최종 모델은 상체 9개 관절과 속도를 써서 `(N, 32, 9, 6)`

| | forehand | backhand | serve | 영상 수 |
|---|---|---|---|---|
| train | 45 | 25 | 12 | 11 |
| test | 10 | 1 | 3 | 1 |

## 4. 결과 요약

검증은 **영상 단위 GroupKFold(5-fold)**, 시드 3개 평균 ± 표준편차입니다. 테스트는 14개 스윙뿐이라 참고용입니다.
**최종 모델은 E8입니다.** E9(넓은 창)는 FH↔BH 혼동을 줄였지만 serve가 나빠졌고 macro F1 차이(0.457 vs 0.460)가 시드 편차보다 작아 채택하지 않았습니다. 테스트 점수는 모델 선택에 쓰지 않았습니다.

| 실험 | 바꾼 것 | val acc | val macro F1 | test acc | test macro F1 |
|---|---|---|---|---|---|
| E0 | 베이스라인 MLP, 원본 좌표 | 0.382 | 0.286 ± 0.033 | 0.286 | 0.148 ± 0.000 |
| E1 | + 위치/크기 정규화 | 0.398 | 0.304 ± 0.009 | 0.238 | 0.128 ± 0.014 |
| E2 | + 방향(카메라 각도) 정규화 | 0.528 | 0.346 ± 0.023 | 0.500 | 0.459 ± 0.070 |
| E3 | + 1D-CNN | 0.443 | 0.339 ± 0.031 | 0.738 | 0.546 ± 0.064 |
| E4 | + 상체 9관절만 | 0.411 | 0.314 ± 0.044 | 0.810 | 0.744 ± 0.131 |
| E5 | + 클래스 가중치 | 0.419 | 0.375 ± 0.051 | 0.833 | 0.800 ± 0.091 |
| E6 | + 증강 (하락 → E5로 복귀) | 0.419 | 0.329 ± 0.056 | 0.738 | 0.678 ± 0.026 |
| E7 | E5 + 속도 특징 | 0.480 | 0.433 ± 0.090 | 0.476 | 0.468 ± 0.072 |
| **E8** | E7 + 증강 | 0.459 | **0.457 ± 0.037** | 0.500 | 0.504 ± 0.029 |
| E9 | E8 + 넓은 스윙 창 (FH↔BH 겨냥, 채택 안 함) | 0.504 | 0.460 ± 0.038 | 0.500 | 0.463 ± 0.066 |

- 그래프: `results/experiments_f1.png`, E8 vs E9 혼동 행렬 비교: `results/cm_val_E8_vs_E9.png`, 혼동 행렬: `results/cm_val_E*.png`, `results/cm_test_E*.png`
- 데모 예측 목록: `results/demo_predictions.csv`

### 알려진 한계
- 테스트에서 왼손잡이 선수의 **후면 포핸드가 백핸드로 자주 오분류**됨. 후면 촬영에서 MediaPipe의 좌/우 추정이 불안정한 것과 좌우 반전이 겹친 것으로 추정
- 클래스마다 영상 수가 적어(backhand 4개, serve 3개) 영상 단위 검증 점수의 분산이 큼

## 5. 하이퍼파라미터

| 항목 | 값 |
|---|---|
| 최적화 | AdamW, lr 1e-3, weight decay 1e-4 |
| 에폭 / 배치 | 150 / 32 |
| BaselineMLP | Flatten → 128 → 128 → 3, ReLU, Dropout 0.3 |
| CNN1D | Conv1d(k5, 64) → Conv1d(k5, 64) → MaxPool(2) → Conv1d(k3, 64) → 평균 풀링 → Dropout 0.3 → 3, BatchNorm |
| 증강 (E6, E8) | 수직축 회전 ±30°, 크기 ±10%, 시간 이동 ±3프레임 (좌우 반전은 forehand↔backhand를 바꾸므로 사용 안 함) |
