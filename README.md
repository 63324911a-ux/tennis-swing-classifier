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
| p4 | `python p4_demo.py --model models/E5.pt` | test 영상 + 모델 → `results/demo.mp4` | O |

### 학습 명령

```bash
python p3_train.py               # E0~E8 전체 (시드 3개씩, CPU 약 4분)
python p3_train.py --only E5     # 최종 모델만
```

### 데모 실행 방법

1. `data/sources.csv`의 URL에서 테스트 영상(`test_01_eala_mixed_L`)을 준비해 `data/videos/test_01_eala_mixed_L.mov`로 저장
2. `python p1_2_extract_keypoints.py` (이미 npz가 있으면 건너뜀)
3. `python p4_demo.py --model models/E5.pt --out results/demo.mp4`

화면에는 스켈레톤, 예측 라벨, 클래스별 확신도 막대가 보이고, 정답과 다르면 빨간 테두리와 `WRONG (true: ...)`가 표시됩니다.

### 재현 확인
GitHub에서 새로 받은 폴더에 Python 3.11 가상환경을 만들고 `pip install -r requirements.txt` → `python p2_segment_swings.py build` → `python p3_train.py`를 실행해,
`results/experiments.csv`의 E0~E8 수치가 이 README의 표와 소수점까지 같게 나오는 것을 확인했습니다 (CPU 약 4분).

## 3. 데이터

- 학습: 유튜브 연습 영상 11개를 화면 녹화 (출처: `data/sources.csv`)
- 테스트: 학습에 나오지 않은 선수(Alex Eala, 왼손잡이) 영상 1개
- 스윙 검출: 오른손목 속도 피크를 임팩트로 보고, 피크 앞뒤로 속도가 25% 아래로 떨어질 때까지를 한 스윙으로 자름
- 라벨: 검출된 스윙마다 캡처(`results/swing_sheets/`)를 보고 직접 지정. 장면 전환, 애매한 동작, 슬라이스, 서브 전 준비 동작은 `skip`. 영상 제목(출처)과 대조해 처음 라벨의 오류 16개를 수정함
- 왼손잡이(`_L`)는 좌우 반전해서 오른손잡이처럼 맞춤
- 후처리(과제 3): visibility 0.5 미만 결측 처리 → 선형 보간 → 중앙값 필터(5) → Savitzky-Golay(9, 2차)
- 입력 텐서: 스윙마다 32프레임으로 리샘플 → `(N, 32, 33, 3)`. 최종 모델은 상체 9개 관절만 써서 `(N, 32, 9, 3)`

| | forehand | backhand | serve | 영상 수 |
|---|---|---|---|---|
| train | 41 | 16 | 12 | 11 |
| test | 10 | 1 | 3 | 1 |

## 4. 결과 요약

검증은 **영상 단위 GroupKFold(5-fold)**, 시드 3개 평균 ± 표준편차입니다. 테스트는 14개 스윙뿐이라 참고용입니다.
**최종 모델은 E5입니다.** 변경은 목표로 한 문제(해당 클래스 재현율, 혼동 쌍)가 실제로 줄었을 때만 채택했고, 점수 차이가 시드 편차 안이면 더 단순한 쪽을 골랐습니다. E8(넓은 창)은 F1이 0.01 높지만 목표였던 FH↔BH 혼동이 그대로여서 채택하지 않았습니다. 테스트 점수는 모델 선택에 쓰지 않았습니다.

| 실험 | 바꾼 것 | val acc | val macro F1 | test acc | test macro F1 |
|---|---|---|---|---|---|
| E0 | 베이스라인 MLP, 원본 좌표 | 0.401 | 0.309 ± 0.023 | 0.762 | 0.455 ± 0.012 |
| E1 | + 위치/크기 정규화 | 0.411 | 0.315 ± 0.027 | 0.762 | 0.460 ± 0.007 |
| E2 | + 방향(카메라 각도) 정규화 | 0.449 | 0.353 ± 0.046 | 0.786 | 0.615 ± 0.113 |
| E3 | + 1D-CNN | 0.599 | 0.577 ± 0.027 | 0.762 | 0.674 ± 0.105 |
| E4 | + 상체 9관절만 | 0.609 | 0.571 ± 0.029 | 0.714 | 0.600 ± 0.000 |
| **E5** | + 클래스 가중치 | 0.628 | **0.603 ± 0.041** | 0.762 | 0.663 ± 0.047 |
| E6 | E5 + 증강 (하락 → E5로 복귀) | 0.623 | 0.586 ± 0.054 | 0.810 | 0.713 ± 0.054 |
| E7 | E5 + 속도 특징 (하락 → E5로 복귀) | 0.585 | 0.538 ± 0.004 | 0.762 | 0.688 ± 0.107 |
| E8 | E5 + 넓은 스윙 창 (FH↔BH 겨냥, 혼동 그대로 → 채택 안 함) | 0.643 | 0.613 ± 0.030 | 0.810 | 0.717 ± 0.061 |

- 그래프: `results/experiments_f1.png`, E5 vs E8 혼동 행렬 비교: `results/cm_val_E5_vs_E8.png`, 혼동 행렬: `results/cm_val_E*.png`, `results/cm_test_E*.png`
- 데모 예측 목록: `results/demo_predictions.csv`

### 알려진 한계
- 가장 많이 헷갈리는 쌍은 forehand ↔ backhand. 테스트에서는 왼손잡이 선수의 **정면 포핸드 2개를 백핸드로** 오분류함 (후면 포핸드 7개는 모두 정답)
- backhand 학습 데이터가 2명(Sinner, Zverev), 모두 후면 촬영뿐이라 정면·측면 backhand와 왼손잡이에 약함
- 클래스마다 영상 수가 적어(backhand 2개, serve 3개) 영상 단위 검증 점수의 분산이 큼

## 5. 하이퍼파라미터

| 항목 | 값 |
|---|---|
| 최적화 | AdamW, lr 1e-3, weight decay 1e-4 |
| 에폭 / 배치 | 150 / 32 |
| BaselineMLP | Flatten → 128 → 128 → 3, ReLU, Dropout 0.3 |
| CNN1D | Conv1d(k5, 64) → Conv1d(k5, 64) → MaxPool(2) → Conv1d(k3, 64) → 평균 풀링 → Dropout 0.3 → 3, BatchNorm |
| 증강 (E6에서만 시험) | 수직축 회전 ±30°, 크기 ±10%, 시간 이동 ±3프레임. 최종 모델에는 사용 안 함 (좌우 반전은 forehand↔backhand를 바꾸므로 시험하지 않음) |
