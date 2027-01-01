# Gaze Event Detection

**양안 시선 신호로 단속운동의 시작과 끝을 얼마나 정확하고 빠르게 찾을 수 있을까?** 먼저 공개 데이터의 원 연구를 재현한다. 그다음 같은 참가자 분할에서 속도 임계값, 랜덤 포레스트, 시간 합성곱 신경망을 비교한다. 마지막으로 잡음과 결측이 심할 때 언제 판정을 보류할지 검증한다.

현재 단계는 **원본 CSV와 연구 절차 대조**다. 아래 검산은 참가자 01의 이벤트 기록을 이용했다. 모델 성능과 전체 참가자의 재현 결과는 실험 후 기록한다.

## 1. 데이터와 연구 질문

[gaze-hci](https://github.com/facebookresearch/gaze-hci)는 16명이 각각 140회 수행한 시선 선택 과제다. 참가자가 십자에서 원으로 시선을 옮길 때 EyeLink 1000 Plus가 양안 좌표를 1,000 Hz로 기록했다. 원의 지름은 7가지, 시작점과 원의 각거리는 5° 또는 10°다. 원본은 [MIT 라이선스](https://github.com/facebookresearch/gaze-hci/blob/master/LICENSE)로 공개됐다. 실습에는 아래 파일을 원 출처에서 내려받는다.

| [원본 파일](https://github.com/facebookresearch/gaze-hci/tree/master/chi2019_data) | 역할 | 사용 시 주의점 |
|---|---|---|
| `trials.csv` | 참가자, 시행, 목표 크기·거리, 화면 좌표, 자극 시각 | `sacc_ampl`은 실험에서 설정한 거리다. 실제 눈이 움직인 크기는 좌표에서 계산한다. |
| `p01_gaze.csv` ~ `p16_gaze.csv` | 시각 `time`(ms), 왼눈 `xL,yL`, 오른눈 `xR,yR`(px) | 시간 간격과 누락을 확인하고 눈별로 속도를 구한다. |
| `p01_events.csv` ~ `p16_events.csv` | 눈별 주시, 단속운동, 깜박임 시작·종료 시각 | `eye=1`은 왼눈, `eye=2`는 오른눈이다. 겹치는 라벨을 보존한다. |

## 2. 원 연구 파이프라인 점검

[Schuetz et al. (2019) 원문](https://www.researchgate.net/publication/332741930_An_Explanation_of_Fitts%27_Law-like_Performance_in_Gaze-Based_Selection_Tasks_Using_a_Psychophysics_Approach)의 *Gaze Data Preprocessing*, *Selection Time*, 그림 3과 표 1을 기준으로 한다.

| 순서 | 논문에서 한 일 | 이 프로젝트에서 확인할 것 |
|---|---|---|
| 1. 시행 분리 | 십자 주시 후 원을 약 2초간 제시했다. | 참가자와 시행을 키로 `time_tar_on`부터 `time_tar_off`까지 자른다. 시행 사이를 잇는 속도 계산은 제외한다. |
| 2. 단속운동 검출 | 제조사 알고리즘의 속도 30°/s, 가속도 8,000°/s² 기준을 사용했다. 20~100ms 밖의 단속운동은 제외했다. | 먼저 제공된 이벤트를 사용한다. 좌표에서 다시 검출할 때는 px와 시각도 변환을 검증하고, 근사 검출의 오차를 따로 기록한다. |
| 3. 움직임 종료 시각 | 목표 출현부터 첫 세 번의 단속운동이 각각 끝날 때까지의 시간을 계산했다. | 눈별로 `end - time_tar_on`을 구한다. 경계를 걸치는 이벤트와 두 번째 움직임이 없는 시행 수를 기록한다. |
| 4. 목표 선택 시간 | 시선이 50ms 동안 계속 원 안에 들어온 첫 구간의 **시작 시각**을 사용했다. | 목표 중심, 반지름과 좌표 단위를 맞춘 뒤 연속 구간을 찾는다. 결측이 있으면 연속성을 끊고, 미도달 시행을 별도로 집계한다. |
| 5. 조건별 비교 | 크기 7개와 거리 2개에 따른 선택 시간과 단속운동 종료 시간을 비교했다. | 그림 3을 다시 그린다. 논문은 지름 0.5°와 5°에서 선택 시간 중앙값을 각각 738ms, 232ms로 보고했다. 눈 결합 방식과 제외 기준에 따른 차이를 확인한다. |

**핵심 구분**은 눈이 움직이기 시작한 시각, 움직임이 끝난 시각, 목표 안에 안정적으로 머문 시각이다. 첫 단속운동이 끝나도 시선이 목표를 벗어나면 추가 움직임이 필요할 수 있다. 세 값을 따로 계산해야 원 연구의 질문을 검증할 수 있다.

### 첫 검산 · 참가자 01

[trials.csv](https://raw.githubusercontent.com/facebookresearch/gaze-hci/master/chi2019_data/trials.csv)와 [p01_events.csv](https://raw.githubusercontent.com/facebookresearch/gaze-hci/master/chi2019_data/p01_events.csv)를 같은 폴더에 저장한다. 그 폴더에서 다음 Python 3 코드를 실행한다. 첫 검산에서는 목표 제시 구간 안에 완전히 포함되는 왼눈 이벤트만 센다.

```python
import csv


def read_rows(name):
    with open(name, newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


trials = [r for r in read_rows("trials.csv") if int(r["participant"]) == 1]
events = [
    e for e in read_rows("p01_events.csv")
    if e["eye"] == "1" and e["saccade"] == "1" and 20 <= int(e["duration"]) <= 100
]
results = {}
for trial in trials:
    onset = int(trial["time_tar_on"])
    offset = int(trial["time_tar_off"])
    results[int(trial["trial"])] = sorted(
        (int(e["start"]) - onset, int(e["end"]) - onset)
        for e in events if onset <= int(e["start"]) and int(e["end"]) <= offset
    )

print("trial 1 (start, end) ms:", results[1])
print("trials, >=1, >=2:", len(results),
      sum(len(v) >= 1 for v in results.values()),
      sum(len(v) >= 2 for v in results.values()))
```

예상 출력

```text
trial 1 (start, end) ms: [(160, 209), (364, 388)]
trials, >=1, >=2: 140 140 52
```

첫 시행에서 원이 나타난 시각은 5,170,641ms다. 첫 움직임까지 160ms, 첫 움직임의 지속 시간은 49ms다. **다음 작업은 [p01_gaze.csv](https://raw.githubusercontent.com/facebookresearch/gaze-hci/master/chi2019_data/p01_gaze.csv)에서 같은 시행을 그려 209ms와 388ms의 시선 위치를 원의 경계와 대조하는 것**이다. 50ms 기준으로 구한 선택 시간도 표시한다.

## 3. 모델링 계획

### 입력과 정답

- 입력은 과거와 현재의 좌표 변화량, 시간 간격, 속도, 결측 표시다. 절대 시각, 참가자 ID, 목표 위치, 이벤트 열은 모델 입력에서 제외한다.
- 주시와 단속운동을 구분하는 출력과 깜박임을 검출하는 출력을 둔다. 참가자 01의 왼눈 깜박임 157건은 모두 단속운동과 일부 겹쳤다. 라벨 공백은 해당 출력의 손실과 평가에서 제외한다.
- 원 연구의 20~100ms 조건은 그림 3을 재현할 때 적용한다. 모델 학습에서는 전체 이벤트를 먼저 보존하고 짧거나 긴 구간의 오류를 따로 분석한다.
- 원본 이벤트를 기준으로 한 점수는 장비 판정과의 일치도를 나타낸다. 수동 판독과의 일치도는 [IRF 자료](https://github.com/r-zemblys/irf/tree/master/etdata/lookAtPoint_EL)에서 공통 라벨과 단위를 확인한 뒤 별도로 평가한다.

### 모델 비교 순서

| 단계 | 모델 | 검증할 질문 |
|---|---|---|
| A | 속도 임계값 기반 I-VT | 속도만으로 얼마나 검출할 수 있는가? 단위가 px/s라면 검증 참가자에서 임계값을 정한다. |
| B | **랜덤 포레스트** | 최근 20·50·100ms의 속도, 가속도, 좌표 분산, 결측률을 넣으면 임계값 방식보다 경계 오류가 줄어드는가? |
| C | PyTorch 1D CNN | 같은 시간 범위에서 직접 학습한 특징이 수작업 특징보다 유리한가? |
| D | 인과적 TCN | 과거 신호만 사용하면서 긴 시간 맥락을 활용하면 검출 지연과 오탐을 함께 줄일 수 있는가? |

첫 머신러닝 모델은 **랜덤 포레스트**로 시작한다. 속도만 쓴 모델과 신호 품질 특징을 추가한 모델을 비교하면 어떤 정보가 도움이 되는지 확인하기 쉽다. 이후 같은 분할과 평가 규칙에서 신경망의 추가 효과를 측정한다.

### 공통 평가 규칙

1. 참가자 16명을 4개 그룹으로 나누고 한 그룹씩 최종 평가에 사용한다. 각 반복에서 나머지 12명 중 3명은 검증, 9명은 학습에 쓴다. 양안과 모든 시행은 같은 그룹에 둔다. 분할과 난수 시드를 저장한다.
2. 정규화는 학습 데이터에서만 추정한다. 임계값, 필터와 구간 길이는 검증 데이터로 선택한다. 실시간 비교에서는 미래 샘플을 섞는 필터를 쓰지 않는다.
3. 같은 종류의 예측과 기준 구간을 일대일로 짝짓는다. 첫 실험에서는 시간 구간의 교집합을 합집합으로 나눈 값이 0.5 이상인 쌍을 대상으로 총 겹침이 최대가 되도록 매칭한다. 이벤트별 정밀도·재현율·F1, 시작·종료 오차의 중앙값, 분당 오탐 수를 참가자별로 기록한다.
4. 참가자별 점수와 모델 간 차이를 함께 공개한다. 성능이 낮은 참가자의 원본 파형을 확인해 짧은 움직임, 깜박임, 누락 중 어떤 조건에서 오차가 커지는지 찾는다.

## 4. 후속 연구와 서비스 실험

- **신호처리** · 필터를 적용하기 전후의 최고 속도, 시작 시각, 검출 지연을 비교한다. 잡음이 줄어도 경계 오차가 커지면 필터 설정을 다시 검토한다.
- **양안 정보** · 같은 참가자에서 단안 입력과 양안 입력을 비교한다. 한쪽 눈의 좌표가 끊기는 구간에서 양안의 이점이 커지는지 확인한다.
- **강건성** · 평가 신호에 좌표 잡음과 20·50·100ms 연속 결측을 각각 추가한다. 원본 대비 F1 변화, 판정 보류율, 판정을 내린 구간의 오류율을 함께 기록한다.
- **실시간 추론** · FastAPI로 시선 구간을 받아 이벤트, 신뢰도, 품질 상태를 반환한다. Docker에서 CSV를 시간순으로 재생하고 95백분위 응답시간, 전체 검출 지연, 결측률 변화를 기록한다. GitHub Actions에서 시간 정렬과 참가자 분할을 검사한다.

## 5. References

### 이 데이터의 원 연구

1. Schuetz, I., Murdison, T. S., MacKenzie, K. J., & Zannoli, M. (2019). *An Explanation of Fitts' Law-like Performance in Gaze-Based Selection Tasks Using a Psychophysics Approach*. CHI 2019. [논문 DOI](https://doi.org/10.1145/3290605.3300765) · [데이터와 인용 정보](https://github.com/facebookresearch/gaze-hci). 이 프로젝트에서 먼저 재현할 분석은 그림 3의 목표 선택 시간과 단속운동 종료 시간이다.

### 다른 자료에서 검증된 이벤트 검출 방법

2. Zemblys, R., Niehorster, D. C., Komogortsev, O., & Holmqvist, K. (2018). *Using machine learning to detect events in eye-tracking data*. [논문](https://doi.org/10.3758/s13428-017-0860-3) · [정정문](https://doi.org/10.3758/s13428-018-1127-3) · [IRF 코드](https://github.com/r-zemblys/irf). 신호 특징과 품질 지표를 랜덤 포레스트에 넣는다. 원 연구의 세 번째 클래스는 단속운동 후 진동이다. 이벤트 후처리를 구현할 때는 2019년 정정문을 함께 확인한다.
3. Zemblys, R., Niehorster, D. C., & Holmqvist, K. (2019). *gazeNet: End-to-end eye-movement event detection with deep neural networks*. [논문](https://doi.org/10.3758/s13428-018-1133-5) · [코드와 Lund2013 준비법](https://github.com/r-zemblys/gazeNet). 수동 라벨 자료를 증강해 원시 신호에서 이벤트를 학습했다. 다른 장비에서의 일반화 검증을 참고한다.
4. Startsev, M., Agtzidis, I., & Dorr, M. (2019). *1D CNN with BLSTM for automated classification of fixations, saccades, and smooth pursuits*. [논문](https://doi.org/10.3758/s13428-018-1144-2). 1차원 합성곱과 양방향 순환망을 결합했다. 양방향 모델을 비교할 때는 미래 신호를 기다리는 시간까지 포함한다.
5. Elmadjian, C., Gonzales, C., Lima da Costa, R., & Morimoto, C. H. (2023). *Online eye-movement classification with temporal convolutional networks*. [논문](https://doi.org/10.3758/s13428-022-01978-2) · [PubMed](https://pubmed.ncbi.nlm.nih.gov/36220951/). GazeCom과 HMR에서 온라인 TCN을 비교했다. 실시간 검출의 지연과 정확도를 함께 평가하는 설계에 참고한다.

**검색 범위** · 2026-12-31 기준 웹 검색에서 `"facebookresearch/gaze-hci"`, `"gaze-hci" "Schuetz"`, `"Schuetz" "Murdison" "dataset" "gaze"`와 논문 제목을 검색했다. 공개 원문, 저자 저장소, PubMed 서지에서 자료 출처를 대조했다. 원 논문 외에 이 CSV를 직접 재사용한 연구는 확인한 범위에서 찾지 못했다. 위 방법론 논문은 모델 설계에 참고하며, 각 논문의 점수는 이 프로젝트의 성능 기준으로 사용하지 않는다.
