# CAMELYON16 실제 데이터 실험

## 2026년 11월 24일 관찰한 타일의 분할 점수와 다음 5× 영역 선택

CAMELYON16의 기존 개발 부분집합 35장(미세전이 9장, 음성 26장)과 43장(미세전이 11장, 음성 32장)에서
두 변경을 교차했다. 각 분할에 평가 병변이 15개씩 있다. 5× 영역 선택에는 이전의 미세전이 5장·거대전이
2장 구성으로 학습한 모델을, 20×에는 동일한 검출기와 분할기를 사용했다. 모든 가중치는 고정했다.
각 모델이 실제로 읽는 20× 타일 수는 슬라이드별 조직 타일 수의 10%에서 소수점을 버린 값이다.

- **검출 점수 결합.** 20× 타일마다 8 µm 격자 256픽셀 중 가장 높은 16개 종양 확률을 평균한 뒤
  로짓으로 변환했다. 이 값과 기존 타일 검출 로짓을 각각 정상 조직의 중앙값과 99백분위로 표준화한 뒤
  같은 비중으로 평균했다. 보정에는 학습용 정상 WSI 101장에서 두 검출 헤드의 학습 좌표와 겹치지 않는
  타일을 64개씩(총 6,464개) 사용했다. 병변 후보는 두 점수 체계에서 각각 같은 규칙으로 다시 추출했다.
- **다음 관찰 영역 선택.** 첫 회차의 균등 관찰과 후속 회차의 균등 탐색 좌표를 유지했다. 앞선 회차에서
  실제로 읽은 타일의 결합 점수가 정상 보정 자료의 99백분위(0.91536)를 넘으면 그 주변 384 µm 이내의
  타일을 다음 회차에 선택할 수 있다. 한 회차에서 균등 탐색을 제외한 자리의 최대 4분의 1을 재배정했다.
  보정값을 넘는 관찰이 없으면 기존 5× 영역 순위를 따른다. 한 번에 선택한 타일을 읽은 뒤 다음 회차를 결정한다.
- **대조군.** 기존 5× 직접 선택, 기존 정적 PMF, 관찰 결과를 반영하는 PMF, 앞서 읽은 점수를 관찰 좌표
  사이에 무작위로 재배치한 PMF, PMF의 미관찰 형태 예측을 제거하고 같은 피드백을 사용하는 5× 모델을
  비교했다. 다섯 관찰 경로에서 기존 검출기와 결합 검출기를 모두 평가했다. 35장과 43장의 경험적
  1 FP/WSI 지점과, 35장에서 정한 문턱을 43장에 그대로 적용한 결과를 각각 기록했다.
  [사전 계획](../runs/experiments/pmf_evidence_feedback_v1/protocol.json) ·
  [정상 타일 보정값과 좌표](../runs/experiments/pmf_evidence_feedback_v1/calibration.json)

각 칸의 검출 수는 해당 분할의 FROC 곡선에서 슬라이드당 오검출 1개를 허용한 값이다.
적응형 모델은 다음 관찰 위치를 정할 때 항상 검출기와 분할기의 결합 점수를 썼다.
표의 ‘최종 검출 점수’는 그렇게 관찰한 타일에서 병변 후보의 순위를 매길 때 사용한 값이다.

| 관찰 방법 | 최종 검출 점수 | 35장 FROC | 35장 검출 | 43장 FROC | 43장 검출 |
|---|---|---:|---:|---:|---:|
| 정적 PMF | 기존 검출기 | 0.767 | 10/15 | 0.789 | 11/15 |
| 정적 PMF | 분할 점수 결합 | 0.767 | 11/15 | 0.733 | 10/15 |
| 적응형 PMF | 기존 검출기 | 0.722 | 10/15 | 0.844 | 13/15 |
| 적응형 PMF | 분할 점수 결합 | 0.733 | 11/15 | 0.789 | 12/15 |
| 관찰 점수를 위치 간 재배치 | 기존 검출기 | 0.733 | 10/15 | 0.800 | 11/15 |
| PMF 형태 예측을 제거한 적응형 모델 | 기존 검출기 | 0.722 | 10/15 | 0.844 | 13/15 |

기존 검출 점수로 적응형과 정적 관찰의 FROC 차이는 35장에서 −0.044 (95% 대응 신뢰구간
−0.089~+0.012), 43장에서 +0.056 (−0.033~+0.176)이었다. 43장에서 새로 검출된 두 작은
병변(0.045, 0.026 mm²)은 각각 2회차에 병변 근처를 읽은 결과로 3회차에 같은 병변의 매칭 타일을
2개씩 더 읽었다. 35장 분할에서는 기존 정책이 마지막 회차에 7개 타일을 읽은 작은 병변(0.027 mm²)에
적응형 정책이 한 번도 도달하지 못했다. 그 병변은 정적 모델에서도 1 FP에서 검출되지 않았다.
같은 경로에서 분할 점수를 최종 점수에 결합하면 35장의 정적 모델은 병변 1개를 회복했고, 43장의
정적 모델은 작은 병변 1개를 잃었다. 35장에서 각 검출기의 문턱을 고정해 43장에 적용했을 때
적응형 모델은 기존 검출기와 결합 검출기 모두 13/15개를 검출했고 실제 오검출은 각각
슬라이드당 1.53개와 2.63개였다.
[모든 조건과 고정 문턱의 결과](../runs/experiments/pmf_evidence_feedback_v1/summary.csv) ·
[대응 신뢰구간](../runs/experiments/pmf_evidence_feedback_v1/paired.csv) ·
[획득·손실 병변 수](../runs/experiments/pmf_evidence_feedback_v1/paired_foci.csv) ·
[검출 비교 그림](../runs/experiments/pmf_evidence_feedback_v1/evidence_feedback_results.pdf) ·
[도달 또는 검출이 달라진 모든 병변의 H&E](../runs/experiments/pmf_evidence_feedback_v1/changed_foci.pdf)

적응형 PMF가 바꾼 20× 위치는 81,265개 중 8,758개(10.8%)였다. 주변 관찰로 선정한 10,624개 중
7,001개는 관찰을 촉발한 타일과 다른 5× 영역에 있었다. 양성 WSI의 평균 전체 슬라이드 Dice는
정적→적응형 순서로 35장에서 0.451→0.459, 43장에서 0.344→0.398이었다. 음성 WSI당 평균
오분할 면적도 각각 0.0179→0.0225 mm²와 0.0516→0.0634 mm²로 늘었다. PMF의 위치별
형태 예측을 제거한 적응형 대조군도 두 분할에서 같은 FROC와 병변 검출 수를 기록했다.
기존 직접 선택기와 정적 PMF 각각에 대해 이전 실행의 관찰 순서와 전체 8 µm 이진 마스크가
재현됐다. 원본 재실행의 기존 검출 로짓 최대 차이는 0.00182였고 기준 FROC는 일치했다.
4장을 적응형 단독으로 실행한 4,790회 타일 관찰에서 좌표, 앞선 관찰과의 연결, 두 점수와 마스크는
공동 실행과 모두 일치했다. H100의 단독 원본 실행 평균은 5.35초였다(모델 로딩 제외).
이번 평가는 기존 CAMELYON16 개발 자료에 한정했다.
[관찰 경로 변화](../runs/experiments/pmf_evidence_feedback_v1/actions.csv) ·
[원본 재현 점검](../runs/experiments/pmf_evidence_feedback_v1/verification.json) ·
[단독 실행 시간](../runs/experiments/pmf_evidence_feedback_v1/single_policy/timings.csv)

<details>
<summary>원본 WSI 실행과 실험 재현</summary>

단일 슬라이드 실행 결과에는 실제 관찰한 타일과 회차별 관찰의 근거가 된 앞선 타일, 두 연속 점수,
8 µm 이진 분할 마스크, 원본 좌표계의 병변 후보 위치와 점수가 들어 있다. `grid`는 전체 후보의
행·열 좌표이며, `union`은 실제로 읽어 점수와 마스크를 얻은 타일의 인덱스다.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
.venv_wsi/bin/python -m experiments.evidence_readout --device cuda:0
.venv_wsi/bin/python -m experiments.evidence_feedback freeze
.venv_wsi/bin/python -m experiments.report_evidence_feedback freeze-evaluator
.venv_wsi/bin/python -m experiments.evidence_feedback predict --device cuda:0
.venv_wsi/bin/python -m experiments.evidence_feedback seal
.venv_wsi/bin/python -m experiments.report_evidence_feedback score
.venv_wsi/bin/python -m experiments.evidence_feedback benchmark --device cuda:0
.venv_wsi/bin/python -m experiments.report_evidence_feedback report
.venv_wsi/bin/python -m experiments.evidence_feedback_examples
.venv_wsi/bin/python -m experiments.evidence_feedback raw --device cuda:0 --route adaptive \
    --image data/raw/camelyon16/images/tumor_040.tif --output runs/evidence_feedback_tumor_040.npz
```

</details>

## 7개 마스크를 사용한 병변별 5× 순위 학습과 PMF 위치 예측

2026년 11월 24일. CAMELYON16 학습 172장에서 두 구성을 정했다. 기존 구성은 미세전이 3장과
거대전이 4장, 미세전이를 늘린 구성은 각각 5장과 2장이다. 기관별로 거대전이 1장을 같은 기관의
미세전이 1장으로 교체했다. 공통인 양성 마스크 5장과 음성 슬라이드 101장으로 모든 조건의
20× 검출기와 ROI 분할기를 한 번 학습했다. 검출기에는 확인된 음성 슬라이드에서 오검출 점수가 높은
정상 타일 3,232개를 추가했다. 마스크 예산의 단위는 슬라이드 수다. 실제 주석 시간은 측정하지 않았다.

직접 선택기는 5× 특징으로 종양 위험도를 추정한다. 새 선택기는 병변 하나를 여러 5× 영역으로
표현하고, 그중 적어도 하나가 오검출 위험이 높은 정상 영역보다 앞서도록 기존 가중치를 갱신한다.
각 병변은 손실에 같은 비중으로 기여한다. 미세전이 슬라이드에서 제공한 학습 병변은 3개에서
11개로 늘었고, 거대전이 슬라이드를 포함한 전체 학습 병변은 44개에서 28개로 줄었다.
각 구성에서 직접 선택기, 병변별 순위 학습, 여기에 PMF 위치 예측을 추가한 조건을 비교한다.
PMF는 마스크 없이 학습한 공간 모델로 20× 위치의 768차원 특징을 예측하고, 공통 검출기가 이를
채점한다. 마지막 두 조건은 매 회차 5× 영역별 관찰 횟수와 균등 탐색 좌표가 동일하다.

6개 조건에 같은 10% 예산을 배정했다. 공동 실행에서는 같은 타일을 한 번만 인코딩한 후 각 조건이
선택한 타일만 평가한다. 단일 모델의 원본 WSI 실행은 아래 명령을 사용한다. NPZ에 실제로 읽은
타일 인덱스, 병변 점수와 원본 좌표, 타일별 8 µm 이진 마스크를 저장한다.

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv_wsi/bin/python -m experiments.focus_rank_single raw \
    --image data/raw/camelyon16/images/tumor_040.tif --arm enriched_focus_pmf \
    --output runs/focus_rank_tumor_040.npz --device cuda:0
```

CAMELYON16 개발 부분집합 35장과 43장은 이전 연구에서도 사용한 자료다. 외부 평가는 과거 두 외부
코호트와 슬라이드 MD5 및 공개 챌린지 그룹이 겹치지 않는 CAMELYON17 영상 22장으로 구성했다.
CAMELYON17 공식 학습 파티션에서 5개 기관의 미세전이 11장과 기관별로 수를 맞춘 음성 11장을
선정했다. 두 분포자의 병기 라벨이 일치하는 사례를 사용하고 양성 병변은 CAMELYON+ 다각형으로
평가한다. 공개 그룹 번호로 실제 환자의 신원을 확인할 수 없다. 미세전이 슬라이드 내 면적
0.10 mm² 이하인 병변을 작은 병변으로 정의했다. 이는 실험의 하위그룹 기준이다.
[사전 실험 계획](../runs/experiments/pmf_focus_rank_v1/protocol.json) ·
[두 주석 구성](../runs/experiments/pmf_focus_rank_v1/panels.json) ·
[외부 평가 목록](../runs/experiments/pmf_focus_rank_v1/external_cohort.csv)

외부 평가 22장에는 기준을 충족한 병변이 30개 있었고 이 중 11개가 0.10 mm² 이하였다. 각 방법은
후보 239,677개 중 같은 수의 20× 타일 23,955개를 실제로 읽었다. 도달은 읽은 타일의 중심이 병변
매칭 범위에 들어온 경우다. 검출 수는 FROC 곡선에서 슬라이드당 오검출 1개를 허용한 지점의 값이다.
Dice는 양성 11장 각각에서 전체 종양에 대해 구한 뒤 평균했다.

| 학습 마스크 구성 | 5× 영역 및 20× 타일 선택 방법 | 병변 FROC | 도달 | 작은 병변 도달 | 검출 (1 FP/WSI) | Dice |
|---|---|---:|---:|---:|---:|---:|
| 미세전이 3장·거대전이 4장 | 5× 직접 선택 | 0.450 | 24/30 | 5/11 | 12/30 | 0.4036 |
| 동일 | 병변별 순위 학습 | 0.456 | 24/30 | 5/11 | 12/30 | 0.4030 |
| 동일 | 병변별 순위 학습 + PMF 위치 예측 | 0.456 | 24/30 | 5/11 | 12/30 | 0.4030 |
| 미세전이 5장·거대전이 2장 | 5× 직접 선택 | 0.494 | 24/30 | 6/11 | 14/30 | 0.3990 |
| 동일 | 병변별 순위 학습 | 0.506 | 25/30 | 6/11 | 14/30 | 0.3988 |
| 동일 | 병변별 순위 학습 + PMF 위치 예측 | 0.506 | 25/30 | 6/11 | 14/30 | 0.3984 |

사전 지정한 미세전이 5장 구성에서 PMF 포함 모델과 직접 선택기의 FROC 차이는 +0.0111
(기관으로 층화한 공개 그룹 단위 대응 부트스트랩 10,000회, 95% 신뢰구간 0.0000~+0.0405)였다.
추가 도달한 병변은 1개였고 작은 병변 도달 수는 같았다. FROC의 차이는 슬라이드당 오검출을
4개와 8개까지 허용한 지점에서 각각 병변 1개를 더 검출하면서 생겼다. 영역 순위를 동일하게
두고 PMF 위치 예측만 추가한 비교에서는 여섯 FROC 지점의 민감도와 1 FP에서 검출한 병변의
신원이 모두 일치했다. 직접 선택기의 주석 구성을 미세전이 3장에서 5장으로 바꿨을 때 차이는
+0.0444 (95% 신뢰구간 −0.0490~+0.1377)였다.
[6개 조건의 지표](../runs/experiments/pmf_focus_rank_v1/summary.csv) ·
[대응 신뢰구간](../runs/experiments/pmf_focus_rank_v1/paired.csv) ·
[FROC 곡선 좌표](../runs/experiments/pmf_focus_rank_v1/froc_curves.csv) ·
[그림](../runs/experiments/pmf_focus_rank_v1/focus_rank_results.pdf)

외부에서 병변별 5× 순위 학습이 직접 선택기와 다르게 읽은 타일은 759개였다. 같은 영역별
관찰 횟수를 유지하면 타일을 최대 95개 바꿀 수 있었고, PMF 위치 예측이 실제로 바꾼 타일은
60개(0.25%)였다. 주 평가 후 병변별 결과를 확인했다. 도달하지 못한 5개는 모두 작은 병변이었고
각각 후보 격자에 2~8개 타일 중심이 있었다. 이 병변들의 5× 영역을 위험 점수로 선택한 횟수는
0회였다. 균등 탐색으로 3개 병변의 5× 영역 안에 진입했으나 병변과 매칭되는 타일은 읽지 못했다.
도달했으나 1 FP에서 검출하지 못한 11개 중 10개는
병변에 대응되는 검출 후보가 있었으나 점수가 낮았고, 1개는 최종 검출 후보가 없었다. 이 11개 중
10개가 미세전이 WSI 두 장에 집중됐다. 동일 관찰 좌표로 검출기만 바꾸는 실험과, 동일 검출기로
첫 20× 관찰 결과에 따라 인접 영역의 추가 관찰을 결정하는 실험이 각각 다른 원인을 검증한다.
[타일 선택 차이](../runs/experiments/pmf_focus_rank_v1/allocation.csv) ·
[외부 병변별 실패 분석](../runs/experiments/pmf_focus_rank_v1/external_focus_attribution.csv)

미세전이 5장을 사용했을 때 CAMELYON16 개발 35장에서 직접 선택기, 병변별 순위 학습, PMF 위치 예측의
FROC는 모두 0.767이었다. 개발 43장에서도 세 모델이 모두 0.789였다. 기존 3장 구성의 직접 선택기는
각각 0.733과 0.800이었다. 주석 구성을 바꾼 효과는 두 분할에서 방향이 달랐고, 추가된 미세전이
병변 8개 중 7개가 같은 슬라이드에서 나왔다. [개발 결과](../runs/experiments/pmf_focus_rank_v1/development_checked.csv)

개발 좌표를 조사해 보니 지역 순위대로 배정할 때 각 상위 5× 영역의 20× 후보가 거의 모두 선택됐다.
이 메커니즘을 더 직접 검증하기 위해 정답 점수 계산 전에 개발 전용 실험을 추가했다. 한 5× 영역을
최대 4회 읽도록 위험도 기반 선택을 제한하고, 각 회차의 균등 탐색은 허용했다. 이 조건에서 PMF는
위치 선택 대조군 대비 FROC를 0.544→0.589 및 0.444→0.633으로 높였다. 다만 관찰 제한을 둔 PMF의
작은 병변 도달 수는 5/9와 6/9였고, 원래 배분의 PMF는 8/9와 9/9였다.
[추가 실험 계획](../runs/experiments/pmf_focus_rank_v1/breadth_dev/protocol.json) ·
[개발 전용 비교](../runs/experiments/pmf_focus_rank_v1/breadth_dev/paired.csv)

이전에 시간 측정용으로 지정한 CAMELYON16 WSI 4장에서 새 마스크 구성의 세 방법을 개별 실행했다.
각 방법은 20× 타일 4,790개를 읽었고, 선택 순서, 검출 점수와 8 µm 이진 마스크가 공동 실행과 일치했다.
H100에서 슬라이드 읽기부터 출력 저장까지의 평균은 직접 선택기 5.29초, 병변별 순위 5.09초,
PMF 추가 5.21초였다. 모델 로딩은 제외했다. [슬라이드별 시간](../runs/experiments/pmf_focus_rank_v1/single_policy/timings.csv)

<details>
<summary>학습, 원본 추론, 평가를 재현하는 명령</summary>

저장소의 기존 CAMELYON16 특징, 원본 WSI, CTransPath 및 마스크 없는 PMF 가중치를 사용한다.
외부 원본은 `--storage`에 다운로드한 뒤 프로젝트의 `data/raw/camelyon17_micro/images`에서 접근한다.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
.venv_wsi/bin/python -m experiments.focus_rank_cohort prepare
.venv_wsi/bin/python -m experiments.focus_rank_cohort download --storage /ssd1/dongbeen/wsi-focus-rank-cam17
.venv_wsi/bin/python -m experiments.focus_rank_fit rankers
.venv_wsi/bin/python -m experiments.focus_rank_fit decoder --device cuda:0
.venv_wsi/bin/python -m experiments.focus_rank_fit seal
.venv_wsi/bin/python -m experiments.focus_rank_predict development --device cuda:0
.venv_wsi/bin/python -m experiments.focus_rank_predict external --device cuda:0
.venv_wsi/bin/python -m experiments.focus_rank_predict seal
.venv_wsi/bin/python -m experiments.focus_rank_score
.venv_wsi/bin/python -m experiments.focus_rank_breadth freeze
.venv_wsi/bin/python -m experiments.focus_rank_breadth predict --device cuda:0
.venv_wsi/bin/python -m experiments.focus_rank_breadth seal
.venv_wsi/bin/python -m experiments.focus_rank_breadth score
.venv_wsi/bin/python -m experiments.report_focus_rank
```

</details>

## 2026년 11월 24일 PMF가 놓친 미세전이와 5× 선택 순위

CAMELYON17 공식 테스트 영상 54장(미세전이 27장, 음성 27장)에서 이미 고정한 두 정책의 기록을 비교했다.
CAMELYON+ 주석으로 정의한 평가 병변은 50개였고 각 정책이 읽은 20× 타일은 62,686개였다.
도달은 관찰한 타일의 중심이 병변의 매칭 영역에 들어간 경우다. 종양 픽셀 관찰률은 전문가 윤곽 안의 8 µm
픽셀 중 실제로 읽은 면적을 뜻한다. 양성 슬라이드의 Dice는 슬라이드별로 평균한다.

| 지표 | PMF | 5× 직접 선택기 |
|---|---:|---:|
| 후보 격자에 포함된 평가 병변 | 50/50 | 50/50 |
| 관찰한 타일 중심이 도달한 병변 | 41/50 | 45/50 |
| 비최대 억제 후 검출 후보가 남은 병변 | 37/50 | 40/50 |
| 슬라이드당 오검출 1개에서 검출한 병변 | 26/50 | 30/50 |
| 병변 FROC | 0.547 | 0.580 |
| 50개 평가 병변의 종양 픽셀 관찰률 | 82.6% | 72.9% |
| 양성 슬라이드 평균 Dice | 0.390 | 0.396 |
| 음성 슬라이드당 평균 오검출 면적 | 0.230 mm² | 0.128 mm² |

면적 중앙값 0.113 mm²를 기준으로 나눈 탐색적 비교에서 작은 25개 병변에 도달한 수는
PMF 17개, 직접 선택기 22개였다. 큰 25개에서는 각각 24개와 23개였다. PMF가 놓친 9개 중 7개에는
관찰된 전문가 종양 픽셀이 없었고, 나머지 2개는 각각 1픽셀과 2픽셀만 읽었다. FROC 대응 차이 −0.033의
공개 챌린지 그룹 단위 95% 구간은 −0.102~+0.018이었다. 실제 환자 식별자는 확인할 수 없다.
[병변 크기별 결과](../runs/experiments/pmf_failure_20261124/test_focus_size.csv) ·
[병변별 픽셀 수](../runs/experiments/pmf_failure_20261124/test_focus_pixel_coverage.csv)

54장 전체에서 원래 영상의 5× 특징과 저장된 20× 관찰 점수로 두 정책의 타일 선택 순서를 모두 재현했다.
PMF가 놓친 9개 중 6개는 첫 균등 관찰이, 1개는 후속 공간 탐색이 같은 5× 영역의 다른 타일을 읽었다.
위험 점수에 배정된 예산으로 이들 9개 병변의 5× 영역을 선택한 경우는 PMF 0개, 직접 선택기 6개였다.
PMF는 후속 세 회차에서 관찰 결과를 반영해 위험 순위로 뽑는 37,692개 중 5,758개(15.3%)를 바꿨다.
각 회차의 실제 관찰 이력을 고정했을 때, 이들 9개 영역은 점수 갱신 전에도 선택 범위 밖에 있었다.
이 비교의 해석 범위는 두 정책이 실제로 관찰한 경로다.
[회차별 순위](../runs/experiments/pmf_failure_20261124/test_decision_ranks.csv) ·
[같은 5× 영역의 선택 경로](../runs/experiments/pmf_failure_20261124/test_decision_context.csv)

같은 오검출 허용량에서 직접 선택기만 검출한 5개 중 PMF는 2개에 도달하지 못했다.
2개는 양쪽 병변 점수가 같았으나 PMF의 경험적 검출 문턱이 높았다. 나머지 1개에서 PMF는
병변 타일 2개(최고 로짓 2.11), 직접 선택기는 16개(9.45)를 읽었다. PMF만 검출한 병변도 1개 있었다.
음성 27장의 공통 관찰 타일에서 나온 오검출 면적의 합은 양쪽 모두 2.637 mm²였고, 한쪽만 관찰한
타일의 합은 PMF 3.580 mm², 직접 선택기 0.811 mm²였다. 그림은 PMF가 근처를 읽고도 도달하지 못한
직접 선택기 단독 검출 사례와, 두 정책 간 음성 오검출 면적 차이가 가장 컸던 사례를 보여준다.
[같은 원본 H&E에서 관찰 위치 비교](../runs/experiments/pmf_failure_20261124/paired_error_examples.pdf) ·
[병변별 검출 기록](../runs/experiments/pmf_failure_20261124/test_lesion_trace.csv)

**CAMELYON16 개발 비교.** 학습과 분리된 기존 개발 부분집합 35장과 43장에 각 15개 평가 병변이 있었다.
고정된 인코더와 같은 타일 수에서 5× 초기 순위 두 종류, 관찰 후 갱신 유무, 검출기 세 종류를 교차했다.
기존 PMF의 관찰 후 갱신을 켠 경우와 끈 경우 모두 원래 검출기의 FROC는 35장에서 0.733, 43장에서 0.800이었다.
직접 선택기에 PMF의 기존 관찰 보정만 더하면 FROC 변화는 두 분할에서 0.000과 +0.022였다.
직접 선택기가 5× 영역마다 쓴 타일 수를 고정하면, 타일 위치를 이상적으로 배치해도
도달 가능한 병변 수의 상한은 14/15와 15/15이다. 현재 도달 수는 13/15와 15/15이다.
[개발 실험표](../runs/experiments/pmf_failure_20261124/development_summary.csv) ·
[영역별 관찰 예산을 고정한 병변별 상한](../runs/experiments/pmf_failure_20261124/development_parent_capacity.csv)

관찰 위치를 고정하고 오검출 정상 타일로 학습한 검출기를 적용하면 PMF의 FROC는
0.733→0.789, 0.800→0.867이었다. 대응 차이의 슬라이드 부트스트랩 95% 구간은
각각 −0.024~+0.146, +0.010~+0.141이었다. 직접 선택기도 0.722→0.778, 0.778→0.811로 개선됐다.
검출기 학습에 사용한 양성 타일 중 미세전이 슬라이드에서 나온 것은 3장의 47개였고,
거대전이 4장에서 2,614개가 나왔다. 두 병기 그룹에 양성 가중치를 절반씩 주면 PMF FROC는
0.778과 0.867이었다. 같은 타일을 재채점한 실험의 평가 대상은 병변 검출 점수다.
림프절 전이 연구에서 오검출 정상 영역을 학습에 사용한 선례도 있다.
[대응 구간](../runs/experiments/pmf_failure_20261124/development_paired.csv) ·
[학습 표본 수](../runs/experiments/pmf_failure_20261124/development_lock.json) ·
[Jarkman 등, 2022](https://www.mdpi.com/2072-6694/14/21/5424)

**후속 가설.** 5× 단계에서 독립적인 작은 병변마다 학습 기여를 맞추고, 같은 예산에서 적어도 하나의 유효한
20× 시야를 확보하도록 영역의 순위를 학습한다. 확인된 음성 조직을 대조로 쓰고 불완전 주석은 제외한다.
같은 인코더와 검출기로 직접 선택기, 개선한 5× 선택기, 개선한 선택기에 PMF의 영역 내 위치 예측을
추가한 경우를 비교한다. 관찰 면적, 병변별 첫 도달, 1 FP/WSI 민감도, FROC, 음성 오검출 면적을 함께 측정한다.
큰 병변과 작은 병변에 대한 효과를 별도로 보고한다. 개발 중 미세전이 사례를 확대할 때는 마스크 수 또는
주석 시간을 양쪽에 맞추고, 개선안 확정 후 새 외부 자료에서 검증한다. 이번 외부 결과는 기존 고정 모델의
사후 분석이며 개발 분할도 재사용했다. [실행 전 개발 비교 계획](../runs/experiments/pmf_failure_20261124/protocol.json)

```bash
.venv_wsi/bin/python -m experiments.cam17plus_paired_errors
CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv_wsi/bin/python -m experiments.pmf_selection_rank_audit replay --device cuda:0
.venv_wsi/bin/python -m experiments.pmf_selection_rank_audit summarize
.venv_wsi/bin/python -m experiments.pmf_prior_feedback_pilot fit
CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv_wsi/bin/python -m experiments.pmf_prior_feedback_pilot predict --device cuda:0
.venv_wsi/bin/python -m experiments.pmf_prior_feedback_pilot score
.venv_wsi/bin/python -m experiments.pmf_selection_rank_audit development-capacity
.venv_wsi/bin/python -m experiments.report_cam17plus_error_cases
```

## CAMELYON17 테스트 슬라이드에서 PMF와 5× 직접 선택기 비교

CAMELYON+의 네 범주 라벨과 다각형 주석으로 미세전이 27장과 음성 27장을 선정했다.
기존 모델 가중치와 판독기를 고정하고 두 정책이 슬라이드마다 같은 수의 20× 타일을 직접 읽도록 했다.
분석 단위인 공개 환자 번호는 챌린지에서 구성한 그룹이다. 연구 폴더에 코호트, 제외 사유,
가중치·예측 해시와 병변별 점수를 저장한다. 아래 명령으로 원본 영상 없이 주평가지표와 대응 구간을 재계산할 수 있다.

```bash
.venv_wsi/bin/python experiments/replay_cam17plus_froc.py runs/experiments/cam17plus_frozen_comparison_v1
```

저장소 루트에서 원본을 사용하는 실행 순서는 다음과 같다. `prepare`는 공식 CAMELYON17 체크섬 목록과
첫 연구의 코호트 및 학습 가중치를 사용한다. `predict`는 한 GPU에서 전체 코호트를 처리하며
`--shard`와 `--shards`로 여러 GPU에 나눌 수 있다.

```bash
.venv_wsi/bin/python -m experiments.cam17plus_cohort prepare
.venv_wsi/bin/python -m experiments.cam17plus_predict freeze
.venv_wsi/bin/python -m experiments.cam17plus_score freeze
.venv_wsi/bin/python -m experiments.cam17plus_cohort download
.venv_wsi/bin/python -m experiments.cam17plus_predict predict --device cuda:0
.venv_wsi/bin/python -m experiments.cam17plus_predict seal
.venv_wsi/bin/python -m experiments.cam17plus_score score
```

## 전체 조직 PMF와 CAMELYON17 외부 평가

기본 설정은 각 WSI의 5× 조직을 읽고 전체 20× 조직 후보 타일의 10%를 정수 내림해 관찰한다.
7개 학습 마스크를 사용한 모델은 원본 WSI에서 슬라이드 점수, 병변 후보 좌표와 실제 관찰 ROI의 분할을 함께 저장한다.
아래 명령은 저장소 루트와 이 저장소의 학습된 가중치를 사용한다.

```bash
.venv_wsi/bin/python -m experiments.whole_slide_inference \
    --image data/raw/camelyon16/images/tumor_040.tif \
    --output runs/tumor_040_joint.npz --policy refreshed --device cuda:0
```

NPZ의 `high_grid_rc`는 전체 후보 격자이며 `acquired`는 실제 관찰한 행의 인덱스다.
각 관찰 타일의 16×16 분할은 `np.unpackbits(result["tumor_8um_packed"], axis=1).reshape(-1, 16, 16)`로
복원한다. 타일 한 변은 128 µm, 분할 픽셀 한 변은 8 µm다. 미관찰 위치는 인덱스로 구별한다.

기본 검출기 `--detector hard`는 실제 관찰 임베딩을 오검출 정상 패치로 학습한 가중치로 재채점한다.
`acquired_detector_scores`는 `acquired` 순서의 로짓이고, `detection_indices`는 후보 격자에서
반경 256 µm의 비최대 억제를 통과한 타일 인덱스다. `detection_xy_level0`는 같은 순서의
원본 WSI 픽셀 중심 좌표 (x, y), `detection_scores`는 후보 로짓이다. `logit`은 CLAM 슬라이드 점수,
`top3_logit`은 기존 관찰 점수 상위 3개의 평균, `detector_top3_logit`은 재채점 후의 상위 3개 평균이다.

새 병변 최초 발견 정책은 다음 명령으로 실행한다. 희소 관찰 예산은 1%, 5%, 10% 중 하나이며
`full`은 100%다. 여러 예산의 비교는 각 예산에서 처음부터 탐색한다. 픽셀 분할은 기본
`--decoder original`로 실행되며, 개발 실험의 보정된 경계 학습 디코더는 `--decoder boundary-hard`로 지정한다.
같은 디코더의 고정 임계값 0.5 결과는 `--decoder boundary-hard-fixed`로 재현한다.
`--policy diverse`는 같은 회차 안에서 먼저 선택된 패치와 공간 간격을 두는 대조군이다.
추가 정책과 예산에서의 CLAM 점수는 기존에 학습한 슬라이드 헤드를 이용한다.

```bash
.venv_wsi/bin/python -m experiments.whole_slide_inference \
    --image data/raw/camelyon16/images/tumor_040.tif \
    --output runs/tumor_040_first_5.npz --policy first_lesion --budget-percent 5 --device cuda:0
```

최초 발견 보상과 대조군의 정의는 [실험 계획](../runs/experiments/first_lesion_v1/protocol.json)에 있다.
예산별 [병변 검출 결과](../runs/experiments/first_lesion_v1/detection_summary.csv)와
[분할 결과](../runs/experiments/first_lesion_v1/dense_summary.csv)는 각각 CAMELYON16 개발 부분집합에서 계산했다.

[CAMELYON16 사전 비교 계획](../runs/experiments/whole_grid_field_v1/protocol.json)과
[CAMELYON17 외부 계획](../runs/experiments/cam17_micro_field_v1/protocol.json)에 두 연구의 주 평가를 기록했다.
같은 마스크와 검출기를 사용한 직접 저배율 선택기와 형태 특징 손실 제거 대조군은
[추가 비교 계획](../runs/experiments/cam17_micro_field_v1/controls_protocol.json)에 정의했다.
원자료는 `data/raw/camelyon17_micro`에, 챌린지 그룹·기관별 첫 외부 코호트와 원본 MD5는
[코호트 목록](../runs/experiments/cam17_micro_field_v1/cohort.csv)에 있다.

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv_wsi/bin/python -m experiments.verify_whole_grid_benchmark development
CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv_wsi/bin/python -m experiments.verify_whole_grid_benchmark external
.venv_wsi/bin/python -m pytest -q
```

실험 시작: 2026-11-16. 고정 모델 설계는 [PMF-v0](../docs/pmf_design.md)를 따른다.
현재 실험은 실제 원본 WSI에서 추출한 공식 CTransPath 특징을 사용한다.

## 관찰 정책 정밀도와 분류 입력 비교 완료

2026년11월18일. BF16 불일치·FP32 불일치·공간Coverage와 실제 관찰 전용·예측 특징 포함 입력을
3개 시드로 비교해18회/900model-epoch를 완료했다. 기존 초기20%에 실제128개 패치를 추가하며,
최종 실제 고배율 관찰 비율은 개발 슬라이드 평균22.05%로 모든 조건이 같다.

FP32의 실제 관찰 전용/예측 특징 포함 AUROC는0.9601/0.9655,BF16은0.9580/0.9647이었다.
7개 사전 지정 대비의 대응95%구간은 모두0을 포함했다. 같은 개발44장을 재사용했으며,
공식 테스트와 모델·정책 학습용 마스크는 사용하지 않았다.
[전체 결과와 적용 범위](../docs/pmf_precision_acquisition_results_2026-11-18.md)를 기록했다.

전체83개 테스트와 logit792개의 오차0 재현을 확인했다. 기존 BF16·Coverage 대조군6개도
같은 설정으로 재학습해 이전 logit264개를 오차0으로 재현했으며 독립 확인 반복으로 중복 집계하지 않는다.
초기 점수 재현 준비 실패는 `precision_acquisition_preflight_score_shape`에 보존했고 학습 모델은0개다.
학습 실행기는 기존 결과의 덮어쓰기를 거부한다.

```bash
# 완료 결과 확인과 재현 검증
.venv_wsi/bin/python -m experiments.status --directory runs/experiments/precision_acquisition_v1
CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv_wsi/bin/python -m experiments.verify_precision_acquisition
# 분석과 그림은 생성 완료 상태다. 같은 출력에 분석을 중복 실행하지 않는다.
```

## 읽기 경로·진단 증거·추가 관찰 개선 실험: 완료

[종합 결과와 한계](../docs/pmf_improvement_summary_2026-11-17.md)에 비교83회/학습 모델95개를 기록했다.
전체77개 테스트, 원래 소스·체크포인트 보존과 개발 예측 재현을 확인했다.

|실험|구성|결과 보고서|
|---|---|---|
|`anchored_readout_v1`|2관찰 방식×5대조×5head시드,50회|[분리 읽기](../docs/pmf_anchored_readout_results_2026-11-17.md)|
|`evidence_decoder_v1`|5조건×3시드,decoder12개/head15개|[진단 증거](../docs/pmf_evidence_decoder_results_2026-11-17.md)|
|`acquisition_v1`|6정책×3head시드,18회|[추가 관찰](../docs/pmf_acquisition_results_2026-11-17.md)|

모델 학습과 정책에는 픽셀 마스크를 사용하지 않았다. 별도 마스크 프로브와 주석 탐색 곡선은
사후 분석이다. 공식 테스트는 사용하지 않았고, 개발44장은 반복 사용한 탐색 자료다.
추가 관찰은 기존 후보512개에서 실제 특징128개를 확인하는 캐시 기반 파일럿이다.
전체 미관찰WSI탐색·동적context갱신·온라인I/O시간·병변 누락 보장은 검증하지 않았다.

기존 `pmf/acquisition.py`는 원래 예산 관리 API를 유지한다. 새 정책은 `pmf/query_acquisition.py`다.
파일명 충돌을 수정하기 전18회는 `acquisition_v1_name_conflict_superseded`에 소스와 함께 보존·제외했다.
같은 고정 설정을 다시 실행해792개 logit이 정확히 재현됨을 확인했으며 독립 반복으로 중복 집계하지 않는다.

아래 실행기는 완료 디렉터리의 덮어쓰기를 거부한다. 현재 실험을 중복 실행하지 않는다.

```bash
# 완료 결과 검증. CUDA재현에 동일 deterministic CUBLAS설정이 필요하다.
CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv_wsi/bin/python -m experiments.verify_anchored_readout
CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv_wsi/bin/python -m experiments.verify_evidence_decoder
CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv_wsi/bin/python -m experiments.verify_acquisition
# 정적 과학 그림/보고서 재생성
.venv_wsi/bin/python -m experiments.report_anchored_readout
.venv_wsi/bin/python -m experiments.report_evidence_decoder
.venv_wsi/bin/python -m experiments.report_acquisition
```

## 분류 부진의 사후 진단: 완료

[원인 분석·개선 방향](../docs/pmf_classification_failure_analysis_2026-11-17.md)을 기록했다.
원래 모델은 고정하고 개발용 마스크를 별도 진단 프로브44개에만 사용했다. 이 결과는0%마스크
방법의 새 성능이 아니다. 공식 테스트는 사용하지 않는다.

- 60개 head의2,640개 원본 logit 재현,10,032개 질의 치환 진단.
- 실제50epoch의17,200개 슬라이드-epoch 조합과3개 종양 점유 임계값에서 표적 노출 확인.
- 실제/예측 특징의 프로브 전이, 적합 평균·분산 정합, 예측 특징 재적합을 분리.
- 원래 PMF 분류 손실은 공유context로 전달되지만 query decoder/mean_head에는 직접 전달되지 않음을 autograd로 확인.
- 개발 마스크의 정상1/종양2/배경·미확인0을 구분하고, 불완전 주석의 미주석 영역은 정상으로 취급하지 않았다.

산출물은 `runs/experiments/utility_diagnostics_v1/`에 있다. 순서대로 재현할 때는 각 모듈의 기존
결과 덮어쓰기 방지 조건을 확인하고 새 출력 위치로 복제한다. 현재 완료된 진단을 중복 실행하지 않는다.

```bash
# 분석 모듈 실행 명령. 현재 산출물과 각 모듈의 덮어쓰기 방지 조건을 먼저 확인한다.
.venv_wsi/bin/python -m experiments.diagnose_utility
.venv_wsi/bin/python -m experiments.diagnostic_masks
.venv_wsi/bin/python -m experiments.diagnostic_semantics
.venv_wsi/bin/python -m experiments.diagnostic_moment_alignment
.venv_wsi/bin/python -m experiments.diagnostic_sampling_exposure
.venv_wsi/bin/python -m experiments.diagnostic_sampling_sensitivity
.venv_wsi/bin/python -m experiments.diagnostic_gradient_routes
.venv_wsi/bin/python -m experiments.summarize_utility_diagnostics
.venv_wsi/bin/python -m experiments.report_utility_diagnostics
```

## 후속 분류 효용 비교: 완료

2026-11-17 KST. 특징 예측 MSE가 실제 암 분류의 개선으로 이어지는지 검사한다.
`experiments.utility`가 적합172장/개발 검증44장,20% 고배율 관찰,고정 미관찰 최대512개
질의,시드42/123/2026,산포·부모 차단 조건을 유지한다.

본실험54회와 수정된 평균 질의 대조6회를 완료했다. 본실험2,700epochs, 추가 대조300epochs,
전체60개 head의2,640개 개발 예측 재현을 검증했다. 최종64개 테스트를 통과했다.
[전체 결과·그림·한계](../docs/classification_utility_results_2026-11-17.md)에 기록했다.

- 9조건×2관찰 방식×3시드=54개 분류 head를 각각50epochs/2,150steps 학습한다.
- 조건: 관찰 특징만,추가 실제 질의 참조,기존PMF,고정 국소 기준,국소 추가 학습,
 국소 잔차,좌표 없는 전역 잔차,전역 잔차,고정PCA head.
- 예측기42개와 CTransPath는 고정한다. 동일128차원 projection/64차원 gated Attention
 분류기를 별도로 학습하며 시드별 초기 가중치·학습 순서·관찰과 질의를 맞춘다.
- 기존 특징 예측과 캐시의 개발 질의 결과1,848건을 대조한다. 실제 teacher 특징은
 예측기의 입력과 분리하며 분류 입력으로는 명시된 실제 질의 참조 조건만 사용한다.
- 실제 질의 참조는512개 고배율을 더 관찰하므로20% 예산 경쟁 조건이 아니다.
- 검증으로 epoch·임계값을 선택하지 않는다. 최종50epoch 체크포인트를 저장하고 평가한다.
- AUROC가 주 지표이며 AUPRC,고정0.5 F1/민감도/특이도,Micro/Macro 슬라이드 AUROC도 기록한다.
- FP32 sigmoid 반올림으로 확률이1이 되는 사례가 있어, 학습을 바꾸지 않고 원시logit 순위로
 모든 체크포인트를 재평가한다. 원래 결과는 보존하고 수치 검증 결과를 별도로 저장한다.
- 512개 질의에 대한 제한된 효용 검사다. 전체 미관찰WSI 복원·정밀 분할·FROC 평가가 아니다.
- 같은44장은 이미 설계에 사용된 개발 데이터다. 공식 테스트129장·병변 마스크는 사용하지 않는다.

```bash
# 실행 중인 controller를 중복 실행하지 않는다.
.venv_wsi/bin/python -m experiments.status --directory runs/experiments/classification_utility_v1
# 모두 완료된 뒤의 검증·수치 정밀도 대조·보고서/그림 생성
.venv_wsi/bin/python -m experiments.verify_utility
.venv_wsi/bin/python -m experiments.utility_ranking
.venv_wsi/bin/python -m experiments.report_utility
```

실행 전61개 테스트와 실제 적합 특징 forward/backward 검사를 통과했다. 수치 순위용
추가 테스트2개와 가변 질의 수 테스트1개도 통과했다. 계획·코드SHA256은
`runs/experiments/classification_utility_v1/plan.json`에 고정했다. 실제 분류 이력과
예측은 각 실행의 `metrics.jsonl`, `holdout_predictions.csv`에 저장한다.
원시logit 대조는 `ranking/` 아래 별도로 보존한다.

질의512개를 추가하면서 출처별 토큰 수의 비율도 바뀌므로, 정규화 고배율 공간의0벡터
(적합 평균)를 같은 개수로 추가하는 head6회도 별도로 학습한다. 기존54회 계획에 포함되지 않은
사후 대조이며, 수정 계획과 이력은 `auxiliary_null_v2/`에 보존한다. 최초 `auxiliary_null/`6회는
작은 학습2장에서 질의 수를512개로 고정한 불일치 때문에 제외·보존하고 다시 학습했다.
본실험54회는 가용 질의 개수를 사용하므로 변경하지 않았다. 수정 대조는 CPU6작업으로 실행한다.
원래 대비와 사후 평균 특징 대비는 결과에서 구분한다.

## PMF 개선 비교: 완료

기전 분석 후속으로 `experiments.refinement`를 실행한다. 기존 적합 172장/개발 검증
44장, 20% 고배율 관찰, 512개 미관찰 질의, 시드 42/123/2026을 유지했다.
산포 관찰과 부모 차단 조건에서 아래 다섯 모델을 각각 50 epochs 학습했다(총 30회).
고정 기준 평가 6회도 완료했고, 1,500 epochs·질의 파일 1,584개·체크포인트 재현 검증을 통과했다.
[전체 결과](../docs/pmf_refinement_results_2026-11-16.md)를 기록했다.

| 조건 | 새 학습 | 검증 목적 |
|---|---|---|
| `local_continue` | 기존 국소 모델 50 epochs 추가 학습 | 추가 최적화량 대조 |
| `local_residual` | 고정 국소 기준 + zero-init 국소 MLP 수정 | 국소 수정만으로 얻는 효과 |
| `global_residual_no_coords` | 고정 국소 기준 + 좌표 없는 문맥 수정 | 좌표 인코더 제거 대조 |
| `global_residual` | 고정 국소 기준 + 기존 PMF 문맥 수정 | 국소 보존 후 전역 수정 기여 |
| `pca_head` | 기존 PMF, 출력 공간을 적합 PCA 255차원으로 고정 | 학습된 출력 공간의 영향 |

고정 국소 기준 `frozen_base`는 별도의 학습 없이 6회 forward 평가한다. 산포 조건에서는
관찰된 같은 부모 고배율 이웃이 없으면 부모 MLP, 있으면 부모+이웃 MLP를 사용한다.
부모 차단에서는 부모 MLP만 사용한다. 기존 기전 실험의 같은 시드 체크포인트를 상속하며
상속된 모델 수·학습 시간·optimizer step도 결과에 포함한다. 새 학습은 AdamW 상태를
다시 시작하며, 모델별 파라미터 수와 FLOPs까지 일치시킨 비교는 아니다.

모든 새 모델은 동일한 학습 관찰·질의를 사용한다. 검증 성능을 보고 epoch를 선택하지
않으며 최종 50 epoch 체크포인트 저장 후 처음 검증한다. 44장은 이미 설계에 사용된
개발 데이터로, 이 비교를 독립 확인 실험으로 해석하지 않는다. PCA와 정규화 통계량은
적합 172장에서만 계산한다. 공식 테스트·병변 마스크·분류 라벨 손실은 사용하지 않는다.

```bash
# 이미 실행 중인 controller를 중복 실행하지 않는다.
.venv_wsi/bin/python -m experiments.status --directory runs/experiments/refinement_v1
# 전부 완료된 뒤 검증·정적 과학 그림 생성
.venv_wsi/bin/python -m experiments.verify_refinement
.venv_wsi/bin/python -m experiments.plot_refinement
# 사후 대비는 사전 지정 분석과 구분해 저장한다.
.venv_wsi/bin/python -m experiments.refinement_context_followup
.venv_wsi/bin/python -m experiments.report_refinement
```

계획·코드 SHA256은 `runs/experiments/refinement_v1/plan.json`, 실제 학습 이력은 각
실험의 `metrics.jsonl`에 저장한다. 구현은 `pmf/refinement.py`, 체크포인트 출처와
PCA는 `experiments/refinement_models.py`에 있다. 실행 전 52개 테스트를 통과했다.
모델 선택 기준은 기존 PMF 개선만이 아니라 강한 국소 추가 학습·국소 잔차와의 비교다.
특징 MSE는 종양 보존, 분할·FROC 또는 원시 WSI 처리 속도의 증거가 아니다.

## 데이터와 분할

- 공식 개발용 270장만 사용한다. 학습 216장(양성 89/음성 127), 검증 54장(양성 22/음성 32).
- 기관과 `negative/micro/macro` 계층을 유지한 slide-stratified 분할, seed 42다.
- 공개 메타데이터에 환자 ID가 없어 환자 독립성은 확인하지 못했다. 환자 단위 분할로 보고하지 않는다.
- 원본 MD5 기준 중복과 학습/검증/공식 테스트 ID 중첩을 검사했다.
- 공식 테스트 129장의 이미지는 특징 추출·사전학습·모델 선택에 사용하지 않는다.
- 분할 목록과 SHA256은 `data/splits/camelyon16_v1/protocol.json`에 고정했다.

## 영상과 특징

- OpenSlide Python 1.4.7 / OpenSlide binary 4.0.1.2를 전용 `.venv_wsi`에 설치했다.
- 프로젝트 외부의 timm은 변경하지 않고, 공식 배포 수정본 timm 0.5.4를 전용 환경에 설치했다.
- 공식 ConvStem/Swin 구현의 체크포인트를 `strict=True`로 로드하고 모든 key의 일치를 확인했다.
- 체크포인트 SHA256: `7c998680060c8743551a412583fac689db43cec07053b72dfec6dcd810113539`.
- 공식 코드 commit: `26c61940312dbb239351eff46fe08c884e9e5c3e`.
- 원본 픽셀 간격을 읽어 2.0/0.5 µm/pixel의 물리 시야를 사용한다.
- 256×256 추출 시야 전체를 224×224로 변환한다. ImageNet mean/std는 공식 추출 예시와 같다.
- 표적 고해상도 시야는 128×128 µm, 부모 저해상도 시야는 512×512 µm다.
- Thumbnail HSV 기반 조직 비율 0.10 이상 후보를 사용한다. 병변 마스크나 암 라벨은 후보 생성에 사용하지 않는다.
- 마스크 기반 ROI 선별 없이 개발용 모든 조직 후보를 인코딩하고, 저배율/고배율 특징을 FP16 HDF5로 저장한다.
- 계산은 BF16이다. 모든 비교 방법은 같은 특징 캐시를 사용한다.
- 정상/암 XML 정합 QA: `runs/experiments/quality_control/`.
- 개발용 270장 모두의 OpenSlide 물리 메타데이터 읽기를 검증했다.

전체 특징 추출은 학습용 target 및 Full-scan 비교를 위한 사전 계산이다.
캐시에서 10%를 고르는 실험만으로 원시 WSI 처리 시간이 90% 감소했다고 주장하지 않는다.

## 실행 단계

| 단계 | 데이터 | 내용 |
|---|---|---|
| 연동 검사 | 학습 8 / 검증 4 | 실제 특징, 사전학습 1 epoch + 분류 1 epoch, 체크포인트 저장 확인 |
| 파일럿 | 학습 40 / 검증 12 | 고해상도 10%, seed 42, None/MSE/NLL 3개 비교 |
| 본 실험 | 학습 216 / 검증 54 | 10%/20% × None/MSE/NLL × seed 42/123/2026 = 18회 |
| 참조 조건 | 같은 216/54 | 저배율 전용 0%, 전체 고배율 100% × 3 seeds = 6회 |

파일럿은 데이터 파이프라인과 학습 동작을 확인하기 위한 초기 결과다. 검증 양성이
5장뿐이므로 일반화 성능의 확정 근거로 사용하지 않는다. 연동 검사 4장의 점수도 성능
결과로 해석하지 않는다. 정밀 분할과 병변 FROC는 이번 분류·표현 실험에 포함하지 않는다.

## 학습과 비교의 의미

- `none`: 같은 PMF 문맥 Encoder/분류 Head, 특징 예측 손실 없이 분류.
- `mse`: 미관찰 특징의 MSE 사전학습, 분류 BCE + 0.1 MSE.
- `nll`: 대각 Gaussian NLL 사전학습, 분류 BCE + 0.1 NLL.
- 파일럿은 사전학습 최대 10 epochs / 분류 최대 20 epochs다.
- 본 실험은 사전학습 최대 50 epochs / 분류 최대 50 epochs다.
- 0%/100% 참조 조건은 `none`이다. 완전 관찰에서는 미관찰 특징 정답이 없다.
- AdamW, LR 3e-4, weight decay 1e-4, warm-up + cosine schedule, gradient accumulation 4, BF16.
- 사전학습은 검증 특징 손실, 분류는 검증 AUROC와 동점 시 BCE로 선택한다. Patience는 10이다.
- 의사 난수는 모델 초기화와 분리하여 동일 관찰 예산에서 비교 모델의 관찰 위치를 맞춘다.
- 고배율 관찰 수는 `floor(B * 모든 조직 후보 수)`다. 관찰과 미관찰 target의 중복을 검사한다.
- 질의는 미관찰 후보 중 최대 512개를 무작위로 뽑는다. 첫 실행은 scattered masking이며
  contiguous-block 실험은 아직 수행하지 않는다.
- 정규화 통계량은 해당 학습 split만 사용하고 검증 통계량은 포함하지 않는다.
- 분할 마스크 감독, 의사 마스크, 병변 마스크 기반 모델 선택은 사용하지 않는다.
- 예측 방법은 추가 자기지도 학습 epoch를 사용하므로 학습량·시간을 반드시 함께 보고한다.
  `none`과 엄밀히 연산량을 일치시킨 추가 대조군은 후속 검증 대상이다.
- `none`은 공식 CLAM 재현이 아니라 PMF 구조의 학습 목표 제거 대조군이다.

## 진행과 산출물

```bash
.venv_wsi/bin/python -m experiments.status
```

- `runs/experiments/status.json`: 전체 진행과 작업 PID.
- `runs/experiments/matrix_plan.json`: 고정된 실험 목록.
- `runs/experiments/validation_results.csv`: 완료된 검증 결과.
- `runs/experiments/<run>/metrics.jsonl`: epoch별 실제 학습·검증 지표.
- `runs/experiments/<run>/finetune_best.pt`: 검증 기준으로 선택한 모델.
- `runs/experiments/<run>/validation_observation_audit.json`: 실제 관찰 패치 수와 목록 fingerprint.
- `runs/experiments/environment.json`: 실행한 소프트웨어 버전.

파일럿 특징이 완성되면 GPU 3에서 3개 파일럿을 순서대로 실행한다. GPU 0~2에서는
270장 특징 추출이 계속된다. 파일럿이 정상 종료되고 전체 특징이 준비되면 본 실험
24개가 가용 슬롯 4개에서 자동으로 실행된다. 이 동작은 `experiments/controller.py`가 관리한다.

처음부터 재현할 때의 순서:

```bash
# 이미 고정된 split이 있으면 prepare를 다시 실행하지 않는다.
.venv_wsi/bin/python -m experiments.prepare
.venv_wsi/bin/python -m experiments.extract --device cuda:0
.venv_wsi/bin/python -m experiments.controller
```

현재 실행 중인 추출기·Controller를 중복 실행하지 않는다. 별도의 단일 실험은 다음처럼 실행할 수 있다.

```bash
.venv_wsi/bin/python -m experiments.train --scope pilot --variant nll --budget 0.1 --seed 42 --device cuda:3 --output runs/custom_pilot_nll
```

## 추가 실험: 사전학습과 보조 손실 분리

첫 파일럿 3회와 본 실험 24회는 모두 완료되었다. 20% 관찰의 MSE 조건에서 사전학습과
분류 단계 보조 손실의 효과를 분리하기 위해 다음 2×2 비교를 추가한다.
기존 내부 검증 결과를 보고 설계한 후속 분석이며 독립적인 확증 실험으로 해석하지 않는다.

| 조건 | MSE 사전학습 | 분류 단계 MSE 가중치 | 실행 |
|---|---|---|---|
| A: Baseline | 없음 | 0 | 기존 `full_none_b020_s*` 3회 재사용 |
| B: Pretrain only | 있음 | 0 | 추가 3회 |
| C: Joint only | 없음 | 0.1 | 추가 3회 |
| D: Pretrain + joint | 있음 | 0.1 | 기존 `full_mse_b020_s*` 3회 재사용 |

- 학습/검증 216/54장, 고해상도 관찰 20%, seeds 42/123/2026, 관찰 seed 20261116을 유지한다.
- B는 같은 시드 D의 `pretrain_best.pt`를 그대로 사용한다. 학습/검증 manifest SHA256,
  모델·관찰 설정, 사전학습 단계, 학습 전용 정규화 통계의 일치를 확인하고 strict load한다.
  선택된 사전학습 epoch는 seed 42/123에서 50, seed 2026에서 49다.
- B와 C 모두 분류 최대 50 epochs, patience 10, 기존 optimizer와 scheduler를 유지한다.
  B는 학습 중 미관찰 정답 특징을 읽지 않고 분류 손실만 적용한다. 검증 특징 손실은
  기록용이며 분류 체크포인트는 기존처럼 AUROC/BCE로만 선택한다.
- 실행된 분류 학습 시간과 재사용한 사전학습 비용을 분리한다. 사전학습을 재사용해도
  해당 방법의 전체 학습 비용에서 사전학습 비용을 제외하지 않는다.
- 공식 테스트 및 픽셀 마스크는 사용하지 않는다. Micro/Macro 평가는 각각 양성 11장 대
  정상 32장의 **슬라이드 분류**이며 병변 FROC가 아니다.
- 결과 집계 시 관찰 위치·예산의 완전 일치, 학습/검증 manifest, 저장 예측의 AUROC/AUPRC를
  재계산하여 확인한다. 시드별 대응 차이와 3개 시드의 평균·표본 표준편차를 보고한다.

실행기 `experiments/factorial.py`가 GPU 0~2의 슬롯 3개에서 6회 학습을 관리한다.
이미 생성된 계획이 있으면 중복 실행을 거부한다.

```bash
.venv_wsi/bin/python -m experiments.status --directory runs/experiments/factorial_b020
```

산출물은 `runs/experiments/factorial_b020/`에 저장한다.

- `plan.json`: 실행 전 고정한 설정, 기존 대조군과 실행 코드의 SHA256.
- `status.json`: 추가 실험 6회의 상태, PID, 명령.
- `B_pretrain_only_s*/`, `C_joint_only_s*/`: 체크포인트, 손실, 검증 예측, 관찰 감사 기록.
- `per_seed_results.csv`, `summary.csv`, `summary.json`: 완료 후 4조건·12회 결과와 대응 효과.

새 환경에서 이 후속 실험을 실행하거나, 완료 결과만 다시 집계할 때:

```bash
.venv_wsi/bin/python -m experiments.factorial --gpus 0 1 2
.venv_wsi/bin/python -m experiments.factorial --summarize-only
```

### 추가 실험 완료 결과

2026-11-16, 새 실행 6회 모두 완료되었고 실패는 0회다. 기존 대조군 6회를 포함해
4조건 × 3 seeds를 비교했다. 아래 값은 3개 시드의 평균 ± 표본 표준편차다.

| 조건 | 검증 AUROC | 검증 AUPRC | Micro 슬라이드 AUROC |
|---|---|---|---|
| A: 사전학습 없음, 분류만 | 0.9635 ± 0.0192 | 0.9653 ± 0.0165 | 0.9309 ± 0.0392 |
| B: 사전학습 후 분류만 | 0.9761 ± 0.0126 | 0.9729 ± 0.0103 | 0.9550 ± 0.0226 |
| C: 사전학습 없이 분류+예측 | 0.9742 ± 0.0145 | 0.9710 ± 0.0159 | 0.9503 ± 0.0271 |
| D: 사전학습 후 분류+예측 | 0.9678 ± 0.0220 | 0.9654 ± 0.0206 | 0.9366 ± 0.0430 |

B−A의 AUROC 차이는 seed 42/123/2026에서 각각 +0.0384/+0.0199/−0.0206이다.
B와 C 모두 기준 대비 평균이 높지만 모든 시드에서 개선되지는 않는다. 사전학습 후
보조 손실을 계속 적용한 D는 B보다 평균 AUROC가 0.0083 낮고, 3개 시드 중 2개에서 낮다.
따라서 사전학습과 보조 손실을 항상 함께 사용하는 설계를 기본값으로 확정할 근거는 부족하다.

B의 재사용 사전학습 비용은 시드당 평균 245.1초이며 분류 학습은 93.7초다.
C는 추가 사전학습 없이 분류·예측 학습에 평균 128.3초를 사용했다.
이는 각 실행의 실제 epoch 수와 당시 실행 조건이 반영된 학습 시간이다.
학습 연산량이 일치한 비교나 원시 WSI의 추론 속도 비교로 해석하지 않는다.

관찰 감사 기록과 저장 예측 지표 재계산, 동결한 코드·원본 대조군·체크포인트 SHA256,
새 실행의 총 138 epochs 손실 구성을 확인했다. 코드 검증은 30개 통과다.
공식 테스트와 픽셀 마스크는 사용하지 않았다. 같은 내부 검증으로 체크포인트를 선택하고
후속 실험을 설계했으므로, 이 결과만으로 통계적 우월성이나 외부 일반화를 주장하지 않는다.

결과와 검증 기록:

- [시드별 결과](../runs/experiments/factorial_b020/per_seed_results.csv)
- [4조건 집계](../runs/experiments/factorial_b020/summary.csv)
- [시드별 대응 효과와 한계](../runs/experiments/factorial_b020/summary.json)
- [검증 기록](../runs/experiments/factorial_b020/verification.json)

## 공간 예측 기전 실험: 산포 관찰과 부모 차단

[Grok 논의](../docs/grok_research_discussion_2026-11-16.md)에 따른 후속 실행이다.
기존 개발 학습 216장 안에서 기관·병변 크기로 층화해 적합 172장(양성 71),
기전 검증 44장(양성 18)으로 나눴다. 분할 seed는 20261116이고,
`data/splits/camelyon16_mechanism_v1/protocol.json`에 manifest SHA256을 고정했다.
기존 검증 54장과 공식 테스트 129장은 이번 실험에서 사용하지 않는다.
환자 독립성이 확인되지 않은 개발용 슬라이드 분할이다.

| 실험 | 관찰 규칙 | 비교 방법 | 실행 수 |
|---|---|---|---|
| E1 | 고배율 후보의 20%를 산포 관찰 | Parent MLP, Sibling MLP, Parent+Sibling MLP, 좌표 없는 문맥, PMF | 5 × 3 seeds = 15 |
| E2 | 부모별 후보 자식을 모두 관찰하거나 모두 미관찰 | Parent MLP, 좌표 없는 문맥, PMF | 3 × 3 seeds = 9 |

- 모델 seed는 42/123/2026, 관찰 seed는 20261116이다. 같은 프로토콜의 모든 모델과
  시드에서 실제 관찰 위치와 예측 질의를 동일하게 맞춘다.
- 전체 저배율은 두 프로토콜에서 모두 제공한다. 고배율 목표 특징은 손실로만 전달한다.
  부모별 이웃 풀링에도 실제 관찰된 고배율만 사용한다.
- E2는 후보 고배율 수 N에 대해 관찰 상한 floor(0.2N)을 지킨다. 부모별 실제 후보 수를
  세어 완전한 그룹만 관찰한다. 다음 그룹이 예산을 초과하면 종료하고 미사용 예산을 보고한다.
  부분 그룹으로 예산을 채우지 않고, 질의 부모의 관찰된 자식 수가 0인지 확인한다.
- 예측 전용 코드 `pmf/prediction.py`를 사용한다. 분류·분산·분할 헤드와 해당 손실이 없다.
  좌표 없는 문맥 모델은 좌표를 사용하는 PMF와 같은 구조·동일 초기 가중치를 사용하고,
  좌표 인코딩의 기여만 제거한다. 부모–자식 정렬은 유지한다.
- `context_no_xy`라는 실행명은 전체 `CoordinateEncoding`을 끄는 모듈 제거 실험이다.
  xy와 고정 MPP/FOV 인코딩을 함께 제거하고 low/high type embedding은 유지한다.
  같은 수의 파라미터를 등록하지만 이 모델에서는 좌표 모듈의 73,472개 파라미터가
  손실에 연결되지 않는다. 순수 xy만의 효과나 query-local 좌표와 전역 공간 문맥의
  효과를 완전히 분리한 실험으로 해석하지 않는다.
- Parent/Sibling 계열은 은닉 768차원의 MLP다. 파라미터 수는 Parent 1,773,312,
  Sibling 1,774,848, Parent+Sibling 2,364,672, 문맥 모델 4,633,344다.
  학습 스텝·질의·교사 접근을 맞추지만 모델 크기와 FLOPs가 같다는 주장은 하지 않는다.
- 모든 모델은 새로 초기화한다. 기존 PMF 사전학습 체크포인트와 216장 통계는 재사용하지 않는다.
  정규화 통계는 적합 172장만 사용해 새로 계산한다.
- 학습은 고정 50 epochs, 슬라이드당 최대 512개 미관찰 질의, AdamW LR 3e-4,
  weight decay 1e-4, gradient accumulation 4, clipping 1.0, warm-up/cosine이다.
- BF16 forward와 FP32 특징 손실을 사용한다. 6개 CPU 작업, 작업당 8 threads, CPU nice 10이다.
  적합 데이터만 사용한 수치·성능 검사에서 현재 혼잡한 GPU보다 CPU가 빨라 선택했다.
  기존 GPU 작업을 중단하거나 GPU에 추가 학습 작업을 올리지 않는다.
- 기전 검증 특징은 50 epoch의 최종 모델 저장 후에만 읽는다. 검증 기반 조기 종료나
  체크포인트 선택을 하지 않는다. 픽셀 마스크와 슬라이드 분류 손실을 사용하지 않는다.
- 주 지표는 정규화 특징의 슬라이드 평균 MSE다. 관찰된 같은 부모 이웃 0개/1개 이상을
  구분하고, 정규화 공간·원래 특징 공간의 코사인을 보조 지표로 기록한다.
- 각 슬라이드의 대조군−PMF 대응 오차를 3개 시드에 대해 평균한 뒤 슬라이드 10,000회
  재표본 구간을 계산한다. 양수는 PMF에 유리하다. 시드별 차이도 별도로 보고한다.
  구간은 이 분할·시드에 조건부인 기술적 구간이며 다중 비교 보정이나 환자 단위 CI가 아니다.
- 임의의 MSE 개선율을 합불 문턱으로 사용하지 않는다. 특징 오차 개선만으로 병변 보존,
  관찰 정책의 유용성, 장거리 공간 추론 또는 임상 가치를 주장하지 않는다.

검증 41개가 통과했으며 실제 적합 특징의 CPU/GPU forward/backward와 BF16 유한 손실·기울기를
별도로 확인했다. 진행 확인:

```bash
.venv_wsi/bin/python -m experiments.status --directory runs/experiments/mechanism_v1
```

산출물:

- `runs/experiments/mechanism_v1/plan.json`: 실행 전에 고정한 계획·코드 해시.
- `status.json`: 24회 작업 상태와 PID.
- `<protocol>_<arm>_s<seed>/final.pt`: 고정 50 epoch 체크포인트와 적합 전용 통계.
- 각 실행의 `metrics.jsonl`: 학습 손실만 기록한다.
- 각 실행의 `holdout_per_slide.csv`, `holdout_observation_audit.json`, `query_errors/*.npz`:
  최종 평가의 슬라이드·질의별 오차와 관찰/질의 목록의 fingerprint.
- 완료 후 `per_seed_results.csv`, `summary.csv`, `summary.json`: 집계와 대응 효과.

24회 모두 50 epochs를 완료했고 실패는 0회다. 부모 차단 MSE는 Parent 0.438773,
좌표 없는 문맥 0.442372, PMF 0.443030이며, 세 시드 모두 PMF가 두 대조군보다 높았다.
고정 코드·통계·1,200 epochs·1,056개 질의 오차 파일 확인과 8개 조합의 체크포인트 재현을
통과했다. [완료 결과와 제한](../docs/mechanism_results_2026-11-16.md)을 함께 확인한다.
