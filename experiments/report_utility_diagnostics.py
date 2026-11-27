"""Scientific figures and a research decision report from verified diagnostics."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .diagnose_utility import OUTPUT
from .mechanism import ROOT


def case_values(within, moment, protocol, subset):
    group = within[within.protocol == protocol]
    actual = group[group.arm == "actual_teacher"].set_index("slide_id").auroc.sort_index()
    ids = actual.index if subset == "all" else group[(group.arm == "actual_teacher") & (group.lesion_class == "micro")].slide_id.sort_values()
    values = {"Actual high features": actual.loc[ids].to_numpy()}
    for probe, label in (("shared_teacher", "Predicted: teacher readout"), ("refitted_to_prediction", "Predicted: refitted readout")):
        f = group[(group.arm == "global_residual") & (group.probe == probe)].groupby("slide_id").auroc.mean()
        values[label] = f.loc[ids].to_numpy()
    aligned = moment[(moment.protocol == protocol) & (moment.arm == "global_residual")].groupby("slide_id").auroc.mean()
    values["Predicted: moment matching"] = aligned.loc[ids].to_numpy()
    return values


def figures():
    within = pd.read_csv(OUTPUT / "semantic_within_slide.csv")
    moment = pd.read_csv(OUTPUT / "moment_alignment_within.csv")
    rng = np.random.default_rng(20261117)
    labels = ("Actual high features", "Predicted: teacher readout", "Predicted: moment matching", "Predicted: refitted readout")
    colors = ("#111827", "#94a3b8", "#60a5fa", "#2563eb")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, subset, title in zip(axes, ("all", "micro"), ("10 eligible positive slides", "5 micro slides / 8 positive query tiles")):
        values = case_values(within, moment, "parent_blocked", subset)
        n = len(values[labels[0]])
        sample = rng.integers(0, n, size=(10000, n))
        for i, (label, color) in enumerate(zip(labels, colors)):
            x = values[label]
            boot = x[sample].mean(1)
            mean, low, high = x.mean(), np.quantile(boot, .025), np.quantile(boot, .975)
            ax.errorbar(i, mean, yerr=[[mean - low], [high - mean]], fmt="o", color=color, capsize=5)
        ax.set_xticks(range(4), labels, rotation=30, ha="right")
        ax.set_ylabel("Within-slide tumor-vs-normal linear-probe AUROC")
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Parent-blocked query diagnostics; fit-mask supervised probes; descriptive case-bootstrap95% intervals", fontsize=10)
    for suffix in ("png", "pdf"):
        fig.savefig(OUTPUT / ("semantic_readout_diagnosis." + suffix), dpi=180)
    plt.close(fig)

    exposure = json.loads((OUTPUT / "mse_training_exposure_summary.json").read_text())["counts"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for ax, protocol in zip(axes, ("scattered", "parent_blocked")):
        part = [r for r in exposure if r["protocol"] == protocol and r["lesion_class"] in ("micro", "macro")]
        for i, row in enumerate(part):
            value = 100 * row["known_tumor_share_of_all_query_exposures"]
            ax.barh(i, value, color="#2563eb" if row["lesion_class"] == "micro" else "#94a3b8")
            ax.text(value * 1.12, i, f"{value:.3f}% ({row['known_tumor_query_exposures']:,})", va="center", fontsize=9)
        ax.set_xscale("log")
        ax.set_xlim(.01, 10)
        ax.set_yticks(range(2), [r["lesion_class"] for r in part])
        ax.set_xlabel("Known tumor targets / all training targets (%)")
        ax.set_title(protocol.replace("_", " "))
        ax.grid(axis="x", alpha=.2)
    fig.suptitle("Exact historical50-epoch sampler; mask-positive diagnostic labels; unknown regions excluded from tumor counts", fontsize=10)
    for suffix in ("png", "pdf"):
        fig.savefig(OUTPUT / ("rare_tumor_training_exposure." + suffix), dpi=180)
    plt.close(fig)

    frame = pd.read_csv(OUTPUT / "intervention_metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    modes = ("own", "drop", "mean", "actual")
    for ax, protocol in zip(axes, ("scattered", "parent_blocked")):
        group = frame[(frame.protocol == protocol) & (frame.arm == "global_residual")].groupby("mode").auroc
        ax.errorbar(range(4), group.mean().loc[list(modes)], yerr=group.std().loc[list(modes)], fmt="o", color="#2563eb", capsize=5)
        ax.set_xticks(range(4), ["Predicted", "Remove queries", "Fit-mean zeros", "Actual queries"], rotation=25, ha="right")
        ax.set_ylabel("Slide AUROC; unchanged trained head")
        ax.set_title(protocol.replace("_", " "))
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Diagnostic query substitutions can be out of distribution; not validated new model performance", fontsize=10)
    for suffix in ("png", "pdf"):
        fig.savefig(OUTPUT / ("fixed_head_query_substitutions." + suffix), dpi=180)
    plt.close(fig)


def report():
    findings = json.loads((OUTPUT / "key_findings.json").read_text())
    verify = json.loads((OUTPUT / "verification.json").read_text())
    semantic = pd.read_csv(OUTPUT / "semantic_probe_results.csv")
    moment = pd.read_csv(OUTPUT / "moment_alignment_results.csv")
    coverage = pd.read_csv(OUTPUT / "tumor_observation_coverage.csv")
    train = pd.read_csv(OUTPUT / "training_gap.csv")
    head = pd.read_csv(OUTPUT / "intervention_metrics.csv")
    pair = json.loads((OUTPUT / "semantic_paired_effects.json").read_text())["effects"]
    lines = ["# PMF 암 분류 부진: 원인 진단과 후속 개선 방향", "", "2026-11-17. 같은 개발 데이터를 활용한 사후 진단이다.", "",
             "**결론:** 희소한 미세전이 표적과 진단 목표의 불일치, 실제·예측 특징의 읽기 방식 불일치,",
             "부분 관찰의 정보 부족과 분류기 일반화 불안정성이 함께 관여한 것으로 보인다.",
             "종양 정보가 전부 사라졌거나 모델이 질의를 전혀 읽지 않는다는 설명은 이번 결과와 맞지 않는다.", "",
             "원래 PMF·분류기 가중치는 바꾸지 않았다. 60개 head의2,640개 기존 예측을 재현하고,",
             "10,032개 고정 head 치환 결과, 과거50epoch 표적 노출, 마스크 기반44개 별도 선형 프로브를 분석했다.",
             "**마스크는 개발용 사후 분석과 별도 진단 프로브에만 사용했다. 아래 프로브 수치는 원래0% 마스크 방법의 성능이 아니다.**", "",
             "## 1. 분류가 어려운 대상과 복원 학습의 가중치가 다르다", "",
             "개발 검증의 거대전이9장은 모든 조건에서 정상26장 대비AUROC1.0이었다. 남은 순위 오류는 미세전이9장에 집중됐다.",
             "과거 실제50epoch 샘플러를 그대로 재생해 다음 표적 노출량을 계산했다. 고정된 분류 관찰 한 번의 수를50배 한 값이 아니다.",
             "아래 종양 표적은8µm근사 마스크에서 패치 면적의10%이상이 주석 종양인 보수적 기준이다.", "",
             "|관찰 조건|전체 복원 표적|확인된 미세전이 종양 표적|비중|확인된 거대전이 종양 표적|비중|",
             "|---|---:|---:|---:|---:|---:|"]
    for protocol, name in (("scattered", "산포"), ("parent_blocked", "부모 차단")):
        part = {r["lesion_class"]: r for r in findings["mse_sampling"] if r["protocol"] == protocol}
        a, b = part["micro"], part["macro"]
        lines.append(f"|{name}|{a['all_training_query_exposures']:,}|{a['known_tumor_query_exposures']:,}|{100*a['known_tumor_share_of_all_query_exposures']:.3f}%|{b['known_tumor_query_exposures']:,}|{100*b['known_tumor_share_of_all_query_exposures']:.3f}%|")
    sensitivity = json.loads((OUTPUT / "sampling_threshold_sensitivity.json").read_text())
    any_micro = [r for r in sensitivity["counts"] if r["lesion_class"] == "micro" and r["tumor_occupancy_threshold"] == 0]
    lines += ["", "이 보수적 기준에서 미세전이 종양 표적의 비중은0.1%에도 미치지 않는다.",
              f"주석 종양이 조금이라도 겹치는 기준으로 넓혀도 산포/부모 차단에서 각각{100*any_micro[0]['known_tumor_fraction']:.3f}%/{100*any_micro[1]['known_tumor_fraction']:.3f}%였다.",
              "1%점유 기준도 함께 기록해 특정 면적 임계값만 선택해 결론을 내리지 않았다.",
              "이때 전체768차원 특징의 평균 MSE를 줄여도",
              "미세전이 구별에 필요한 적은 신호가 충분히 보존된다고 보장할 수 없다. 불완전 주석 영역은 종양이 없다고 간주하지 않았다.", "",
              "제곱오차의 최적 예측은 조건부 평균 E[Z|관찰]이다. 보이지 않는 정상/종양 상태가 불확실하면 평균 특징이",
              "정상 쪽에 가까워질 수 있다. 분산이 작다는 사실만으로 표현 붕괴를 판정하거나 분산을 강제로 늘리는 것은 적절하지 않다.", "",
              "분류 감독의 전달 경로도 확인했다. PMF-v0는 실제 관찰에서 slide logit을 만든 뒤 질의를 복원하므로,",
              "분류 BCE만 역전파하면 공유context에는 gradient가 있으나 질의 전용decoder/mean_head에는 직접 gradient가 없다.",
              "이는 합성 입력으로 확인한 코드 그래프의 특성이다. 후속 효용 실험은 예측기를 완전히 동결했다.",
              "따라서 두 설정 모두 예측된 질의 출력을 진단 읽기 경로에 맞춰 직접 최적화한 실험은 아니다.",
              "[감독 경로 진단](../runs/experiments/utility_diagnostics_v1/classification_gradient_routes.json)을 저장했다.", "",
              "## 2. 정보 손실과 읽기 방식의 불일치가 모두 존재한다", "",
              "같은 부모의 고배율을 차단한 조건에서, 실제·예측 특징의 종양 구별력을 비교했다. 선형 프로브는 적합172장의",
              "같은 마스크 표적·표본 가중치로만 학습했다. 실제/예측 특징 모두 FP16저장 정밀도를 맞췄다.",
              "아래는 양성 슬라이드 내부 종양/보수적 정상 패치의 AUROC를 슬라이드별로 평균한 값이다.", "",
              "|특징과 진단용 읽기 방식|양성10장 내부 AUROC|미세전이5장 내부 AUROC|",
              "|---|---:|---:|"]
    teacher = semantic[(semantic.protocol == "parent_blocked") & (semantic.arm == "actual_teacher")].iloc[0]
    shared = semantic[(semantic.protocol == "parent_blocked") & (semantic.arm == "global_residual") & (semantic.probe == "shared_teacher")].mean(numeric_only=True)
    refit = semantic[(semantic.protocol == "parent_blocked") & (semantic.arm == "global_residual") & (semantic.probe == "refitted_to_prediction")].mean(numeric_only=True)
    aligned = moment[(moment.protocol == "parent_blocked") & (moment.arm == "global_residual")].mean(numeric_only=True)
    for name, row in (("실제 고배율 특징 + 실제 특징용 프로브", teacher),
                      ("예측 특징 + 실제 특징용 프로브", shared),
                      ("예측 특징 + 적합 평균/분산 정합 + 같은 판별 가중치", aligned),
                      ("예측 특징 + 예측 특징에 다시 적합한 프로브", refit)):
        lines.append(f"|{name}|{row['within_positive_slide_auroc_mean']:.4f}|{row['micro_within_slide_auroc']:.4f}|")
    lines += ["", "평균·분산 정합만으로 일부 격차가 줄고, 같은 표적에서 판별 가중치를 다시 학습하면 더 줄었다.",
              "예측 특징에는 읽어낼 수 있는 종양 정보가 남아 있지만, 실제 특징용 변환을 그대로 적용하기 어렵다는 근거다.",
              "반면 다시 적합해도 실제 특징과 차이가 남아, 읽기 방식의 변경만으로 모든 미세 정보를 회복했다고 볼 수 없다.",
              "원래 WSI분류 head는 예측 특징도 함께 학습했다. 이 프로브 전이 격차를 그 head의 실패 원인으로 직접 단정할 수는 없다.",
              "실제/예측 특징이 projection을 공유하는 설계와 약한 슬라이드 감독의 제약을 따로 검증할 근거로 해석한다.",
              "이 진단에서 예측 특징의 질의 간 분산은 실제 특징의 약47%였다. 이를 전체 표현 붕괴로 해석하지 않는다.", "",
              "**표본 제한:** 내부 비교가 가능한 완전 주석 양성10장 중 미세전이는5장, 양성 질의는8개뿐이다.",
              "패치 수를 독립 환자 수처럼 취급하지 않는다. 아래 구간도 같은 개발 사례에 조건부인 탐색적 구간이다.", "",
              "|양성10장 내부 비교|평균 AUROC 차이|사례 bootstrap95%구간|",
              "|---|---:|---|"]
    for effect in pair:
        if effect["protocol"] == "parent_blocked" and effect["subset"] == "all":
            low, high = effect["case_bootstrap_95_interval"]
            lines.append(f"|{effect['candidate']} − {effect['control']}|{effect['mean_auroc_difference']:+.4f}|[{low:+.4f}, {high:+.4f}]|")
    lines += ["", "전체 슬라이드를 섞은 패치 AUROC는 슬라이드 자체의 단서를 활용해 높아질 수 있다.",
              "실제로 일부 예측 특징의 통합 패치 AUROC가 실제 특징보다 높았지만, 같은 양성 슬라이드 내부 비교에서는 더 낮았다.",
              "따라서 통합 패치 점수만으로 미세 병변 보존이 개선됐다고 판단하지 않는다.", "",
              "## 3. 질의를 읽지만, 실제 관찰과 같은 추가 증거는 아니다", "",
              "전역 잔차 head의 질의 Attention질량은 부모 차단에서 약21.9%였다. 전체 질의 토큰 비중은약19.1%였다.",
              "질의가 입력되지 않는 구현 오류나 완전 무시로 설명하기 어렵다. 다만 Attention이 진단 기여도를 뜻하지는 않는다.", "",
              "|관찰 조건|자기 예측 특징|질의 제거|평균 특징 치환|실제 특징 치환|",
              "|---|---:|---:|---:|---:|"]
    for protocol, name in (("scattered", "산포"), ("parent_blocked", "부모 차단")):
        group = head[(head.protocol == protocol) & (head.arm == "global_residual")].groupby("mode").auroc.mean()
        lines.append(f"|{name}|{group['own']:.4f}|{group['drop']:.4f}|{group['mean']:.4f}|{group['actual']:.4f}|")
    lines += ["", "고정 head 치환은 분포 밖 입력일 수 있어 인과 효과나 개선 모델 성능으로 보고하지 않는다.",
              "부모 차단의 실제 질의로 학습한 별도 참조 head는AUROC0.9758이었고, 그 head의 질의를 전역 예측 특징으로",
              "치환하면0.9462였다. 원본 연구에서 실제 질의 참조는 추가512개 고배율을 관찰하므로 더 큰 예산의 조건이다.", "",
              "## 4. 작은 병변의 관찰 부족과 평가·일반화의 제약", "",
              "|부모 차단의 미세전이9장|사례/표적 수|",
              "|---|---:|",
              "|실제20%관찰에 주석 종양 타일이 없는 슬라이드|3/9|",
              "|추가 질의에도 주석 종양 타일이 없는 슬라이드|3/9|",
              "|22,528개 전체 질의 중 보수적으로 종양으로 분류한 미세전이 타일|8|", "",
              "tumor_002는 현재 고정 관찰과 질의 모두에서 주석 종양 타일을 보지 못했다. 이는 해당 고정 관찰에 대한 분석이며",
              "병변 단위 검출률이 아니다. 저배율 정보가 남아 있어 모든 예측이 원리적으로 불가능하다고 단정하지 않는다.",
              "8µm마스크 진단에서 미세전이 주석 면적은 조직 후보에 모두 포함됐다. 현재 자료에서 tissue filtering을 주원인으로",
              "지목할 근거는 없다. 일부 마스크의 padding은 level0좌표를 유지해 잘라 정합했다.", "",
              f"60개 분류기의 적합AUROC는 모두1.0, 적합 BCE중앙값은{train.fit_bce.median():.6f}, 검증 BCE중앙값은{train.holdout_bce.median():.4f}였다.",
              "이는 일반화·확률 보정 문제를 시사하지만, 저장된 최종 체크포인트만으로 최적 조기 종료 epoch를 알 수는 없다.",
              "현재3개 시드는 예측기와 head시드가 함께 바뀐다. 고정 예측기에서 head시드만 바꾸는 대조가 필요하다.",
              "분류 head는 출처를 구분하지만 명시적 이웃 관계를 집계하지 않는다. 질의 순서에 불변이므로, 위치 정합과 경계의",
              "기여는 분류AUROC만으로 충분히 검증되지 않는다. 예측 특징에 암묵적으로 담긴 좌표 정보까지 없다는 뜻은 아니다.", "",
              "## 5. 후속 개선의 우선순위", "",
              "### 1순위: 실제 관찰과 예측 특징의 읽기 경로를 분리", "",
              "현재 고배율 projection은 실제 관찰과 예측 특징이 공유한다. 먼저 예측 특징용 정규화·projection을 분리하고,",
              "관찰만 쓰는 기준의 logit을 별도 경로로 유지한다. 질의 쪽은 초기 출력0인 수정량을 더하도록 한다.",
              "초기 기준 보존은 학습 이후 성능 보장이 아니다. gate와 수정 head를 동시에0으로 초기화해 gradient를 막는 설계는 피한다.",
              "동일 파라미터 수의 관찰 전용 Adapter, 강한 국소 예측기, 개수가 맞는 평균 질의를 함께 비교한다.",
              "기존 캐시로 가능한 저비용 검증이다.172장 내부 분할에서만 정규화·정규화 강도·epoch를 정하고,",
              "같은 예측기를 고정한5개 head시드로 읽기 경로의 안정성을 먼저 확인한다.", "",
              "### 2순위: 복원 목표를 진단 증거의 분포·순위 보존으로 확장", "",
              "전체768차원 MSE와 별도로, 실제 고배율 teacher의 종양/정상 증거 분포와 고위험 표적의 순위를 예측하게 한다.",
              "예측된 질의에서 진단 손실이 decoder로 도달하는지 gradient 경로를 확인한다. 슬라이드 라벨만 모든 질의에",
              "복제하면 위치 구별 없이 모든 영역을 양성으로 표시할 수 있으므로, 위치별 teacher증거와 정상 영역 제약을 함께 둔다.",
              "정상 표적을 유지하면서 teacher위험·불일치가 높은 표적을 학습 중 더 자주 관찰하는 대조를 둔다.",
              "단순한 분산 확대나 예측 최대값을 암 증거로 쓰면 잘못된 양성 신호를 키울 수 있다.",
              "0%마스크에서는 slide-label 기반 teacher와 그 오차를 명시한다.5%·10%마스크 teacher를 쓸 때는 같은 주석 예산의",
              "경쟁 모델과 비교한다. 이번 마스크 지도 진단 프로브를0%방법의 구성요소나 성능으로 재사용해 보고하면 안 된다.",
              "이전216/54실험의 단순MSE 보조 손실도 일관되게 유리하지 않았으므로, 분류 손실을 더하는 것만으로 해결을 가정하지 않는다.", "",
              "### 3순위: 예측으로 다음 실제 고배율 관찰을 결정", "",
              "미관찰 영역의 확정 특징을 생성하는 목표에서, 진단에 중요한 불확실성을 추정하고 실제로 읽을 위치를 결정하는 목표로 확장한다.",
              "단위 비용당 예상 진단 누락 위험 감소를 비교하고 공간 탐색을 유지한다. Random/Uniform/Risk-only/Uncertainty-only와",
              "같은 인코더·같은 실제I/O예산으로 비교한다. 미관찰 영역은 확정 정상으로 처리하지 않는다.",
              "위험 보정은 독립 calibration자료와 적절한 순차 의사결정 가정이 필요하다. 재사용한44장이나 불완전 주석만으로",
              "모든 슬라이드의 병변 누락을 보장할 수 없다.", "",
              "### 공간 입력 개선은 위 검증과 분리", "",
              "CTransPath의 pooling 이전 저배율 공간 token을 보존하고, 질의가 부모 내부의 정렬된 특징을 직접 읽는 경로를 비교할 수 있다.",
              "이는 새 특징 추출과 저장·I/O비용이 필요하다. 같은 파라미터·같은 주석의 pooled-parent 기준과 비교하고,",
              "전체 분류보다 미세 병변의 위치 구별과 실제 관찰 이후 경계 복원으로 검증하는 편이 설계 목적과 맞다.", "",
              "## 6. 선행 연구와 겹치는 부분", "",
              "- [I-JEPA](https://arxiv.org/abs/2301.08243)는 의미 있는 큰 표적 블록과 공간적으로 분산된 문맥의 설계를 강조한다. 단순고정 패치 임베딩 MSE와 동일한 목표로 취급하지 않는다.",
              "- [MaskHIT](https://arxiv.org/abs/2304.07434)는 이미 조직 특징의 마스킹 복원 학습을 다룬다. 마스킹 자체가 새 기여는 아니다.",
              "- [MFE-MIL](https://arxiv.org/abs/2610.10225)은2026년10월 프리프린트로, Adapter·마스킹 복원·MIL 분류의 공동 학습을 제안한다. 단순Adapter 결합만으로 신규성을 주장하기 어렵다.",
              "- [DTFD-MIL](https://arxiv.org/abs/2203.12081)은 instance확률과 특징 증류를 활용한다. 진단 증류 자체도 기존 기여와 비교해야 한다.",
              "- [EAGLE](https://www.nature.com/articles/s41467-026-74918-9)은 적은 영역을 선택해 처리하는 효율적 분석을 제시한다. 실제 기여는 희소 병변의 누락·비용 상충이 개선되는지에 둔다.",
              "- [Conformal Risk Control](https://arxiv.org/abs/2208.02814)은 단조 손실의 기대 위험 제어를 다룬다. 이를 순차 WSI관찰에 적용하려면 별도의 위험 정의·교정 설계가 필요하다.", "",
              "이 방향들은 연구 후보이며 신규성이나 성능 향상이 입증된 방법은 아니다. 현 단계에서는 읽기 방식의 저비용 검증을 먼저",
              "수행하고, 그 뒤 진단 증거 목표와 실제 관찰 정책을 분리해 평가하는 순서가 타당하다.", "",
              "## 검증과 재현", "",
              f"- 진단 단위 테스트3개, 원본 head재현{verify['head_replays']:,}개, 고정 head치환{verify['head_intervention_rows']:,}개.",
              "- 실제50epoch의 표적 선택17,200개 슬라이드-epoch 조합을 확인했다.",
              "- 마스크 정합은 축척을 강제 변환하지 않고 level0위치를 유지했다. 정상1/종양2/배경·미확인0을 구분했다.",
              "- 불완전 주석 양성 슬라이드의 미주석 영역은 정상 학습 표적으로 쓰지 않았다.",
              "- 양성 슬라이드의 정상 마스크는 자동 생성된 조직 구획을 포함해 오차가 남을 수 있다. 따라서 이 선형 프로브는 임상적 정답 성능으로 해석하지 않는다.",
              f"- native mask spot QA178곳의 평균 면적비 차이는{100*findings['native_mask_qa']['mean_absolute_fraction_error']:.2f}percentage points, native종양0인 가양성 spot은0곳이었다.",
              "- 원래 실험의 소스 SHA256은 유지됐다. 공식 테스트129장과 모델 가중치는 변경하지 않았다.",
              "- 같은44장의 개발 사후 분석, 선형 프로브의 표현력 제한,8µm마스크 근사, 환자 독립성 미확인, 다중 비교 미보정을 고려해야 한다.", "",
              "[검증 JSON](../runs/experiments/utility_diagnostics_v1/verification.json) · [핵심 수치](../runs/experiments/utility_diagnostics_v1/key_findings.json) ·",
              "[프로브 CSV](../runs/experiments/utility_diagnostics_v1/semantic_probe_results.csv) · [실패 사례](../runs/experiments/utility_diagnostics_v1/failure_cases.csv)", "",
              "[진단 읽기 경로 그림](../runs/experiments/utility_diagnostics_v1/semantic_readout_diagnosis.pdf) ·",
              "[희소 표적 노출 그림](../runs/experiments/utility_diagnostics_v1/rare_tumor_training_exposure.pdf) ·",
              "[고정 head치환 그림](../runs/experiments/utility_diagnostics_v1/fixed_head_query_substitutions.pdf)", ""]
    path = ROOT / "docs/pmf_classification_failure_analysis_2026-11-17.md"
    path.write_text("\n".join(lines))
    print(str(path))


def main():
    assert json.loads((OUTPUT / "verification.json").read_text())["status"] == "passed"
    figures()
    report()


if __name__ == "__main__":
    main()
