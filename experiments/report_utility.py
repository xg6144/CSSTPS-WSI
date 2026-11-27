"""Export the controlled classification-utility report and scientific figures."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .mechanism import ROOT
from .utility_data import ARMS, OUTPUT, PREDICTORS, PROTOCOLS, source_directory


LABELS = {"observed_only": "Observed only", "oracle_query": "Actual query reference",
          "old_pmf": "Original PMF", "frozen_base": "Frozen local base",
          "local_continue": "Local continuation", "local_residual": "Local residual",
          "global_residual_no_coords": "Global residual, no coords",
          "global_residual": "Global residual", "pca_head": "Fixed PCA head",
          "mean_query": "Mean-query control (post hoc)"}
KOREAN = {"observed_only": "관찰 특징만", "oracle_query": "실제 질의 특징 참조",
          "old_pmf": "기존 PMF", "frozen_base": "고정 국소 기준",
          "local_continue": "국소 모델 추가 학습", "local_residual": "국소 잔차",
          "global_residual_no_coords": "좌표 없는 전역 잔차",
          "global_residual": "전역 잔차", "pca_head": "고정 PCA head",
          "mean_query": "평균 질의 대조 (사후)"}
COLORS = dict(zip(ARMS, ("#111827", "#f59e0b", "#94a3b8", "#475569", "#6b7280", "#0891b2", "#60a5fa", "#2563eb", "#a855f7")))
COLORS["mean_query"] = "#dc2626"


def display_arms(summary):
    return ARMS + (("mean_query",) if summary.get("auxiliary_null_heads") else ())


def figures(summary):
    arms = display_arms(summary)
    table = pd.DataFrame(summary["aggregates"]).set_index(["protocol", "arm"])
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)
    for ax, protocol in zip(axes, PROTOCOLS):
        for i, arm in enumerate(arms):
            row = table.loc[(protocol, arm)]
            ax.errorbar(i, row.auroc_mean, yerr=row.auroc_sd, fmt="o", color=COLORS[arm], capsize=4)
        ax.set_xticks(range(len(arms)), [LABELS[a] for a in arms], rotation=45, ha="right")
        ax.set_ylabel("Slide AUROC (higher is better)")
        ax.set_title(protocol.replace("_", " "))
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("44 reused development slides; mean and seed SD; actual-query reference exceeds20% budget", fontsize=11)
    for extension in ("png", "pdf"):
        fig.savefig(OUTPUT / ("classification_comparison." + extension), dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    selected = (("oracle_query", "observed_only"), ("global_residual", "observed_only"), ("global_residual", "local_continue"),
                ("global_residual", "old_pmf"), ("global_residual_no_coords", "observed_only"),
                ("global_residual_no_coords", "local_continue"), ("pca_head", "old_pmf"))
    for ax, protocol in zip(axes, PROTOCOLS):
        effects = [r for r in summary["paired_effects"] if r["protocol"] == protocol
                   and (r["candidate"], r["control"]) in selected]
        for i, effect in enumerate(effects):
            mean = effect["mean_difference"]
            low, high = effect["stratified_slide_bootstrap_95_interval"]
            ax.errorbar(mean, i, xerr=np.array([[max(0., mean - low)], [max(0., high - mean)]]),
                        fmt="o", color=COLORS[effect["candidate"]], capsize=4)
        ax.set_yticks(range(len(effects)), [LABELS[r["candidate"]] + " vs " + LABELS[r["control"]] for r in effects])
        ax.axvline(0, color="#475569", ls="--", lw=1)
        ax.set_xlabel("Candidate minus control AUROC (positive favors candidate)")
        ax.set_title(protocol.replace("_", " "))
        ax.grid(axis="x", alpha=.2)
    fig.suptitle("Paired stratified slide-bootstrap95% intervals; three fixed seeds; exploratory development results", fontsize=11)
    for extension in ("png", "pdf"):
        fig.savefig(OUTPUT / ("paired_auroc_differences." + extension), dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, protocol in zip(axes, PROTOCOLS):
        for arm in PREDICTORS:
            feature_errors = [json.loads((source_directory(protocol, arm, seed) / "results.json").read_text())["holdout"]["mse"]
                              for seed in (42, 123, 2026)]
            row = table.loc[(protocol, arm)]
            ax.errorbar(np.mean(feature_errors), row.auroc_mean, xerr=np.std(feature_errors, ddof=1),
                        yerr=row.auroc_sd, fmt="o", color=COLORS[arm], capsize=3, label=LABELS[arm])
        ax.set_xlabel("Frozen feature MSE (lower is better)")
        ax.set_ylabel("Classification AUROC (higher is better)")
        ax.set_title(protocol.replace("_", " "))
        ax.grid(alpha=.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=9)
    fig.suptitle("Feature error and downstream classification; same44 development slides, three seeds", fontsize=11)
    for extension in ("png", "pdf"):
        fig.savefig(OUTPUT / ("feature_mse_vs_auroc." + extension), dpi=180)
    plt.close(fig)


def report(summary, verification):
    arms = display_arms(summary)
    table = pd.DataFrame(summary["aggregates"]).set_index(["protocol", "arm"])
    lines = ["# 고정 특징 예측의 WSI 분류 효용 실험", "", "실험 시작: 2026-11-17 KST.", "",
             "고정 예측 특징이 실제 슬라이드 암 분류에 도움이 되는지 확인하기 위해 **54회 분류기 학습**을 완료했다.",
             "이전 42개 예측 체크포인트에서 만든 캐시를 사용했고, 예측기·CTransPath 인코더는 갱신하지 않았다.",
             "동일 Attention 분류기의 초기화·학습량·관찰 위치를 맞춘 개발 비교다.", "",
             f"**주요 결과:** 전역 잔차의 산포/부모 차단 AUROC는 {table.loc[('scattered', 'global_residual'), 'auroc_mean']:.4f}/{table.loc[('parent_blocked', 'global_residual'), 'auroc_mean']:.4f},",
             f"관찰 특징만 사용하는 기준은 {table.loc[('scattered', 'observed_only'), 'auroc_mean']:.4f}/{table.loc[('parent_blocked', 'observed_only'), 'auroc_mean']:.4f}다.",
             "두 조건의 전역 잔차−관찰만 차이 구간이 모두0을 포함한다. 이 설정에서 특징 MSE 개선이",
             "추가적인 암 분류 성능 개선으로 이어졌다는 근거를 확보하지 못했다.", "",
             "토큰512개를 추가하는 구성 자체의 영향을 확인하기 위해 **평균 질의 대조6회**를 사후 추가했다.",
             "이 대조군은 실제 질의와 같은 개수의0벡터(적합 평균)로 채우며 영상 정보나 예측 특징을 추가하지 않는다.",
             "기존54회 계획은 유지했고 추가6회와 그 대비는 별도로 표시한다.", "",
             "검증 중 작은 학습2장의 가용 질의가512개 미만인 것을 확인했다. 최초 평균 대조6회는 이 개수와",
             "맞지 않아 제외·보존하고, 개수를 맞춘v2 대조6회를 다시 학습했다. 본실험54회는 변경하지 않았다.", "",
             "확률이FP32에서1로 반올림되는 사례를 발견해 모든 체크포인트를 다시 평가했다.",
             "아래 AUROC/AUPRC는 sigmoid 이전logit 순위로 계산한다. 기존 확률 기반 결과는 그대로 보존하며,",
             "이는 모델 선택·추가 학습이 없는 수치 정밀도 검증이다.", "",
             "## 고정 조건", "",
             "- CAMELYON16 적합 172장(양성71), 개발 검증44장(양성18, 음성26). 환자 독립성은 확인하지 못했다.",
             "- 고배율 조직 후보의20%를 관찰하며 전체 저배율 특징도 사용한다. 산포·부모 차단 각각3개 시드.",
             "- 동일한 고정 관찰 한 가지와 미관찰 질의 최대512개/WSI를 사용한다. 전체 미관찰 영역을 복원한 실험은 아니다.",
             "  작은 학습2장은325개와488/490개 질의를 사용한다. 검증44장은 모두512개다.",
             "- 관찰만 사용하는 기준, 실제 질의 특징 참조, 기존PMF, 국소·전역 잔차, PCA 등9조건을 비교한다.",
             "- 실제 질의 특징 참조는512개 고배율 영상을 더 관찰한다.20% 예산에서 동등하게 경쟁하는 모델이 아니다.",
             "- 분류기는 저배율/고배율128차원 projection, 출처 embedding,64차원 gated attention과 분류 head다.",
             "  모든 조건에서 구조와 시드별 초기 가중치를 맞추며, 예측 특징은 별도 출처로 표시한다.",
             "- AdamW3e-4, weight decay1e-4, accumulation4, weighted BCE, 고정50 epochs/2,150steps.",
             "- 검증 점수 기반 조기 종료·체크포인트 선택·임계값 조정 없이 최종 모델만 평가했다.",
             "- CPU BF16 연산, FP32 pooling/BCE. 분류 입력은 실제·예측 특징 모두 FP16 저장 정밀도를 사용한다.",
             "- 이 실험의 공통 분류 head는 이전 PMF-v0의 분류 경로와 다르다. 이전216/54 AUROC와 직접 비교하지 않는다.", "",
             "## Slide AUROC와 AUPRC", "",
             "3개 시드의 평균±표준편차다. 각 시드는 예측기 시드와 분류기 시드를 함께 맞춘다.", "",
             "| 조건 | 산포 AUROC | 산포 AUPRC | 부모 차단 AUROC | 부모 차단 AUPRC |",
             "|---|---:|---:|---:|---:|"]

    def cell(protocol, arm, metric):
        row = table.loc[(protocol, arm)]
        return f"{row[metric + '_mean']:.6f} ± {row[metric + '_sd']:.6f}"

    for arm in arms:
        lines.append(f"| {KOREAN[arm]} | {cell('scattered', arm, 'auroc')} | {cell('scattered', arm, 'auprc')} | {cell('parent_blocked', arm, 'auroc')} | {cell('parent_blocked', arm, 'auprc')} |")
    lines += ["", "## 사전 지정 대응 비교", "",
              "차이는 후보−대조 AUROC다. 양수이면 후보가 좋다.3개 시드의 AUC 차이를 평균하고,",
              "양성18·음성26 WSI를 클래스 내에서 대응 재추출한 bootstrap10,000회 구간을 계산했다.",
              "환자 독립성·다중 비교를 보정하지 않은 탐색적 구간이다.", "",
              "| 관찰 조건 | 후보 / 대조 | AUROC 차이 |95%구간| 개선 시드 |",
              "|---|---|---:|---|---:|"]
    for row in summary["paired_effects"]:
        if row["candidate"] not in ("oracle_query", "global_residual", "global_residual_no_coords", "pca_head"):
            continue
        low, high = row["stratified_slide_bootstrap_95_interval"]
        name = "산포" if row["protocol"] == "scattered" else "부모 차단"
        lines.append(f"|{name}|{KOREAN[row['candidate']]} / {KOREAN[row['control']]}|{row['mean_difference']:+.6f}|[{low:+.6f}, {high:+.6f}]|{row['positive_seeds']}/3|")
    if summary.get("posthoc_null_effects"):
        lines += ["", "## 사후 추가: 동일 개수의 평균 질의 대조", "",
                  "질의를 추가하면 Attention에서 출처별 토큰 수의 비율도 달라진다. 아래 추가 대조는",
                  "이를 특징 내용의 효과와 구분하기 위한 것이다. 기존 계획에 사전 지정되지 않았으며",
                  "같은 개발 결과를 본 뒤 추가한 탐색적 실험이다. 모델 선택·확증 검정으로 해석하지 않는다.", "",
                  "|관찰 조건|후보 / 평균 질의|AUROC 차이|95%구간|개선 시드|",
                  "|---|---|---:|---|---:|"]
        for row in summary["posthoc_null_effects"]:
            low, high = row["stratified_slide_bootstrap_95_interval"]
            name = "산포" if row["protocol"] == "scattered" else "부모 차단"
            lines.append(f"|{name}|{KOREAN[row['candidate']]}|{row['mean_difference']:+.6f}|[{low:+.6f}, {high:+.6f}]|{row['positive_seeds']}/3|")
    lines += ["", "## 작은 전이 슬라이드와 학습 상태", "",
              "미세·거대 전이 각각 양성9장과 동일 정상26장을 비교한 슬라이드 AUROC다.",
              "병변 위치·크기별 검출 민감도 또는 lesion-level FROC가 아니다.", "",
              "| 조건 | 산포 Micro AUROC | 산포 적합 AUROC | 부모 차단 Micro AUROC | 부모 차단 적합 AUROC |",
              "|---|---:|---:|---:|---:|"]
    for arm in arms:
        lines.append(f"|{KOREAN[arm]}|{cell('scattered', arm, 'micro_slide_auroc')}|{cell('scattered', arm, 'fit_auroc')}|{cell('parent_blocked', arm, 'micro_slide_auroc')}|{cell('parent_blocked', arm, 'fit_auroc')}|")
    lines += ["", "## 결과를 판단하는 기준", ""]
    for protocol, name in (("scattered", "산포"), ("parent_blocked", "부모 차단")):
        group = table.loc[protocol]
        eligible = [a for a in arms if a != "oracle_query"]
        winner = group.loc[eligible].auroc_mean.idxmax()
        lines.append(f"- {name}: 동등 관찰 예산에서 평균 AUROC가 가장 높은 조건은 {KOREAN[winner]}다. 평균 순위는 완료 후의 요약이다.")
        for control in ("observed_only", "local_continue"):
            effect = next(r for r in summary["paired_effects"] if r["protocol"] == protocol and r["candidate"] == "global_residual" and r["control"] == control)
            low, high = effect["stratified_slide_bootstrap_95_interval"]
            uncertainty = "0을 포함한다" if low <= 0 <= high else "0을 포함하지 않는다"
            lines.append(f"  전역 잔차−{KOREAN[control]} AUROC 차이는 {effect['mean_difference']:+.6f}이며 탐색적95%구간은 {uncertainty}.")
        reference = next(r for r in summary["paired_effects"] if r["protocol"] == protocol and r["candidate"] == "oracle_query" and r["control"] == "observed_only")
        low, high = reference["stratified_slide_bootstrap_95_interval"]
        lines.append(f"  실제 질의 추가 참조−관찰만 AUROC 차이는 {reference['mean_difference']:+.6f}, 구간[{low:+.6f}, {high:+.6f}]다. 추가 관찰 예산이 필요하다.")
    lines += ["", "특징 MSE가 낮아졌다는 사실과 분류 성능 개선을 분리해 평가한다. 예측 특징은 이미",
              "관찰한 정보의 변환이므로 추가적인 실제 영상 관찰과 동등한 새 증거가 아니다.", "",
              "## 단계별 계산 비용", "",
              "CPU 병렬 실행의 작업별 경과 시간이다(본실험6작업, 수정된 사후 대조6작업). 공통 CTransPath 학습·영상 특징 추출 비용과",
              "전체WSI I/O를 포함하지 않으며 배포 지연 시간으로 해석하지 않는다. 상속 모델은 후보들이 공유한다.", "",
              "|관찰 조건|조건|head 학습 초 평균|예측 캐시 생성 초 평균|상속 예측기 학습 초 평균|",
              "|---|---|---:|---:|---:|"]
    for protocol in PROTOCOLS:
        name = "산포" if protocol == "scattered" else "부모 차단"
        for arm in arms:
            cache, inherited = [], []
            if arm in PREDICTORS:
                for seed in (42, 123, 2026):
                    result = json.loads((OUTPUT / "predictor_cache" / f"{protocol}_{arm}_s{seed}" / "results.json").read_text())
                    cache.append(result["seconds"])
                    inherited.append(result["source"]["source_training_seconds"])
            row = table.loc[(protocol, arm)]
            lines.append(f"|{name}|{KOREAN[arm]}|{row.head_training_seconds_mean:.1f}|{np.mean(cache) if cache else 0.:.1f}|{np.mean(inherited) if inherited else 0.:.1f}|")
    lines += ["",
              "## 검증과 한계", "",
              f"- 실행 전 {verification['unit_tests_passed_before_training']}개 단위 테스트 및 실제 적합 특징 forward/backward 검사 통과.",
              "- 수치 순위2개·가변 질의 수1개 테스트를 추가한 뒤 최종64개 전체 테스트를 통과했다.",
              f"- {verification['checked_training_epochs']:,} epochs와 개발 예측 {verification['checked_holdout_predictions']:,}개를 검사했다.",
              f"- 기존 특징 예측 {verification['legacy_feature_replays']:,}건과 새 캐시가 일치했다. 예측기는 고정됐다.",
              f"- 분류 head 재현{len(verification['head_checkpoint_replays'])}개, 예측기 재현{len(verification['predictor_checkpoint_replays'])}개 통과.",
              f"- 수치 검증은 총{summary['numerical_check']['unchanged_head_replays']}개 head와{summary['numerical_check']['replayed_slide_predictions']}개 예측을 재현했다.",
              f"  확률 반올림 이전logit으로 바뀐 AUROC 실행 수는{summary['numerical_check']['changed_auroc_runs']}개, 최대 절대 변화는{summary['numerical_check']['max_absolute_auroc_change']:.6f}다.",
              "- 같은44장 개발 검증은 이미 이전 설계·분석에 사용됐다. 독립 확인 성능이 아니다.",
              "- 고정 관찰 한 가지와512개 질의의 제한된 효용 검사이며, 전체WSI 복원·100% full-scan 비교는 아니다.",
              "- 공식 테스트129장·병변 정답 마스크·분할·FROC 평가는 사용하지 않았다.",
              "- 분류기 초기화와 예측기 시드가 결합돼 있다. 두 변동 요인을 독립적으로 분해한 실험은 아니다.",
              "- 상속된 예측기 학습 비용·캐시 추론 비용은 head 학습 외에 추가된다. 원시WSI 처리 지연은 측정하지 않았다.", "",
              "## 산출물", "",
              "- [전체 요약과 사전 지정 대비](../runs/experiments/classification_utility_v1/summary.json)",
              "- [원시logit 순위의 수치 검증·요약](../runs/experiments/classification_utility_v1/ranking/summary.json)",
              "- [수정된 사후 평균 질의 계획](../runs/experiments/classification_utility_v1/auxiliary_null_v2/plan.json)",
              "- [시드별 결과](../runs/experiments/classification_utility_v1/per_seed_results.csv)",
              "- [검증 기록](../runs/experiments/classification_utility_v1/verification.json)",
              "- [분류 비교 PDF](../runs/experiments/classification_utility_v1/classification_comparison.pdf)",
              "- [대응 AUROC 차이 PDF](../runs/experiments/classification_utility_v1/paired_auroc_differences.pdf)",
              "- [특징 MSE 대 AUROC PDF](../runs/experiments/classification_utility_v1/feature_mse_vs_auroc.pdf)",
              "- [공통 분류기](../pmf/utility.py)", ""]
    path = ROOT / "docs/classification_utility_results_2026-11-17.md"
    path.write_text("\n".join(lines))
    print(str(path))


def main():
    summary = json.loads((OUTPUT / "ranking/summary.json").read_text())
    verification = json.loads((OUTPUT / "verification.json").read_text())
    assert summary["status"] == "complete" and verification["status"] == "passed"
    assert summary["numerical_check"]["status"] == "passed"
    figures(summary)
    report(summary, verification)


if __name__ == "__main__":
    main()
