"""Report direct diagnostic-gradient experiments without conflating mask probes."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .evidence_data import OUTPUT
from .evidence_decoder import ALL_ARMS, folder
from .mechanism import ROOT


def main():
    verification = json.loads((OUTPUT / "verification.json").read_text())
    assert verification["status"] == "passed"
    table = pd.read_csv(OUTPUT / "summary.csv").set_index("arm").loc[list(ALL_ARMS)]
    semantic = pd.read_csv(OUTPUT / "diagnostics/semantic_metrics.csv")
    metric = semantic.groupby(["arm", "readout"])[["within_positive_slide_auroc_mean", "micro_within_slide_auroc"]].mean()
    effects = json.loads((OUTPUT / "paired_effects.json").read_text())["effects"]
    labels = ["Frozen", "MSE", "Normal", "Evidence", "Evidence+rank"]
    figure, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    for ax, column, title in zip(axes, ("auroc", "weak_teacher_kl", "weak_teacher_rank_kl"),
                                 ("Development slide AUROC", "Weak-teacher evidence KL", "Weak-teacher rank KL")):
        ax.errorbar(range(5), table[column + "_mean"], yerr=table[column + "_sd"], fmt="o-", capsize=4, color="#2a6589")
        ax.set_xticks(range(5), labels, rotation=25, ha="right")
        ax.set_title(title)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Mean +/-3 optimization/head-seed SD")
    figure.suptitle("Direct query-decoder diagnosis: fixed context/source seed42, no training masks")
    for extension in ("png", "pdf"):
        figure.savefig(OUTPUT / ("diagnostic_decoder_results." + extension), dpi=180)
    plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True, sharey=True)
    for ax, column, title in zip(axes, ("within_positive_slide_auroc_mean", "micro_within_slide_auroc"),
                                 ("Within positive WSI (10 slides)", "Within micro WSI (5 slides;8 positive queries)")):
        x = np.arange(5)
        ax.plot(x, [metric.loc[(a, "shared_mask_teacher"), column] for a in ALL_ARMS], "o-", label="Shared actual-feature mask probe")
        ax.plot(x, [metric.loc[(a, "refit_mask_probe"), column] for a in ALL_ARMS], "o-", label="Refit mask-supervised probe")
        ax.axhline(metric.loc[("actual_feature_reference", "mask_teacher"), column], color="#555555", linestyle="--", label="Actual-feature reference")
        ax.set_xticks(x, labels, rotation=25, ha="right")
        ax.set_ylim(.7, 1.01)
        ax.set_title(title)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Post-hoc diagnostic localization AUROC")
    axes[0].legend(fontsize=8, loc="lower left")
    figure.suptitle("Mask probes are separate diagnostics, NOT zero-mask segmentation performance")
    for extension in ("png", "pdf"):
        figure.savefig(OUTPUT / ("diagnostic_decoder_mask_probes." + extension), dpi=180)
    plt.close(figure)
    names = {"frozen": "추가 갱신 없음", "mse": "동일 추가 학습 MSE", "normal": "MSE+정상 제약",
             "evidence": "+위치별 증거 KL", "evidence_rank": "+위치별 증거·순위 KL"}
    lines = ["# PMF 질의 decoder의 진단 증거 직접 학습 — 2026-11-17", "",
        "위치별 진단 손실이 기존 PMF의 두 query decoder층과768차원 mean_head에 직접 전달되도록 구현했다.",
        "0%마스크 조건에서 추가 학습 MSE·정상 제약·위치별 증거·순위 보존을 분리해 비교했다.", "",
        "## 고정한 설계", "",
        "- 부모 차단20% 관찰, 적합172장/개발44장, 고정 미관찰 최대512개 질의.",
        "- source예측기·teacher는seed42로 고정한다. 추가 decoder학습/새 MIL head시드는42/123/2026이다.",
        "- CTransPath·부모 국소 예측·PMF context/좌표 projection은 고정하고 원래 query decoder와 mean_head만20epoch/860step 갱신했다.",
        "- teacher는172장 슬라이드 라벨로 학습한 관찰 전용 MIL이다. 실제 fit질의의 위치별 특징을 teacher에 넣은 점수를 사용한다.",
        "- 슬라이드 양성 라벨을 모든 위치에 복제하지 않는다. 음성 슬라이드만 정상 제약을 적용한다.",
        "- teacher위치는 약지도 추정이며 정답 종양 마스크가 아니다. 실제 fit질의 영상은 이전 자기지도 복원처럼 학습 표적으로 사용했다.",
        "- 손실은 MSE, +0.05정상 BCE, +0.1Bernoulli KL(T=2), +0.1상위/하위32개 위치의 순위 KL을 단계적으로 추가했다.",
        "- 각 조건의 새 특징으로 동일한 UtilityAttentionClassifier를50epoch/2,150step 새로 학습했다. 고정 head치환으로 성능을 추정하지 않았다.",
        "- 최종 고정epoch 저장 후 평가했다. 새44장 결과로 loss계수나epoch를 고르지 않았다. 실제 고배율 추가 취득0개.", "",
        "## 마스크 없는 방법의 결과", "", "|조건|Slide AUROC±SD|Micro slide AUROC|특징 MSE|위치 KL|순위 KL|",
        "|---|---:|---:|---:|---:|---:|"]
    for arm in ALL_ARMS:
        r = table.loc[arm]
        lines.append(f"|{names[arm]}|{r.auroc_mean:.4f}±{r.auroc_sd:.4f}|{r.micro_slide_auroc_mean:.4f}|{r.feature_mse_mean:.6f}|{r.weak_teacher_kl_mean:.4f}|{r.weak_teacher_rank_kl_mean:.4f}|")
    lines += ["", "미세전이 지표는9개 양성 슬라이드/정상26개의 slide AUROC다. 병변 FROC나 픽셀 분할 성능이 아니다.", "",
              "|대응 비교|AUROC차|WSI bootstrap95% CI|", "|---|---:|---:|"]
    for e in effects:
        low, high = e["ci95"]
        lines.append(f"|{names[e['candidate']]} − {names[e['control']]}|{e['mean_auc_difference']:+.4f}|[{low:+.4f}, {high:+.4f}]|")
    rank_improvement = 1 - table.loc["evidence_rank", "weak_teacher_rank_kl_mean"] / table.loc["frozen", "weak_teacher_rank_kl_mean"]
    lines += ["", f"순위 KL은 고정 기준 대비{rank_improvement:.1%}낮아졌지만, 같은 추가 학습량의 MSE 대비 분류 개선은 확인하지 못했다.",
        "정상 제약은 일부 진단 프로브 지표를 높였으나 위치별 teacher와의 KL 및 분류 지표에는 불리했다. 서로 다른 목표를 같은 개선으로 묶지 않는다.", "",
        "## 별도 마스크 지도 진단", "",
        "아래 프로브는 fit마스크를 사용한 사후 분석이다.0%마스크 분할 방법의 성능으로 보고하지 않는다.",
        "양성 슬라이드 안에서 정상/종양 질의가 모두 확인된10장, 그중 미세전이5장/종양 질의8개가 평가에 포함된다.",
        "불완전 주석의 미확인 영역은 정상으로 취급하지 않았다. 기존8µm마스크 정합 근사와 자동 정상 구획의 한계가 남는다.", "",
        "|조건|공유 마스크 teacher|재적합 마스크 프로브|재적합 Micro 내부 AUROC|", "|---|---:|---:|---:|"]
    for arm in ALL_ARMS:
        shared = metric.loc[(arm, "shared_mask_teacher")]
        refit = metric.loc[(arm, "refit_mask_probe")]
        lines.append(f"|{names[arm]}|{shared.within_positive_slide_auroc_mean:.4f}|{refit.within_positive_slide_auroc_mean:.4f}|{refit.micro_within_slide_auroc:.4f}|")
    weak = metric.loc[("actual_feature_weak_teacher", "slide_label_teacher")]
    lines += ["", f"실제 고배율 특징에 적용한 약지도 teacher의 양성 슬라이드 내부 AUROC는{weak.within_positive_slide_auroc_mean:.4f}였다.",
        "이 teacher의 실제 위치 구별력과 예측 특징의 구별력은 다르다. 진단 gradient 연결만으로 관찰하지 않은 미세 형태를 회복했다고 볼 수 없다.", "",
        "## 검증과 해석", "",
        f"- 새 decoder12개/240epoch, 분류 head15개/750epoch 완료. decoder당 학습 파라미터{verification['query_decoder_trainable_parameters']:,}개.",
        "- 실제 데이터12개 gradient감사에서 MSE 없이 진단 KL만으로 query decoder/mean_head gradient>0, teacher gradient없음을 확인했다.",
        "- 기존 predictor216개 exact재현, 새 특징660개 및 분류 logit660개 재현, 기존 소스·체크포인트 해시 유지.",
        "- 같은44장을 앞선 설계와 분석에 재사용했다. Bootstrap은10,000회, WSI단위·시드평균이며 환자 독립성 미확인/다중 비교 미보정이다.",
        "- source예측기 한 시드, 고정 query view, 고정context의 decoder만 갱신한 제한된 실험이다. 전체 공간 예측 학습의 불가능성을 입증한 것은 아니다.",
        "- 현재 증거로는 복원 출력 조정만 계속하는 것보다, 예측을 이용해 실제 고배율을 확인할 위치를 결정하는 다음 검증이 타당하다.", "",
        "[계획](../runs/experiments/evidence_decoder_v1/plan.json) · [수치](../runs/experiments/evidence_decoder_v1/summary.csv) · [대응 비교](../runs/experiments/evidence_decoder_v1/paired_effects.json) · [검증](../runs/experiments/evidence_decoder_v1/verification.json)",
        "", "![진단 손실과 분류](../runs/experiments/evidence_decoder_v1/diagnostic_decoder_results.png)",
        "", "![별도 마스크 프로브](../runs/experiments/evidence_decoder_v1/diagnostic_decoder_mask_probes.png)", ""]
    path = ROOT / "docs/pmf_evidence_decoder_results_2026-11-17.md"
    path.write_text("\n".join(lines))
    print(str(path))


if __name__ == "__main__":
    main()
