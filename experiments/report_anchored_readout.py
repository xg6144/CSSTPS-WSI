"""Scientific figures and Korean result report for source-separated readouts."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .anchored_data import HEAD_SEEDS, OUTPUT
from .mechanism import ROOT


def main():
    verification = json.loads((OUTPUT / "verification.json").read_text())
    assert verification["status"] == "passed"
    table = pd.read_csv(OUTPUT / "summary.csv")
    effects = json.loads((OUTPUT / "paired_effects.json").read_text())["effects"]
    order = ["reference", "observed_adapter", "mean_query", "local_residual", "global_raw", "global_residual"]
    colors = ["#777777", "#9a78a5", "#bda35b", "#45a39d", "#6c8fc5", "#214d87"]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True, constrained_layout=True)
    for ax, protocol in zip(axes, ("scattered", "parent_blocked")):
        selected = table[table.protocol == protocol].set_index("arm").loc[order]
        ax.errorbar(np.arange(len(order)), selected.auroc_mean, yerr=selected.auroc_sd,
                    fmt="none", color="#555555", capsize=4, linewidth=1)
        ax.scatter(np.arange(len(order)), selected.auroc_mean, c=colors, s=45, zorder=3)
        ax.set_xticks(np.arange(len(order)), ["Frozen\nobserved", "Observed\nadapter", "Mean\nquery", "Local\nquery", "Global\nraw", "Global\nnormalized"], fontsize=9)
        ax.set_title(protocol.replace("_", " ").title())
        ax.set_ylim(max(.7, table.auroc_mean.min() - .045), min(1., table.auroc_mean.max() + .035))
        ax.grid(axis="y", alpha=.2)
        ax.set_ylabel("Development slide AUROC (mean +/- head-seed SD)")
    figure.suptitle("Separated, anchored readout: fixed predictor/reference seed42; five head seeds", fontsize=12)
    for extension in ("png", "pdf"):
        figure.savefig(OUTPUT / ("readout_comparison." + extension), dpi=180)
    plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4), sharex=True, constrained_layout=True)
    for ax, protocol in zip(axes, ("scattered", "parent_blocked")):
        rows = [e for e in effects if e["protocol"] == protocol and e["candidate"] == "global_residual"]
        for i, row in enumerate(rows):
            lo, hi = row["ci95"]
            ax.plot([lo, hi], [i, i], color="#214d87")
            ax.scatter(row["mean_auc_difference"], i, color="#214d87", s=35)
        ax.set_yticks(range(len(rows)), ["vs " + r["control"].replace("_", " ") for r in rows])
        ax.axvline(0, color="#999999", linestyle="--", linewidth=1)
        ax.set_xlabel("Paired mean AUROC difference; WSI bootstrap95% CI")
        ax.set_title(protocol.replace("_", " ").title())
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.2)
    for extension in ("png", "pdf"):
        figure.savefig(OUTPUT / ("readout_paired_effects." + extension), dpi=180)
    plt.close(figure)

    lines = ["# PMF 읽기 경로 분리·잔차 진단 실험 — 2026-11-17", "",
        "원래 관찰 전용 분류기의 logit과 표현을 고정하고, 별도 정규화·projection·Attention으로 읽은 질의의 수정량을 더했다.",
        "마지막 수정 Linear만0으로 초기화했다. 초기 예측 보존은 학습 후 성능 보장을 뜻하지 않는다.", "",
        "## 고정한 비교 조건", "",
        "- 적합172장/개발44장, 산포·부모 차단 관찰20%, 질의최대512개. 실제 추가 고배율 취득0개.",
        "- 예측기와 관찰 전용 참조는seed42로 고정하고 head시드42/123/2026/314/2718만 변경했다.",
        "- 관찰 전용 Adapter·평균 질의·강한 국소 예측·전역 예측·정규화 없는 전역 예측을 같은 구조와 파라미터 수로 비교했다.",
        "- 평균 질의는 실제 질의 개수와 맞췄다. 입력 정보와 유효 표현력은 다른 대조군이다.",
        "- 정규화는 적합 슬라이드만 사용한 슬라이드 균형 평균/표준편차다. 표준편차 하한0.05.",
        "- 30epoch 고정, AdamW3e-4/wd0.01, dropout0.25, 수정량범위±3. 추가 최적화1,290step/head.",
        "- 손실=BCE(참조+수정량)+0.5BCE(수정량)+0.01수정량². 적합 라벨을 이미 외운 참조에도 새 경로의 진단 gradient를 유지한다.",
        "- 별도 validation 선택 없이 최종 checkpoint를 저장한 뒤 평가했다. 정규화 강도·epoch는 새44장 결과로 고르지 않았다.",
        "- 마스크 사용0%, 기존 예측기·참조·인코더 업데이트0. 이전 진단의 마스크 지도 프로브를 사용하지 않았다.", "",
        "## 개발 결과", "", "|관찰 조건|모델|Slide AUROC 평균±SD|미세전이 slide AUROC|BCE|", "|---|---|---:|---:|---:|"]
    names = {"reference": "고정 관찰 기준", "observed_adapter": "관찰 전용 Adapter", "mean_query": "평균 질의",
             "local_residual": "국소 예측", "global_raw": "전역 예측·정규화 없음", "global_residual": "전역 예측·분리 정규화"}
    for protocol in ("scattered", "parent_blocked"):
        sub = table[table.protocol == protocol].set_index("arm")
        for arm in order:
            r = sub.loc[arm]
            lines.append(f"|{protocol}|{names[arm]}|{r.auroc_mean:.4f}±{r.auroc_sd:.4f}|{r.micro_slide_auroc_mean:.4f}|{r.bce_mean:.4f}|")
    lines += ["", "고정 관찰 기준은 같은 모델을 재사용하므로 시드SD가0이다. 새 모델의 SD는 head변동만 나타내며 예측기/참조/분할의 변동을 포함하지 않는다.",
              "이전 연구의 예측기·head동시3시드 평균과 직접적인 분산 개선 비교를 하지 않는다.", "",
              "## 전역 예측의 대응 비교", "", "|관찰 조건|대조군|AUROC차|95% CI|", "|---|---|---:|---:|"]
    for row in effects:
        if row["candidate"] == "global_residual":
            low, high = row["ci95"]
            lines.append(f"|{row['protocol']}|{names[row['control']]}|{row['mean_auc_difference']:+.4f}|[{low:+.4f}, {high:+.4f}]|")
    primary = [r for r in effects if r["candidate"] == "global_residual" and r["control"] == "observed_adapter"]
    clear = [r["protocol"] for r in primary if r["ci95"][0] > 0]
    conclusion = ("관찰 전용 Adapter 대비 CI가0보다 큰 조건: " + ", ".join(clear) + ". 독립 확인이 필요하다.") if clear else \
                 "두 관찰 조건 모두 관찰 전용 Adapter 대비 전역 예측의 AUROC차 신뢰구간에0이 포함된다. 읽기 경로 분리만으로 전역 예측의 유용성이 입증되지는 않았다."
    lines += ["", conclusion, "",
        "## 해석과 제한", "",
        "같은44장은 앞선 원인 진단과 설계에 사용했다. 이는 탐색적 개발 결과이며 독립 검증 결과가 아니다.",
        "10,000회 층화 WSI Bootstrap은 고정5시드의 평균 AUROC차를 계산한다. 환자 독립성은 확인하지 못했고 다중 비교를 보정하지 않았다.",
        "미세전이 지표는9개 양성 슬라이드와26개 정상 슬라이드의 분류 AUROC다. 병변 FROC·Dice·임상 민감도로 해석하지 않는다.",
        "새 경로도 permutation-invariant Attention을 쓴다. 공간 구조 학습이나 정밀 경계 복원이 개선됐다는 근거는 아니다.",
        "추가30epoch 외에 참조50epoch와 상속 예측기의 학습 비용이 있다. 저장 특징을 썼으므로 head시간을 WSI종단 처리시간으로 보고하지 않는다.",
        "공식 테스트129장은 계속 사용하지 않았다. 현재 예측기seed42 하나에 대한 결론을 전체 seed나 외부기관으로 일반화하지 않는다.", "",
        "## 검증", "", f"- 50개 trial/1,500epoch 완료, 초기 참조 동등성{verification['initial_exact_reference_equalities']:,}개 확인.",
        f"- 개발 logit{verification['replayed_holdout_logits']:,}개 재현, 최대 절대오차{verification['maximum_replay_absolute_error']:.2g}.",
        f"- 모델당 학습 파라미터{verification['trainable_parameters_each_arm']:,}개, 시드별 초기 파라미터 동일.",
        "- fit-only 정규화 재계산, 동일 실제 관찰 인덱스/질의 인덱스/취득량 및 기존 소스·체크포인트 해시 확인.", "",
        "[실험 계획](../runs/experiments/anchored_readout_v1/plan.json) · [수치](../runs/experiments/anchored_readout_v1/summary.csv) · [대응 비교](../runs/experiments/anchored_readout_v1/paired_effects.json) · [재현 검증](../runs/experiments/anchored_readout_v1/verification.json)",
        "", "![읽기 경로 비교](../runs/experiments/anchored_readout_v1/readout_comparison.png)",
        "", "![대응 비교](../runs/experiments/anchored_readout_v1/readout_paired_effects.png)", ""]
    target = ROOT / "docs/pmf_anchored_readout_results_2026-11-17.md"
    target.write_text("\n".join(lines))
    print(str(target))


if __name__ == "__main__":
    main()
