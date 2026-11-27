"""Scientific report for limited-candidate acquisition, without runtime claims."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .acquisition_data import OUTPUT, POLICIES
from .mechanism import ROOT


def main():
    verification = json.loads((OUTPUT / "verification.json").read_text())
    assert verification["status"] == "passed"
    table = pd.read_csv(OUTPUT / "summary.csv").set_index("policy").loc[list(POLICIES)]
    effects = json.loads((OUTPUT / "paired_effects.json").read_text())["effects"]
    fixed = pd.read_csv(OUTPUT / "fixed_policy_discovery.csv")
    curves = pd.read_csv(OUTPUT / "discovery_curves_summary.csv")
    labels = ["No extra", "Random", "Uniform", "Risk", "Disagreement", "Mixture"]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for ax, column, title in zip(axes, ("auroc", "micro_slide_auroc"), ("All-slide AUROC", "Micro-vs-normal slide AUROC")):
        ax.errorbar(range(6), table[column + "_mean"], yerr=table[column + "_sd"], fmt="o", capsize=4, color="#24668d")
        ax.set_xticks(range(6), labels, rotation=25, ha="right")
        ax.set_title(title)
        ax.set_ylim(max(.7, (table[column + "_mean"] - table[column + "_sd"]).min() - .03), 1.)
        ax.grid(axis="y", alpha=.2)
        ax.set_ylabel("Mean +/-3 head-seed SD")
    figure.suptitle("One-step acquisition pilot: +128 actual features from512 candidate queries")
    for extension in ("png", "pdf"):
        figure.savefig(OUTPUT / ("acquisition_classification." + extension), dpi=180)
    plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    palette = {"random": "#888888", "uniform": "#2b9b8d", "risk": "#bb6f2e", "uncertainty": "#3668ad", "mixture": "#9d479d"}
    for ax, kind in zip(axes, ("micro", "macro")):
        for policy in POLICIES[1:]:
            sub = curves[(curves.lesion_class == kind) & (curves.policy == policy)].sort_values("budget")
            ax.plot(sub.budget, sub.annotated_tumor_seen_rate, "o-", color=palette[policy], label=policy)
        ax.set_xscale("log", base=2)
        ax.set_xticks([16, 64, 128, 256, 512], [16, 64, 128, 256, 512])
        ax.set_ylim(.5, 1.025)
        ax.set_title(kind.title() + " WSI (9 slides)")
        ax.set_xlabel("Additional actual query tiles (candidate cap512)")
        ax.set_ylabel("Known tumor tile seen in observation/acquisition")
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    figure.suptitle("Annotation-based discovery: mean over5 policy seeds; NOT lesion FROC/clinical sensitivity")
    for extension in ("png", "pdf"):
        figure.savefig(OUTPUT / ("acquisition_discovery." + extension), dpi=180)
    plt.close(figure)
    names = {"none": "추가 관찰 없음", "random": "Random", "uniform": "공간 Coverage", "risk": "예측 Risk",
             "uncertainty": "예측기 간 불일치", "mixture": "Risk+불일치+Coverage"}
    lines = ["# PMF 예측 기반 추가 고배율 관찰 파일럿 — 2026-11-17", "",
        "확정 특징을 생성하는 대신 예측으로 실제 고배율을 추가 확인할 위치를 선택하는 방향을 구현했다.",
        "미관찰 후보512개 안에서 동일128개 실제 특징을 확인한 뒤 분류기를 새로 학습했다. 전체 WSI의 closed-loop정책이나 실시간 I/O검증은 아니다.", "",
        "## 고정한 설계", "",
        "- 적합172장/개발44장, 부모 차단 초기20% 관찰. 비교 후보는 기존의 고정 미관찰 최대512개다.",
        "- source는 앞서 제안한 evidence_rank decoder3개로 고정했다. 개발 결과가 가장 좋은 decoder를 고른 것이 아니다.",
        "- Risk는 예측 특징에 적용한0%마스크 MIL teacher의 확률 평균, 불일치는3개 decoder최적화시드 사이의 확률 분산이다.",
        "- 둘 다 보정된 병변 누락 위험이 아니다. 같은 학습 초기값에서 최적화 순서만 다른 좁은 ensemble이다.",
        "- 공간 Coverage는 farthest-point순서, 혼합은3risk/1불일치/1coverage 순환이다. 중복 취득을 제거한다.",
        "- 선택 API에는 실제 미관찰 특징·마스크·슬라이드 라벨을 전달하지 않는다. 위치와 예측 점수만 사용한다.",
        "- 선택 확정 후 해당 위치의 실제 CTransPath특징을 관찰 출처로 옮기고 그 위치의 예측 토큰을 제거한다. 나머지 위치의 예측 context는 갱신하지 않는다.",
        "- Random/공간/Risk/불일치/혼합은 추가128개로 일치한다. 추가 관찰 없음은 더 적은 예산의 기준이다.",
        "- 동일 MIL head/초기화/optimizer로50epoch를 학습하고3개 head시드42/123/2026을 비교했다. 정책시드20261117은 고정한다.",
        "- 별도의 주석 탐색 곡선은16/64/128/256/512개와5개 정책시드에서 계산한다. head시드와 정책시드는 구분한다.", "",
        "## 분류 결과", "", "|정책|Slide AUROC±SD|Micro slide AUROC|실제 고배율 후보 비율 평균|", "|---|---:|---:|---:|"]
    for policy in POLICIES:
        r = table.loc[policy]
        lines.append(f"|{names[policy]}|{r.auroc_mean:.4f}±{r.auroc_sd:.4f}|{r.micro_slide_auroc_mean:.4f}|{r.actual_high_fraction_mean_mean:.2%}|")
    lines += ["", "추가128개를 쓰는 정책끼리는 같은 슬라이드에서 실제 관찰 수와 전체 후보 수가 같다.",
              "평균22.05%는 슬라이드별 비율의 산술평균이다. 작은 슬라이드에서는128개가 더 큰 면적 비중을 차지한다.", "",
              "|대응 비교|AUROC차|95% CI|실제 취득 예산 일치|", "|---|---:|---:|---|"]
    for effect in effects:
        lo, hi = effect["ci95"]
        lines.append(f"|{names[effect['candidate']]} − {names[effect['control']]}|{effect['mean_auc_difference']:+.4f}|[{lo:+.4f}, {hi:+.4f}]|{'예' if effect['equal_actual_patch_budget'] else '아니오'}|")
    lines += ["", "불일치 정책의 평균 AUROC가 가장 높았지만, Random대비 구간 하한은0이다. 우월성이 확정됐다고 주장하지 않는다.",
              "Risk-only는 공간 Coverage보다 평균이 낮았다. 제안한 혼합 비율 역시 공간 Coverage보다 우수하지 않았다.", "",
              "## 주석 종양 타일의 실제 추가 확인", "",
              "개발 미세전이9장을 대상으로, 초기/추가 관찰에 주석 종양 점유율≥10%타일이 하나라도 포함됐는지 센다.",
              "실제 영상에서 병변을 판독했다는 지표가 아니며, 병변별 FROC나 임상 검출 민감도가 아니다. 정책 선택에는 마스크를 사용하지 않았다.", "",
              "|고정128개 정책|관찰에 주석 종양이 포함된 Micro WSI|새로 포함된 Micro WSI|추가 확인된 종양 타일 수|", "|---|---:|---:|---:|"]
    micro = fixed[fixed.lesion_class == "micro"]
    for policy in POLICIES:
        group = micro[micro.policy == policy]
        lines.append(f"|{names[policy]}|{int(group.annotated_tumor_seen_after.sum())}/9|{int(group.newly_found_positive_wsi.sum())}|{int(group.acquired_positive_tiles.sum())}|")
    lines += ["", "공간 Coverage는 종양 타일 총개수가 적어도 더 많은 미세전이 슬라이드에 도달했다. 같은 곳에서 여러 종양 타일을 확인하는 것과 새로운 슬라이드를 탐색하는 것은 다른 목표다.",
        "초기 관찰과 후보512개 모두 주석 종양 타일이 없는 사례는 어떤 정책도 이 후보 집합 안에서 회복할 수 없다. 전체 미관찰 WSI탐색으로 일반화하지 않는다.", "",
        "## 검증·제한·다음 단계", "",
        f"- 18개 분류 head/900epoch, 정책 순서{verification['policy_orders_replayed']:,}개와 실제 특징 이동{verification['actual_query_feature_revelations_replayed']:,}개 재현.",
        f"- 개발 logit{verification['heldout_head_logits_replayed']:,}개 재현, 최대오차{verification['max_logit_replay_error']:.2g}.",
        "- 기존 예산 관리 모듈과 새 정책 파일의 이름 충돌을 복구했다. 원래 API를 복원하고 새 정책은pmf/query_acquisition.py로 옮겼다.",
        f"- 파일명을 고친 뒤18회를 같은 설정으로 재실행했다. 이전18회는보존·제외했으며,{verification['module_relocation_replication_logits']:,}개 logit의 경로 변경 전후 최대오차는{verification['module_relocation_max_logit_error']:.2g}이다. 독립 반복으로 중복 집계하지 않는다.",
        "- 모델 학습과 정책에는 픽셀 마스크0%. 주석 곡선 계산에만 기존 개발 마스크를 사용했다. 미주석 영역은 정상 정답으로 취급하지 않았다.",
        "- 전체 특징을 이미 추출한 캐시에서 취득을 모의했다. WSI열기·디코딩·새 encoder실행·동적 context갱신 비용을 측정하지 않았다.",
        "- 같은44장을 설계·사후 분석에 재사용했다.3head시드/정책시드5개, 환자 독립성 미확인, 다중 비교 미보정의 탐색적 결과다.",
        "- 다음 검증은 전체 미관찰 후보로 확장하고, 1차 관찰→실제20×읽기→context갱신을 반복하며, 별도 calibration에서 누락 지표를 보정하는 것이다.",
        "- 현재 값으로10~20%관찰만으로 full-scan에 근접한다고 주장할 수 없다. 관찰 비율이 증가한 파일럿이며 독립 검증과 end-to-end시간이 필요하다.", "",
        "[계획](../runs/experiments/acquisition_v1/plan.json) · [수치](../runs/experiments/acquisition_v1/summary.csv) · [주석 탐색 사례](../runs/experiments/acquisition_v1/fixed_policy_discovery.csv) · [검증](../runs/experiments/acquisition_v1/verification.json)",
        "", "![추가 관찰 분류](../runs/experiments/acquisition_v1/acquisition_classification.png)",
        "", "![주석 종양 탐색](../runs/experiments/acquisition_v1/acquisition_discovery.png)", ""]
    target = ROOT / "docs/pmf_acquisition_results_2026-11-17.md"
    target.write_text("\n".join(lines))
    print(str(target))


if __name__ == "__main__":
    main()
