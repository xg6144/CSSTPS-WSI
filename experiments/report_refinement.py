"""Write a repository research report only after the full refinement audit passes."""

import json

import pandas as pd

from .refinement import OUTPUT, ROOT


LABELS = {"old_pmf": "기존 PMF", "frozen_base": "고정 국소 기준",
          "local_continue": "국소 모델 추가 학습", "local_residual": "국소 잔차",
          "global_residual_no_coords": "좌표 없는 전역 잔차",
          "global_residual": "전역 잔차", "pca_head": "고정 PCA head"}


def main():
    summary = json.loads((OUTPUT / "summary.json").read_text())
    verification = json.loads((OUTPUT / "verification.json").read_text())
    assert summary["status"] == "complete" and verification["status"] == "passed"
    table = pd.DataFrame(summary["aggregates"]).set_index(["protocol", "arm"])
    per_seed = pd.read_csv(OUTPUT / "per_seed_results.csv")
    assert len(per_seed) == 42
    lines = ["# PMF 국소 보존·출력 공간 개선 실험", "", "2026-11-16.", "",
             "원인 분석을 바탕으로 구현한 다섯 조건의 **30회 학습과 6회 고정 기준 평가를 모두 완료**했다.",
             "기존 PMF 6회를 재사용해 비교했다. 아래 수치는 실제 CAMELYON16 개발 데이터의",
             "특징 예측 결과이며 암 분류 AUROC·분할 Dice·병변 FROC 결과가 아니다.", "",
             "## 구현과 고정 조건", "",
             "- 적합 172장, 개발 검증 44장, 고배율 관찰 예산 20%, 미관찰 질의 512개/WSI.",
             "- 산포 관찰·부모 차단 각각 시드 42/123/2026. 모든 모델의 관찰과 평가 질의를 일치시켰다.",
             "- 기존 CTransPath 특징과 정규화 통계량을 유지했다. 분류·분할 라벨 손실을 사용하지 않았다.",
             "- 새 학습은 50 epochs, 2,150 optimizer steps이며 AdamW 상태를 새로 시작했다.",
             "  추가 학습 대조군과 잔차 모델은 같은 적합 관찰·질의 순서를 다시 사용한다.",
             "- 최종 epoch 체크포인트를 저장한 다음 검증했다. 검증 조기 종료·체크포인트 선택은 없다.",
             "- 산포 조건 국소 기준은 관찰된 같은 부모 고배율 이웃이 없으면 부모 MLP, 있으면",
             "  부모+이웃 MLP를 사용한다. 선택 규칙에 정답·예측 오차가 들어가지 않는다.",
             "- 부모 차단에서는 숨긴 부모 안의 고배율을 전혀 관찰하지 않는다. 부모 저배율 MLP가 기준이다.",
             "- 잔차 모델은 기준 가중치를 고정하고 마지막 수정 Linear를 0으로 초기화한다.",
             "  수정량과 기준 예측은 같은 정규화 고배율 특징 공간에서 더한다.",
             "- PCA head는 적합 172장에서 뽑은 33,024개 특징으로 계산한 255차원 기저와 평균을 고정한다.",
             f"  적합 표본의 분산 보존율은 {100 * json.loads((ROOT / 'data/splits/camelyon16_refinement_v1/pca255.json').read_text())['retained_variance']:.4f}%다.",
             "  이 값은 종양 정보 보존율이 아니다.", "", "## 특징 예측 결과", "",
             "표는 WSI별 정규화 특징 MSE를 먼저 평균한 뒤 3개 시드의 평균±표준편차다. 낮을수록 좋다.",
             "산포의 ‘이웃 없음’은 동일 질의의 부분집합이다. 부모 차단의 모든 질의는 이웃이 없다.", "",
             "| 조건 | 산포 전체 MSE | 산포 이웃 없음 MSE | 부모 차단 MSE |",
             "|---|---:|---:|---:|"]

    def value(protocol, arm, metric="mse"):
        row = table.loc[(protocol, arm)]
        return f"{row[metric + '_mean']:.6f} ± {row[metric + '_sd']:.6f}"

    for arm, label in LABELS.items():
        lines.append(f"| {label} | {value('scattered', arm)} | {value('scattered', arm, 'zero_sibling_mse')} | {value('parent_blocked', arm)} |")
    lines += ["", "## 결과 해석", ""]
    for protocol, name in (("scattered", "산포 관찰"), ("parent_blocked", "부모 차단")):
        group = table.loc[protocol]
        winner = group.mse_mean.idxmin()
        gap = group.loc["global_residual", "mse_mean"] - group.loc["local_continue", "mse_mean"]
        direction = "높았다" if gap >= 0 else "낮았다"
        pca_gain = group.loc["old_pmf", "mse_mean"] - group.loc["pca_head", "mse_mean"]
        lines.append(f"- {name}: 평균 MSE 최저는 **{LABELS[winner]}**다. 전역 잔차는 국소 추가 학습보다 {abs(gap):.6f} {direction}.")
        lines.append(f"  기존 PMF−고정 PCA head MSE 차이는 {pca_gain:+.6f}다(양수는 PCA 개선).")
    if all(table.loc[(p, "global_residual"), "mse_mean"] >= table.loc[(p, "local_continue"), "mse_mean"]
           for p in ("scattered", "parent_blocked")):
        lines += ["", "두 조건 모두에서 전역 잔차의 국소 추가 학습 대비 이득을 확인하지 못했다.",
                  "기존 PMF 개선은 국소 정보 보존의 필요성과 양립하지만, 현재 전역 문맥 구조의",
                  "추가 효용이나 새로운 공간 학습 패러다임의 우월성을 입증하지 않는다."]
    if all(table.loc[(p, "global_residual_no_coords"), "mse_mean"] < table.loc[(p, "global_residual"), "mse_mean"]
           for p in ("scattered", "parent_blocked")):
        lines += ["", "두 관찰 조건 모두 좌표 없는 전역 잔차의 평균 MSE가 좌표를 쓰는 전역 잔차보다 낮았다.",
                  "따라서 이 실험에서 현재 좌표 인코더의 추가 효용을 확인하지 못했다.",
                  "전역 조직 정보의 활용과 좌표 기반 공간 구조의 활용을 구분해야 한다."]
    lines += ["", "고정 PCA head는 출력 기저와 초기 투영·학습 파라미터 수도 바꾼다. 결과는 출력 공간",
              "개선의 근거로 평가하며, 병변 정보 보존이나 단일 원인의 확증으로 해석하지 않는다."]
    lines += ["", "## 짝지은 비교", "",
              "차이는 대조군 MSE−후보 MSE다. 양수이면 후보가 좋다. 동일 WSI의 시드 평균 차이에",
              "WSI bootstrap 10,000회를 적용한 탐색적 95% 구간이다. 환자 독립성·다중 비교를",
              "보정하지 않았으며 확증적 유의성 검정으로 해석하지 않는다.", "",
              "| 관찰 조건 | 후보 / 대조 | MSE 차이 | 95% 구간 | 개선 시드 |",
              "|---|---|---:|---|---:|"]
    effects = [r for r in summary["paired_effects"] if r["metric"] == "mse"
               and (r["candidate"] == "global_residual" or r["control"] == "old_pmf")]
    for row in effects:
        low, high = row["slide_bootstrap_95_interval"]
        name = "산포" if row["protocol"] == "scattered" else "부모 차단"
        pair = LABELS[row["candidate"]] + " / " + LABELS[row["control"]]
        lines.append(f"| {name} | {pair} | {row['mean_difference']:+.6f} | [{low:+.6f}, {high:+.6f}] | {row['positive_seeds']}/3 |")
    lines += ["", "전역 문맥의 기여는 고정 기준뿐 아니라 국소 추가 학습·국소 잔차와 비교해야 한다.",
              "기존 PMF를 개선한 것만으로 공간 예측의 추가 효용을 주장하지 않는다."]
    posthoc_file = OUTPUT / "context_posthoc_comparisons.json"
    if posthoc_file.exists():
        posthoc = json.loads(posthoc_file.read_text())
        lines += ["", "## 사후 분석: 좌표 없는 문맥과 국소 대조군", "",
                  "좌표 없는 전역 잔차의 부모 차단 평균이 가장 낮은 것을 확인한 뒤 추가한 비교다.",
                  "**고정 계획의 사전 지정 대비에 포함되지 않은 사후 분석**이며, 두 조건·두 국소 대조군을",
                  "모두 보고한다. 독립 확인 결과나 다중 비교를 보정한 유의성 검정이 아니다.", "",
                  "| 관찰 조건 | 국소 대조 | 대조−좌표 없는 전역 잔차 MSE | 95% 구간 | 개선 시드 |",
                  "|---|---|---:|---|---:|"]
        for effect in posthoc["paired_effects"]:
            if effect["metric"] != "mse":
                continue
            low, high = effect["slide_bootstrap_95_interval"]
            name = "산포" if effect["protocol"] == "scattered" else "부모 차단"
            lines.append(f"| {name} | {LABELS[effect['control']]} | {effect['mean_difference']:+.6f} | [{low:+.6f}, {high:+.6f}] | {effect['positive_seeds']}/3 |")
        lines += ["", "이웃 없는 질의 부분집합의 추가 대비도 [사후 분석 원자료](../runs/experiments/refinement_v1/context_posthoc_comparisons.json)에 기록했다."]
        blocked_comparison = next(r for r in posthoc["paired_effects"]
                                  if r["protocol"] == "parent_blocked" and r["control"] == "local_continue" and r["metric"] == "mse")
        low, high = blocked_comparison["slide_bootstrap_95_interval"]
        if low <= 0 <= high:
            lines += ["", "부모 차단에서 좌표 없는 전역 잔차의 평균은 낮았지만 국소 추가 학습 대비 구간이 0을 포함한다.",
                      "따라서 이 결과만으로 강한 국소 대조군을 넘는 전역 문맥의 이득이 확립됐다고 판단하지 않는다."]
    lines += ["",
              "## 추가 학습량과 모델 규모", "",
              "단계별 추가 optimizer steps는 같지만 모델 크기·연산량은 다르다. 산포 국소 기준은",
              "기존 MLP 두 개를 상속하고, 부모 차단 기준은 하나를 상속한다. 아래 시간은 CPU 6개",
              "작업을 병렬 실행했을 때의 작업별 경과 시간이며 원시 WSI 처리 지연이 아니다.",
              "기존 PMF 행의 학습량은 재사용한 이전 단계로 분류했다. 상속 모델은 여러 후보가 공유한다.", "",
              "PCA 사전 계산과 모델 생성·체크포인트 로드 시간은 아래 새 학습 시간에 포함하지 않는다.",
              "PCA 사전 계산 경과 시간은 별도로 측정하지 않았다.", "",
              "| 조건 | 관찰 조건 | 전체 / 학습 파라미터 | 새 학습 초 평균 | 상속 학습 초 평균 | 새 / 상속 steps |",
              "|---|---|---:|---:|---:|---:|"]
    for arm, label in LABELS.items():
        for protocol in ("scattered", "parent_blocked"):
            row = table.loc[(protocol, arm)]
            runs = per_seed[(per_seed.protocol == protocol) & (per_seed.arm == arm)]
            steps = f"{int(runs.new_optimizer_steps.iloc[0]):,} / {int(runs.inherited_optimizer_steps.iloc[0]):,}"
            name = "산포" if protocol == "scattered" else "부모 차단"
            parameters = f"{int(row.parameters):,} / {int(row.trainable_parameters):,}"
            lines.append(f"| {label} | {name} | {parameters} | {row.new_training_seconds_mean:.1f} | {row.inherited_training_seconds_mean:.1f} | {steps} |")
    lines += ["", "## 검증과 해석 범위", "",
              f"- 실행 전 단위 테스트 {verification['unit_tests_passed_before_training']}개 통과.",
              f"- 학습 이력 {verification['checked_training_epochs']:,} epochs, 질의 파일 {verification['checked_query_files']:,}개 검사.",
              f"- 잔차 모델 {verification['frozen_residual_bases_verified']}개의 고정 기준이 원본 체크포인트와 일치했다.",
              f"- PCA head {verification['fixed_pca_heads_verified']}개의 기저·평균이 변경되지 않았다.",
              f"- 고정 기준의 슬라이드별 질의 파일 {verification['frozen_gate_query_files_recombined_from_sources']}개를 원본 MLP 오차와 대조했다.",
              f"- 대표 체크포인트 {len(verification['checkpoint_replays'])}개의 저장 예측을 다시 계산해 일치시켰다.",
              "- 고정한 이전·현재 코드 SHA256, 적합 전용 통계량, 같은 관찰·질의를 검사했다.",
              "- **같은 개발 검증 44장이 이미 설계와 이전 분석에 사용됐다. 독립 검증 성능이 아니다.**",
              "- 공개 환자 ID가 없어 환자 단위 독립성은 확인하지 못했다.",
              "- 좌표 제거는 xy와 고정 배율/FOV를 포함한 인코더 전체를 끈다. 순수 xy 효과가 아니다.",
              "- 특징 오차 감소가 작은 병변 보존을 보장하지 않는다. 암 정보·병변 탐색·분할은 별도 검증이 필요하다.",
              "- 공식 테스트 129장과 병변 정답 마스크는 사용하지 않았다.", "",
              "## 산출물", "",
              "- [실험 요약 JSON](../runs/experiments/refinement_v1/summary.json)",
              "- [시드별 원자료](../runs/experiments/refinement_v1/per_seed_results.csv)",
              "- [체크포인트·출처 검증](../runs/experiments/refinement_v1/verification.json)",
              "- [MSE 그림 PNG](../runs/experiments/refinement_v1/feature_error_comparison.png)",
              "- [MSE 그림 PDF](../runs/experiments/refinement_v1/feature_error_comparison.pdf)",
              "- [짝지은 차이 그림](../runs/experiments/refinement_v1/paired_error_differences.pdf)",
              "- [잔차·PCA 구현](../pmf/refinement.py)",
              "- [실행기](../experiments/refinement.py)", ""]
    target = ROOT / "docs/pmf_refinement_results_2026-11-16.md"
    target.write_text("\n".join(lines))
    print(str(target))


if __name__ == "__main__":
    main()
