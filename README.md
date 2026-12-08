# Cross-Scale Spatial-Token Predictive Sampling for Budget-Constrained Micrometastasis Detection in Whole-Slide Images

Official implementation for **"Cross-Scale Spatial-Token Predictive Sampling for Budget-Constrained Micrometastasis Detection in Whole-Slide Images"** (submitted to *Computer Methods and Programs in Biomedicine*).

**Authors:** Dongbeen Jeon<sup>a</sup>, Youngrok Kim<sup>a</sup>, Jaehyung Choi<sup>b</sup>, Minji Jeong<sup>a</sup>, Joonhyung Im<sup>a</sup>, Kyoungyee Kim<sup>c</sup>, and Hee-Cheol Kim<sup>c,*</sup>  
<sup>a</sup> Department of Computer Engineering, Inje University, Gimhae 50834, South Korea  
<sup>b</sup> Department of AI Convergence Robotics, Inje University, Gimhae 50834, South Korea  
<sup>c</sup> Department of AI & Software, Inje University, Gimhae 50834, South Korea  
<sup>*</sup> Corresponding author (`heeki@inje.ac.kr`)

---

## Overview

Gigapixel whole-slide images (WSIs) contain tens of thousands of 20× tiles, yet breast sentinel lymph node micrometastases (0.2–2.0 mm) often occupy < 0.1% of tissue area. Under strict 20× observation budgets (1%–10%), conventional 5× selectors suffer from two structural bottlenecks:

1. **Intra-parent spatial dilution**: global pooling over a 512 µm 5× parent tile averages 1–2 tumor-bearing quadrants with 14–15 normal quadrants and discards sub-tile coordinates.
2. **Uncapped top-*k* saturation**: decoding all 16/16 child 20× tiles inside top-ranked parents exhausts tight budgets before reaching lower-ranked micrometastases.

Our framework introduces:

- **4×4 Spatial-Token Predictive Morphology Field (ST-PMF)**: reuses pre-pooling spatial token maps (14×14 / 7×7) already produced during the single 5× backbone pass (zero additional backbone FLOPs) via adaptive pooling onto the 4×4 child layout, predicting sub-tile diagnostic risk and auxiliary 20× morphology (~0.9M auxiliary parameters).
- **Sub-Tile Targeted Capped Sampling (`Static cap=2` & `Probe-then-Confirm`)**: pairs ST-PMF sub-tile child scores with per-parent probing caps (*k* = 2, covering up to 8× more parent regions than uncapped 16/16 reading), either in a single non-iterative batch (`Static cap=2`, recommended default for mixed slides and 5%–10% budgets) or with verifier-gated iterative deepening (*v*(*z<sub>i</sub>*) ≥ τ<sub>99.99</sub>), cutting total encoded tiles by ~89% at a 2% 20× budget.
- **Auxiliary False-Positive Suppression**: clamps negative training slide diagnostic targets (*Y*<sub>slide</sub> = 0) with zero extra pixel masks.

---

## Summary of Main Results (2% High-Resolution Budget)

### 1. Locked FP32 Confirmatory Pathway (`max_peaks = 128`, Tables 1 & 5)

| Cohort (Lesions) | Comparison | Backbone | Baseline FROC | ST-PMF PC FROC | Δ [95% Bootstrap CI] |
|---|---|---|---:|---:|---:|
| External CAMELYON17 All-110 (131) | vs. Direct 5× | CTransPath | 0.3244 | **0.5267** | **+0.2023** [+0.125, +0.302] |
| External CAMELYON17 All-110 (131) | vs. Direct 5× | Phikon-v2 | 0.3651 | **0.6794** | **+0.3142** [+0.220, +0.405] |
| External CAMELYON17 All-110 (131) | vs. No-Spatial (parity) | CTransPath | 0.3969 | **0.5267** | **+0.1298** [+0.056, +0.217] |
| External CAMELYON17 All-110 (131) | vs. No-Spatial (parity) | Phikon-v2 | 0.4720 | **0.6794** | **+0.2074** [+0.116, +0.294] |
| Official CAMELYON16 Test-129 (226) | vs. Direct 5× | CTransPath | 0.3754 | **0.4639** | **+0.0885** [+0.047, +0.146] |
| Official CAMELYON16 Test-129 (226) | vs. Direct 5× | Phikon-v2 | 0.3363 | **0.4794** | **+0.1431** [+0.080, +0.233] |
| Official CAMELYON16 Test-129 (226) | vs. No-Spatial (parity) | CTransPath | 0.3569 | **0.4639** | **+0.1069** [+0.060, +0.171] |
| Official CAMELYON16 Test-129 (226) | vs. No-Spatial (parity) | Phikon-v2 | 0.3702 | **0.4794** | **+0.1091** [+0.061, +0.177] |
| Official CAMELYON16 Micro+Neg (69) | vs. Direct 5× | CTransPath | 0.4179 | **0.5604** | **+0.1425** [+0.057, +0.270] |
| Official CAMELYON16 Micro+Neg (69) | vs. Direct 5× | Phikon-v2 | 0.2923 | **0.5894** | **+0.2971** [+0.198, +0.422] |
| Official CAMELYON16 Micro+Neg (69) | vs. No-Spatial (parity) | CTransPath | 0.3986 | **0.5604** | **+0.1618** [+0.056, +0.291] |
| Official CAMELYON16 Micro+Neg (69) | vs. No-Spatial (parity) | Phikon-v2 | 0.3671 | **0.5894** | **+0.2222** [+0.110, +0.360] |

*Note:* All paired 95% CIs above exclude zero (10,000 resamples; challenge-group cluster bootstrap on CAMELYON17, class-stratified slide bootstrap on CAMELYON16). Lifting greedy NMS `max_peaks` from 128 to 2048 leaves pure micrometastasis cohorts unchanged (`0.000` delta) and shifts 2%-budgeted policies on mixed `All-129` by at most `+0.018` FROC.

### 2. Unified BF16 Three-Verifier Progression (Uncapped NMS `max_peaks = 2048`, Table 3)

All ST-PMF selectors transfer **frozen without retraining** (`5m → 71m` / `5m → FT`) onto progressively stronger 20× verifiers trained strictly on CAMELYON16 Train-172:

| Cohort (Lesions) | Verifier | Backbone | 2% ST-PMF PC | 2% ST-PMF Static cap=2 (0% Morton) | 100% Full Scan | Cap=2 Retention |
|---|---|---|---:|---:|---:|---:|
| CAMELYON17 All-110 (131) | 5-Mask Linear | CTransPath / Phikon-v2 | 0.545 / 0.676 | 0.511 / 0.654 | 0.503 / 0.679 | 101.8% / 96.3% (n.s.) |
| CAMELYON17 All-110 (131) | 71-Mask Linear | CTransPath / Phikon-v2 | 0.682 / 0.684 | 0.642 / 0.721 | 0.648 / 0.753 | 99.2% / 95.8% (n.s.) |
| CAMELYON17 All-110 (131) | Fine-Tuned (`FT`) | CTransPath / Phikon-v2 | **0.754 / 0.693** | **0.734 / 0.691** | 0.758 / 0.730 | **96.8% / 94.6%** (n.s.) |
| CAMELYON16 All-129 (226) | 5-Mask Linear | CTransPath / Phikon-v2 | 0.459 / 0.482 | **0.516 / 0.585** | 0.572 / 0.682 | 90.2% / 85.7% |
| CAMELYON16 All-129 (226) | 71-Mask Linear | CTransPath / Phikon-v2 | 0.533 / 0.511 | **0.617 / 0.594** | 0.667 / 0.736 | 92.5% / 80.8% |
| CAMELYON16 All-129 (226) | Fine-Tuned (`FT`) | CTransPath / Phikon-v2 | 0.578 / 0.547 | **0.672 / 0.619** | 0.768 / 0.794 | **87.5% / 77.9%** |

*Notes:* `PC` rows use the pre-specified 40%-Morton schedule for 5-Mask/71-Mask and 0%-Morton for Fine-Tuned, matching Table 3 of the manuscript. On `All-129` under `FT`, `Static cap=2` retention rises to **93.3% / 86.9%** at 5% budget and **97.8% / 91.1%** at 10%. On `Micro+Neg` under `FT` (Full Scan `0.775 / 0.841`), 2% `PC (0%)` reaches `0.725` on CTransPath (Δ = −0.051 [−0.113, +0.021], n.s.) and `0.713` on Phikon-v2 (Δ = −0.128 [−0.232, −0.029]).

### 3. Published Baselines & Measured Hardware Runtime (BF16 Pathway, Tables 2 & 4)

- **Five Published Selective-Sampling & Weakly Supervised MIL Baselines (0% Morton)**: Trained strictly on CAMELYON16 Train-172 slide labels with Dev-78 early stopping—**Attention-Sampling (ATS, ICML 2019)**, **Gated ABMIL (ICML 2018)**, **CLAM-SB (Nature BME 2021; official `vendor/clam_sb/model_clam.py`)**, **DSMIL (CVPR 2021)**, and **ZoomMIL (ECCV 2022)** (ABMIL, DSMIL, ZoomMIL, and thumbnail-CNN ATS are faithful PyTorch re-implementations). External `All-110` 5× bag AUROCs are `0.792–0.812` on CTransPath (`0.776–0.800` on `All-129`) and `0.544–0.631` on 1024-d Phikon-v2 (`0.673–0.792` on `All-129`). Under the sparse 5-mask verifier on CTransPath `All-110`, 3/8 MIL comparisons span zero for `PC (0%)` and 6/8 span zero for `Static cap=2 (0%)` (all 8/8 point estimates positive); under the **fine-tuned verifier (`FT`)**, 2% `ST-PMF Static cap=2 (0%)` beats **all 9 baselines across all 6 dataset-by-backbone benchmarks (54/54 paired 95% CIs > 0)** and on `All-129` (`0.672 / 0.619`) beats every baseline even at a 5× larger **10% budget** (7 published variants: `0.410–0.588` CT, `0.317–0.505` Ph; `71-Mask Direct 5×`: `0.572–0.608` CT, `0.532–0.573` Ph).
- **Measured End-to-End GPU & CPU Runtime**:
  - **Matched 8-Worker H100 GPU Server (30 stratified WSIs)**: Full Scan `11.55–12.60 s/WSI` vs. 1%–2% ST-PMF `3.52–5.53 s/WSI` (ratio of medians **2.1–3.5×**, median per-slide speedup **2.3–3.9×**); single-pass `Static cap=2` stays **1.49–1.55× faster** than Full Scan even at 10% (`7.73–8.14 s`).
  - **16-Thread CPU Workstation, No GPU (10 stratified WSIs, CTransPath)**: Full Scan median `245.6 s/WSI` (`[169.8–417.2 s]`) vs. ST-PMF `Static cap=2` `15.4–18.4 s` (**13.4–16.0× faster**) and `Probe-Confirm` `15.7–19.1 s` (**12.8–15.6× faster**).

### 4. Key Audited Summary CSVs ([`manifests/results/`](manifests/results/))

| Paper Reference (CMPB) | Audited CSV File |
|---|---|
| Table 1 & Fig. 2 / Fig. S1 (CAMELYON17 FP32 + No-Spatial parity CIs) | [`cam17_ext110_ctranspath_fp32.csv`](manifests/results/cam17_ext110_ctranspath_fp32.csv), [`cam17_ext110_phikon_v2_fp32.csv`](manifests/results/cam17_ext110_phikon_v2_fp32.csv), [`cam17_nospatial_parity_ci.csv`](manifests/results/cam17_nospatial_parity_ci.csv) |
| Table 2 (0%-Morton, 5 published baselines, Static cap vs. PC) | [`published_baselines_comparison.csv`](manifests/results/published_baselines_comparison.csv), [`abmil_signed_inst_audit.csv`](manifests/results/abmil_signed_inst_audit.csv), [`morton0_fair_control.csv`](manifests/results/morton0_fair_control.csv), [`gating_vs_static_cap.csv`](manifests/results/gating_vs_static_cap.csv) |
| Table 3 (Three-verifier progression, `max_peaks = 2048`) | [`verifier_progression_max2048_audit.csv`](manifests/results/verifier_progression_max2048_audit.csv), [`ft_verifier_benchmark.csv`](manifests/results/ft_verifier_benchmark.csv) |
| Table 4 (H100 GPU & 16-thread CPU runtime) | [`runtime_30wsi_h100_with_cap2.csv`](manifests/results/runtime_30wsi_h100_with_cap2.csv), [`runtime_10wsi_cpu16_ctranspath.csv`](manifests/results/runtime_10wsi_cpu16_ctranspath.csv) |
| Table 5 & Fig. 5 (Official CAMELYON16 Test-129 FP32) | [`official_test129_summary.csv`](manifests/results/official_test129_summary.csv) |
| Supplementary Tables S2–S6 (Factorial, 7-policy, Reach, Size/Failure, NMS audit) | [`factorial_12_with_ci.csv`](manifests/results/factorial_12_with_ci.csv), [`ext110_baselines_phikon_v2.csv`](manifests/results/ext110_baselines_phikon_v2.csv), [`reach_vs_fp_decomposition.csv`](manifests/results/reach_vs_fp_decomposition.csv), [`unified_2pct_size_and_fail.csv`](manifests/results/unified_2pct_size_and_fail.csv), [`nms_maxpeaks_audit.csv`](manifests/results/nms_maxpeaks_audit.csv) |

SHA-256 lock manifests are stored in [`manifests/protocol_lock.json`](manifests/protocol_lock.json).

---

## Repository Structure

```text
.
├── pmf/                                      # Core library
│   ├── spatial_pmf.py                        # 4x4 Spatial-Token Predictive Morphology Field (ST-PMF)
│   ├── probe_confirm.py                      # Probe-then-Confirm & Static cap=k sampling policies
│   ├── selection.py                          # Morton coverage order, round sizes, & 5x parent selection
│   ├── encoder.py                            # CTransPath Swin-Tiny loader
│   ├── phikon.py                             # Phikon-v2 DINOv2 ViT-L/16 spatial token extractor
│   ├── lesion_evaluation.py                  # Lesion-level 6-point FROC, NMS peaks, & patient bootstrap
│   └── wsi.py                                # Multi-scale WSI tissue grid & OpenSlide tile dataset
├── experiments/                              # One runnable script per pipeline stage (python3 -m experiments.<name>)
│   │   # --- Data preparation ---
│   ├── prepare_camelyon16_splits.py          # Frozen 216/54 development split (official test stays sealed)
│   ├── extract_ctranspath_features.py        # 5x & 20x CTransPath tile features of the development slides
│   ├── prepare_fit_holdout_split.py          # 172/44 fit/holdout split & fit-only feature statistics
│   ├── prepare_mask_labels.py                # Tile-level tumor labels from the CAMELYON16 reference masks
│   ├── fit_linear_rankers.py                 # Annotation panels, linear 5x rankers, & 5-mask 20x verifier
│   ├── prepare_camelyon17_cohort34.py        # CAMELYON17 Cohort-34 (selection & checksum-verified download)
│   ├── prepare_camelyon17_test54.py          # CAMELYON17 Test-54 (CAMELYON+ labels & XML annotations)
│   ├── prepare_camelyon17_cohort22.py        # CAMELYON17 Cohort-22 (group-disjoint from the two above)
│   │   # --- Feature extraction & ST-PMF training ---
│   ├── extract_ctranspath_spatial_tokens.py  # 5x spatial token extraction (CTransPath)
│   ├── train_stpmf_ctranspath.py             # ST-PMF training with auxiliary FP-suppression & Dev-78 evaluation
│   ├── extract_phikon_features.py            # Phikon-v2 feature & spatial token extraction
│   ├── train_stpmf_phikon.py                 # Phikon-v2 ST-PMF training & Dev-78 evaluation
│   │   # --- Confirmatory evaluation (locked FP32 pathway) ---
│   ├── eval_camelyon17_ctranspath.py         # Frozen CTransPath external CAMELYON17 evaluation
│   ├── eval_camelyon17_phikon.py             # Frozen Phikon-v2 external CAMELYON17 evaluation
│   ├── eval_selection_baselines.py           # 7-policy comparison on CAMELYON17 All-110
│   ├── eval_camelyon16_test.py               # Single-shot locked Official CAMELYON16 Test-129 evaluation
│   │   # --- Ablations, baselines, & audits (unified BF16 pathway) ---
│   ├── ablation_dev78.py                     # 12/12 factorial, 3-seed, Morton sweep, tau, & Oracle ablations
│   ├── eval_fullscan_71mask.py               # 100% Full-Scan caches & 71-mask verifier transfer
│   ├── audit_capping_and_transfer.py         # 0%-Morton, Static cap vs. PC, 71-mask CIs, & 5-stage failure audit
│   ├── baseline_abmil.py                     # Learned 5x gated ABMIL baseline & reach-vs-threshold decomposition
│   ├── audit_abmil_cap2_parity.py            # Signed ABMIL logits, 71-mask Static cap=2, & CAM17 No-Spatial parity CIs
│   ├── baselines_published.py                # ATS (ICML'19), CLAM-SB, DSMIL, & ZoomMIL (ECCV'22) benchmarks
│   ├── finetuned_verifier.py                 # End-to-end fine-tuned 20x verifiers (FT-CTransPath/Phikon-v2) & NMS audits
│   │   # --- Runtime ---
│   ├── runtime_gpu.py                        # Matched 8-worker OpenSlide + H100 30-WSI runtime benchmark
│   ├── runtime_cap2_cpu.py                   # Measured H100 Static cap=2 (30 WSIs) & 16-thread CPU (10 WSIs) runtime
│   │   # --- Shared helpers (imported by the scripts above) ---
│   ├── common.py                             # Paths, development manifests, feature statistics, & file helpers
│   ├── annotations.py                        # Reference lesions from tumor masks & CAMELYON+ XML polygons
│   ├── probes.py                             # Linear probes (logistic fit & frozen linear scoring)
│   ├── froc.py                               # Bootstrap weights & FROC operating points
│   ├── slide_io.py                           # Threaded on-demand tile reading
│   ├── spatial_tokens.py                     # Spatial-token statistics & per-slide tensors
│   └── stpmf_variants.py                     # ST-PMF variant training for the factorial ablation
├── data/manifests/                           # Official CAMELYON16 split manifests (development & sealed test)
├── manifests/                                # SHA-256 protocol lock and audited paper summary CSVs
├── tools/                                    # Dataset download and MD5 verification utilities
├── tests/                                    # Unit tests (pytest)
└── vendor/                                   # Third-party reference model wrappers (CTransPath, official CLAM-SB)
```

---

## Installation

Python ≥ 3.10, PyTorch ≥ 2.5, OpenSlide (`openslide-python` + system `libopenslide`), `h5py`, `scikit-learn`, `scikit-image`, `scipy`, `pandas`, `opencv-python`, `timm`, and `transformers` are required for full WSI experiments.

```bash
python3 -m venv .venv_wsi
source .venv_wsi/bin/activate
pip install -e ".[test]"
pip install openslide-python h5py pillow numpy scipy pandas scikit-learn scikit-image opencv-python \
    torchvision requests openpyxl transformers timm==0.5.4
```

Run synthetic unit tests (no WSI files or pretrained weights required):

```bash
pytest -q
```

---

## Datasets and Pretrained Backbones

1. **CAMELYON16** (270 development WSIs, 129 official test WSIs): Publicly available via [AWS Open Data Registry](https://registry.opendata.aws/camelyon/) (`s3://camelyon-dataset/CAMELYON16/`). Use `tools/camelyon16_data.py` to prepare and MD5-verify downloads into `data/raw/camelyon16/`.
2. **CAMELYON17 & CAMELYON+** (110 external evaluation WSIs across 5 centers): Publicly available via the [CAMELYON17 Grand Challenge](https://camelyon17.grand-challenge.org/) and [CAMELYON+ annotations](https://doi.org/10.57760/sciencedb.16442). The `experiments.prepare_camelyon17_*` scripts freeze the three cohorts and download the checksum-verified WSIs and annotations.
3. **Frozen Backbones**:
   - **CTransPath** (Swin-Tiny, 768-d): download official `ctranspath.pth` to `weights/ctranspath/ctranspath.pth` (see [`vendor/ctranspath/README.md`](vendor/ctranspath/README.md)).
   - **Phikon-v2** (DINOv2 ViT-Large/16, 1024-d): loaded via Hugging Face (`owkin/phikon-v2`).

---

## Reproducing Key Experiments

All scripts are run from the repository root. Intermediate caches are written to `runs/experiments/` and `data/` (both git-ignored).

```bash
# 0. Data preparation (after downloading CAMELYON16 with tools/camelyon16_data.py and the CTransPath weights)
python3 -m experiments.prepare_camelyon16_splits
python3 -m experiments.extract_ctranspath_features --device cuda:0
python3 -m experiments.prepare_fit_holdout_split
python3 -m experiments.prepare_mask_labels
python3 -m experiments.fit_linear_rankers
python3 -m experiments.prepare_camelyon17_cohort34
python3 -m experiments.prepare_camelyon17_test54 prepare
python3 -m experiments.prepare_camelyon17_test54 download
python3 -m experiments.prepare_camelyon17_cohort22 prepare
python3 -m experiments.prepare_camelyon17_cohort22 download

# 1. CTransPath 5x spatial token extraction & ST-PMF training (Dev-78)
python3 -m experiments.extract_ctranspath_spatial_tokens
python3 -m experiments.train_stpmf_ctranspath

# 2. Phikon-v2 feature extraction & ST-PMF training (Dev-78)
python3 -m experiments.extract_phikon_features
python3 -m experiments.train_stpmf_phikon

# 3. Frozen external validation on CAMELYON17 (110 WSIs, locked FP32 pathway)
python3 -m experiments.eval_camelyon17_ctranspath
python3 -m experiments.eval_camelyon17_phikon
python3 -m experiments.eval_selection_baselines

# 4. Single-shot locked confirmatory evaluation on Official CAMELYON16 Test-129 (FP32)
python3 -m experiments.eval_camelyon16_test

# 5. Factorial, 3-seed, Full-Scan, 71-mask transfer, & ABMIL / parity audits
python3 -m experiments.ablation_dev78
python3 -m experiments.eval_fullscan_71mask
python3 -m experiments.audit_capping_and_transfer
python3 -m experiments.baseline_abmil
python3 -m experiments.audit_abmil_cap2_parity

# 6. Five published selective-sampling / MIL baselines (ATS, CLAM-SB, DSMIL, ZoomMIL)
python3 -m experiments.baselines_published run-all

# 7. End-to-end fine-tuned 20x verifiers (FT-CTransPath & FT-Phikon-v2) & uncapped-NMS audits
python3 -m experiments.finetuned_verifier prepare-patches --gpu 0 --workers 16
python3 -m experiments.finetuned_verifier train --backbone ctranspath --gpu 0 --epochs 8
python3 -m experiments.finetuned_verifier train --backbone phikon_v2 --gpu 0 --epochs 8
python3 -m experiments.finetuned_verifier score --backbone ctranspath --dataset cam16_negfit101 --gpu 0
python3 -m experiments.finetuned_verifier score --backbone ctranspath --dataset cam17_ext110 --gpu 0
python3 -m experiments.finetuned_verifier score --backbone ctranspath --dataset cam16_test129 --gpu 0
python3 -m experiments.finetuned_verifier score --backbone phikon_v2 --dataset cam16_negfit101 --gpu 0
python3 -m experiments.finetuned_verifier score --backbone phikon_v2 --dataset cam17_ext110 --gpu 0
python3 -m experiments.finetuned_verifier score --backbone phikon_v2 --dataset cam16_test129 --gpu 0
python3 -m experiments.finetuned_verifier eval-all --gpu 0
python3 -m experiments.finetuned_verifier audit-max2048

# 8. Measured H100 GPU (30 WSIs) & 16-thread CPU workstation (10 WSIs) runtime
python3 -m experiments.runtime_gpu
python3 -m experiments.runtime_cap2_cpu
```

---

## Funding, Acknowledgments & AI Usage Disclosure

This research was supported by the MSIT (Ministry of Science and ICT), Korea, under the National Program for Excellence in SW, supervised by the IITP (Institute of Information & Communications Technology Planning & Evaluation) in 2022 (2022-0-01091, 1711175863).

**AI-Assisted Technologies Disclosure:** During preparation of the accompanying manuscript and repository, Google Gemini, OpenAI Codex, and Anthropic Claude were used to assist with LaTeX writing and formatting, language editing, and auxiliary scripting. All experimental protocols, verification pipelines, numerical audits, and scientific conclusions were reviewed and validated by the authors, who take full responsibility for the work.

## License

This project is released under the [MIT License](LICENSE). Third-party files under `vendor/` retain their respective original licenses.
