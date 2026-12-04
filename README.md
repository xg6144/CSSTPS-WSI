# Cross-Scale Spatial-Token Predictive Sampling for Budget-Constrained Micrometastasis Detection in Whole-Slide Images

Official implementation for **"Cross-Scale Spatial-Token Predictive Sampling for Budget-Constrained Micrometastasis Detection in Whole-Slide Images"** (submitted to *Biomedical Signal Processing and Control*).

**Authors:** Dongbeen Jeon$^a$, Youngrok Kim$^a$, Jaehyung Choi$^b$, Minji Jeong$^a$, Joonhyung Im$^a$, Kyoungyee Kim$^c$, Hee-Cheol Kim$^{c,*}$  
$^a$ Department of Computer Engineering, Inje University, Gimhae 50834, South Korea  
$^b$ Department of AI Convergence Robotics, Inje University, Gimhae 50834, South Korea  
$^c$ Department of AI \& Software, Inje University, Gimhae 50834, South Korea  
$^*$ Corresponding author (`heeki@inje.ac.kr`)

---

## Overview

Gigapixel whole-slide images (WSIs) contain tens of thousands of $20\times$ tiles, yet sentinel lymph node micrometastases ($0.2$–$2.0\text{ mm}$) often occupy $<0.1\%$ of tissue. Under strict $20\times$ observation budgets ($1\%$–$10\%$), conventional low-resolution selectors suffer from:

1. **Intra-parent spatial dilution**: global pooling over a $512\,\mu\text{m}$ $5\times$ parent tile averages 1–2 tumor-bearing quadrants with 14–15 normal quadrants.
2. **Uncapped top-$k$ saturation**: reading all 16/16 child $20\times$ tiles inside top-ranked parents exhausts tight budgets before reaching lower-ranked micrometastases.

Our framework introduces:
- **$4\times4$ Spatial-Token Predictive Morphology Field (ST-PMF)**: reuses pre-pooling spatial token maps ($14\times14$ / $7\times7$) already produced in the single $5\times$ pass (zero additional backbone FLOPs) via adaptive pooling onto the $4\times4$ child grid, predicting sub-tile diagnostic risk and auxiliary $20\times$ morphology ($\sim0.9\text{M}$ parameters).
- **Sub-Tile Targeted Capped Sampling (`Probe-then-Confirm` & single-pass `Static cap=2`)**: pairs ST-PMF sub-tile child scores with per-parent probing caps ($k=2$) and verifier-gated deepening ($v(z_i)\ge\tau_{99.99}$), cutting total encoded tiles by $\sim89\%$ at a $2\%$ $20\times$ budget.
- **Auxiliary False-Positive Suppression**: clamps negative training slide diagnostic targets ($Y_{\text{slide}}=0$) with zero extra pixel masks.

---

## Summary of Main Results (2% High-Resolution Budget)

### Locked FP32 Confirmatory Pathway (Direct $5\times$ vs. ST-PMF Probe-then-Confirm)

| Cohort (Lesions) | Backbone | Direct $5\times$ FROC | ST-PMF (Ours) FROC | $\Delta$ [95% Bootstrap CI] |
|---|---|---:|---:|---:|
| External CAMELYON17 All-110 (131) | CTransPath | 0.3244 | **0.5267** | **+0.2023** [+0.125, +0.302] |
| External CAMELYON17 All-110 (131) | Phikon-v2 | 0.3651 | **0.6794** | **+0.3142** [+0.220, +0.405] |
| External CAMELYON17 All-110 vs. No-Spatial | CTransPath / Phikon-v2 | 0.3969 / 0.4720 | **0.5267 / 0.6794** | **+0.1298** [+0.056, +0.217] / **+0.2074** [+0.116, +0.294] |
| Sealed CAMELYON16 Test-129 (226) | CTransPath | 0.3754 | **0.4639** | **+0.0885** [+0.047, +0.146] |
| Sealed CAMELYON16 Test-129 (226) | Phikon-v2 | 0.3363 | **0.4794** | **+0.1431** [+0.080, +0.233] |
| Sealed CAMELYON16 Micro+Neg (69) | CTransPath | 0.4179 | **0.5604** | **+0.1425** [+0.057, +0.270] |
| Sealed CAMELYON16 Micro+Neg (69) | Phikon-v2 | 0.2923 | **0.5894** | **+0.2971** [+0.198, +0.422] |

### Unified BF16 Post Hoc Pathway (ABMIL Baseline, Full-Scan Reference, 0%-Morton Controls, & Hardware Runtime)

- **Pure Top-$k$ (0% Morton) & Learned $5\times$ ABMIL Controls**: At 2% budget under 0% Morton, ST-PMF outperforms `Direct 5x (0%)` by **+0.113** (CTransPath) / **+0.298** (Phikon-v2) on CAMELYON17 All-110 and **+0.096** / **+0.188** on Official Test-129, and surpasses a learned weakly supervised `ABMIL 5x` baseline using signed instance logits (`ABMIL 5x Inst`) by **+0.184/+0.393** on CAMELYON17 and **+0.147/+0.288** on Official Test-129 (`+0.162/+0.351` and `+0.105/+0.254` even when capped at `cap=4`; raw unsigned `ABMIL 5x Attn` gains `+0.276/+0.550` and `+0.231/+0.324`; all 95% CIs $>0$), driven by nearly doubling lesion reach (`46.6% → 85.5%` CT; `44.3% → 80.2%` Ph).
- **Single-Pass `Static cap=2` vs. Iterative `Probe-then-Confirm`**: Single-pass `ST-PMF + Static cap=2` matches `Probe-then-Confirm` on pure micrometastasis cohorts and surpasses it on mixed macro+micro Official Test-129 (`0.510` / `0.580` under 5-mask and `0.599` / `0.590` under 71-mask verifiers at 0% Morton, retaining **101.7% / 93.1%** of 5-mask and **111.2% / 86.5%** of 71-mask 100% Full Scan, and **99.2% / 95.8%** of 71-mask Full Scan on CAMELYON17).
- **100% Full-Scan Reference & 71-Mask Verifier Upgrade**: At 2% budget, `Probe-then-Confirm` is statistically indistinguishable from 5-mask 100% Full Scan on CAMELYON17 (`0.545` vs. `0.503` CT; `0.676` vs. `0.679` Ph) and retains **91.6%/77.4%** (5-mask) and **98.4%/74.9%** (71-mask) on Official Test-129, while still beating `71-Mask Direct 5x` by **+0.128 to +0.298** (`Static cap=2`: **+0.085 to +0.335**) across both datasets and backbones.
- **Measured End-to-End GPU & CPU Runtime**:
  - **Matched 8-Worker H100 GPU (30 stratified WSIs)**: Full Scan `11.55–12.60 s/WSI` vs. ST-PMF at 1%–2% `3.52–5.53 s/WSI` (ratio of medians **2.1–3.5×**, median per-slide speedup **2.3–3.9×**); single-pass `Static cap=2` stays **1.49–1.55× faster** than Full Scan even at 10% (`7.73–8.14 s`).
  - **16-Thread CPU Workstation, No GPU (10 stratified WSIs, CTransPath)**: Full Scan median `245.6 s/WSI` (`[169.8–417.2 s]`) vs. ST-PMF `Static cap=2` `15.4–18.4 s` (**13.4–16.0× faster**) and `Probe-Confirm` `15.7–19.1 s` (**12.8–15.6× faster**).

Audited summary CSVs and the SHA-256 test lock manifest are included under [`manifests/`](manifests/).

---

## Repository Structure

```text
.
├── pmf/                        # Core library: ST-PMF model, Probe-then-Confirm, backbones, FROC evaluator
│   ├── spatial_pmf.py          # 4x4 Spatial-Token Predictive Morphology Field (ST-PMF)
│   ├── probe_confirm.py        # Probe-then-Confirm & Static cap=k sampling policies
│   ├── encoder.py              # CTransPath Swin-Tiny spatial token extractor
│   ├── phikon.py               # Phikon-v2 DINOv2 ViT-L/16 spatial token extractor
│   ├── lesion_evaluation.py    # Official CAMELYON16 6-point FROC & NMS evaluation
│   └── wsi.py                  # Multi-scale WSI tissue grid & OpenSlide I/O
├── experiments/                # End-to-end training, evaluation, ablation, and runtime scripts
│   ├── extract_spatial_low.py  # 5x spatial token extraction (CTransPath)
│   ├── spatial_pmf_fp_suppress.py  # ST-PMF training with auxiliary FP-suppression
│   ├── spatial_pmf_external.py # Frozen CTransPath external CAMELYON17 evaluation
│   ├── phikon_extract.py       # Phikon-v2 feature & spatial token extraction
│   ├── phikon_train_eval.py    # Phikon-v2 ST-PMF training & Dev-78 evaluation
│   ├── phikon_external.py      # Frozen Phikon-v2 external CAMELYON17 evaluation
│   ├── phase3_baselines.py     # 7-policy comparison on CAMELYON17 All-110
│   ├── phase4_cam16_test.py    # Single-shot locked Official CAMELYON16 Test-129 evaluation
│   ├── tmi_v3_dev_ablations.py # 12/12 factorial, 3-seed, Morton sweep, tau, & Oracle ablations
│   ├── tmi_v3_fullscan_ext_test.py # Unified BF16 100% Full-Scan & 71-mask transfer evaluation
│   ├── tmi_v4_master_audit.py  # 0%-Morton, Static cap vs. PC, 71-mask CIs, & 5-stage failure audit
│   ├── tmi_v4_runtime_30wsi.py # Matched 8-worker OpenSlide + H100 30-WSI runtime benchmark
│   ├── bspc_abmil_baseline.py  # Learned 5x gated ABMIL baseline & reach-vs-threshold decomposition
│   ├── bspc_rev2_audit.py      # Signed ABMIL logits, 71-mask Static cap=2, & CAM17 No-Spatial parity CIs
│   └── bspc_runtime_audit.py   # Measured H100 Static cap=2 (30 WSIs) & 16-thread CPU (10 WSIs) runtime
├── configs/                    # Base YAML configurations
├── data/manifests/             # Official CAMELYON16 split manifests (development & sealed test)
├── manifests/                  # SHA-256 protocol lock and audited paper summary CSVs
├── tools/                      # Dataset download and MD5 verification utilities
├── tests/                      # Unit tests (pytest)
└── vendor/                     # Third-party reference model wrappers (CTransPath, CLAM-SB)
```

---

## Installation

Python $\ge 3.10$, PyTorch $\ge 2.5$, OpenSlide (`openslide-python` + system `libopenslide`), `scikit-learn`, `scipy`, `pandas`, `timm`, `transformers`, and `PyYAML` are required for full WSI experiments.

```bash
python3 -m venv .venv_wsi
source .venv_wsi/bin/activate
pip install -e ".[test]"
pip install openslide-python pillow numpy scipy pandas scikit-learn transformers timm==0.5.4
```

Run synthetic unit tests (no WSI files or pretrained weights required):

```bash
pytest -q
python3 -m pmf.smoke --device cpu
```

---

## Datasets and Pretrained Backbones

1. **CAMELYON16** (270 development WSIs, 129 official test WSIs): Publicly available via [AWS Open Data Registry](https://registry.opendata.aws/camelyon/) (`s3://camelyon-dataset/CAMELYON16/`). Use `tools/camelyon16_data.py` to prepare and MD5-verify downloads into `data/raw/camelyon16/`.
2. **CAMELYON17 & CAMELYON+** (110 external evaluation WSIs across 5 centers): Publicly available via the [CAMELYON17 Grand Challenge](https://camelyon17.grand-challenge.org/) and [CAMELYON+ annotations](https://doi.org/10.57760/sciencedb.16442).
3. **Frozen Backbones**:
   - **CTransPath** (Swin-Tiny, 768-d): download official `ctranspath.pth` to `weights/ctranspath/ctranspath.pth` (see `vendor/ctranspath/README.md`).
   - **Phikon-v2** (DINOv2 ViT-Large/16, 1024-d): loaded via Hugging Face (`owkin/phikon-v2`).

---

## Reproducing Key Experiments

```bash
# 1. CTransPath 5x spatial token extraction & ST-PMF training (Dev-78)
python3 -m experiments.extract_spatial_low
python3 -m experiments.spatial_pmf_fp_suppress

# 2. Phikon-v2 feature extraction & ST-PMF training (Dev-78)
python3 -m experiments.phikon_extract
python3 -m experiments.phikon_train_eval

# 3. Frozen external validation on CAMELYON17 (110 WSIs, locked FP32 pathway)
python3 -m experiments.spatial_pmf_external
python3 -m experiments.phikon_external
python3 -m experiments.phase3_baselines

# 4. Single-shot locked confirmatory evaluation on Official CAMELYON16 Test-129 (FP32)
python3 -m experiments.phase4_cam16_test

# 5. Complete 2x2x3 factorial, 3-seed, Full-Scan, 71-mask transfer, ABMIL, & GPU/CPU runtime
python3 -m experiments.tmi_v3_dev_ablations
python3 -m experiments.tmi_v3_fullscan_ext_test
python3 -m experiments.tmi_v4_master_audit
python3 -m experiments.tmi_v4_runtime_30wsi
python3 -m experiments.bspc_abmil_baseline
python3 -m experiments.bspc_runtime_audit
```

---

## Funding & Acknowledgments

This research was supported by the MSIT (Ministry of Science and ICT), Korea, under the National Program for Excellence in SW, supervised by the IITP (Institute of Information \& Communications Technology Planning \& Evaluation) in 2022 (2022-0-01091, 1711175863).

## License

This project is released under the [MIT License](LICENSE). Third-party files under `vendor/` retain their respective original licenses.
