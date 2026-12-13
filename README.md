# Geometrically-Constrained 4-View Explainable Mammography Screening

**Parameter-Efficient Foundation Model Adaptation (DINOv3 & Mammo-FM) with Anatomical Cross-View Attention and Weakly-Supervised Lesion Localization**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Dataset: VinDr-Mammo](https://img.shields.io/badge/Dataset-VinDr--Mammo-0E7490)](https://physionet.org/content/vindr-mammo/1.0.0/)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981.svg)](LICENSE)

---

![System Architecture and Blind-Test Explainability Overview](figures/pipeline_dinov3_lora_xai.png)

---

## 1. Project Objective & Clinical Motivation

Screening mammography is inherently a **four-view geometric reasoning problem**: radiologists simultaneously cross-reference ipsilateral **Craniocaudal (CC)** and **Mediolateral Oblique (MLO)** projections to verify true 3D findings while comparing contralateral **Left vs. Right** breasts to detect subtle focal asymmetries. Standard single-view classifiers discard this anatomical structure, while fully supervised object detectors require costly pixel-level lesion annotations.

This project designs, implements, and rigorously benchmarks an end-to-end **four-view, geometry-constrained, multi-task deep learning framework** on **VinDr-Mammo** (`5,000` exams / `20,000` mammograms) that:

1. **Adapts generalist self-supervised vision foundation models (`DINOv3-ViT-B/16` & `DINOv3-ConvNeXt-B`)** to high-resolution mammography via lightweight **LoRA PEFT** and compares them in a strict **2×2 factorial design (`Architecture × Pretraining Domain`)** against a domain-specific medical foundation model (**`Mammo-FM` EfficientNet-B5**).
2. **Encodes mammographic 3D projection physics and bilateral symmetry directly into cross-attention** via **Ipsilateral Soft Banded AP-Slice Cross-Attention (`CC ↔ MLO`)** and **Contralateral Bilateral Asymmetry Fusion (`Left ↔ Right`)**.
3. **Learns native, per-class weakly-supervised lesion localization using breast-level labels alone** (zero bounding-box supervision during training), quantitatively audited against radiologist ground-truth lesion bounding boxes on the strictly locked official blind test set.

### Data-Driven Anatomical Motivation (Audited on VinDr-Mammo)
- **Ipsilateral Dual-View Complementarity**: Across all `967` abnormal breasts in VinDr-Mammo, `82.8%` (`801`) are visible on both CC and MLO, whereas **`17.2%` are visible in only a single view** (`14.5%` MLO-only, `2.7%` CC-only) — motivating joint CC–MLO reasoning.
- **Strong Unilateral Prior**: Among `481` patients with suspicious findings (`BI-RADS ≥ 4`), **`97.3%` (`468/481`) are unilateral** — providing strong statistical support for contralateral Left–Right comparison.

---

## 2. System Architecture

All backbone families feed into an identical downstream geometry-aware fusion and explainability head so that architectural, pretraining-domain, resolution, and PEFT effects are evaluated on a completely fair footing:

1. **Canonical Chest-Wall Alignment & Geometry-Safe Augmentation (`src/data/dataset.py`)**
   - Right-breast views (`R-CC`, `R-MLO`) are horizontally flipped so all four views share a canonical **chest-wall-left → nipple-right** Anterior–Posterior (AP) depth axis. Exact flip/coordinate metadata is preserved to invert heatmaps back onto native mammogram coordinates.
   - Augmentations are restricted to mild geometry-preserving transforms (`±5°` rotation, `±4%` translation, `0.95–1.05` scale, brightness/contrast jitter, Gaussian noise) so CC–MLO AP correspondence remains valid.

2. **Unified Multi-Family Backbone + PEFT Layer (`src/models/backbones.py`, `src/models/lorsa.py`)**
   - **`DINOv3-ViT-B/16`** (`facebook/dinov3-vitb16-pretrain-lvd1689m`): Explicitly strips `[CLS]` and 4 `[Register]` tokens to extract clean spatial patch maps; supports `frozen`, `lora` (`r=16, α=32` on the last 6 ViT blocks), and custom `lorsa` (dense low-rank + dynamically structured-sparse residual adaptation).
   - **`DINOv3-ConvNeXt-B`** (`facebook/dinov3-convnext-base-pretrain-lvd1689m`): Identical Meta DINOv3 SSL pretraining with a pure CNN inductive bias (`stride=32`); supports `frozen` and pointwise-convolution `lora` (`pointwise_conv1/2` across the last 12 blocks).
   - **`Mammo-FM` (`EfficientNet-B5`)** (`batmanLab/Mammo-FM`, upstream CLIP visual encoder `Mammo-FM_BatmanlabTrained_CLIP.tar` — **strictly avoiding downstream VinDr checkpoints to prevent leakage**): Supports `frozen` and `unfreeze_last_2_stages` (last 9 MBConv blocks `_blocks.30..38`).

3. **Spatial Adapter & Attention Pooling (`src/models/fusion.py`)**
   - Projects arbitrary backbone channel widths (`768` / `1024` / `2048`) to `D = 384` and aligns all feature maps onto a canonical **`48 × 28`** spatial grid using `SpatialAttentionPool2d` (preserving sharp focal microcalcifications when downsampling native `1520×912` ViT `95×57` maps), enriched with 2D sinusoidal + learnable positional, view (`CC`/`MLO`), and side (`L`/`R`) embeddings.

4. **Two-Stage Geometrically-Constrained Multi-View Fusion (`src/models/fusion.py`)**
   - **Stage 1 — Ipsilateral Soft Banded AP-Slice Cross-Attention (`CC ↔ MLO`)**: Queries at column $j$ (AP depth) attend only to columns $|c - j| \le \delta$ ($\delta = 3$) in the orthogonal view, reflecting 3D mammographic compression physics while reducing attention cost and preventing background overfitting.
   - **Stage 2 — Contralateral Bilateral Asymmetry Fusion (`Left ↔ Right`)**: Same-view `L-CC ↔ R-CC` and `L-MLO ↔ R-MLO` local-window cross-attention (`radius = 4`) combined with a gated signed-difference residual `[Z_L, Z_L − Attn(Z_L, Z_R)]` and a bilateral asymmetry margin loss.

5. **Class-Query Multi-Task Head & Native Spatial XAI (`src/models/heads.py`, `src/losses/multitask_loss.py`)**
   - 7 learnable clinical task queries attend over each breast's concatenated `[CC ‖ MLO]` spatial grid (`2 × 48 × 28 = 2,688` tokens):
     - **Core 4+1 Findings** (Asymmetric Loss): `Architectural_Distortion`, `Asymmetry_All` (`Asymmetry ∪ Focal ∪ Global`), `Mass`, `Suspicious_Calcification`, and `Any_Abnormality`.
     - **BI-RADS Head**: 5-class BI-RADS (label-smoothed class-weighted CE) + high-risk `BI-RADS ≥ 4` (Binary Focal Loss) + patient-level max pooling.
     - **Breast Density Head**: 4-class auxiliary probe (`A–D`).
   - Because each abnormality class has a dedicated query vector, the head's cross-attention weights directly yield **class-specific spatial activation maps** with zero post-hoc gradient overhead.
   - **Memory-Efficient 2-Stage Stepped Training**: Stage 1 warms up the fusion blocks and heads with a frozen backbone; Stage 2 reloads the best Stage 1 checkpoint and jointly refines PEFT/unfrozen layers with differential learning rates, `bf16` AMP, FlashAttention SDPA, gradient checkpointing, and gradient accumulation — keeping peak VRAM **`≤ 7.83 GB`** across all 9 models (and only **`3.11 GB`** for native `1520×912` ViT-B/16).

---

## 3. Key Experimental Findings

All 9 models and 13 zero-retraining ensemble combinations were evaluated on the **strictly locked official VinDr-Mammo blind test set** (`N = 1,000` patients / `2,000` breasts / `4,000` views; `354` abnormal views with `422` valid GT lesion boxes across `162` dual-view lesion breasts). Checkpoint selection and ensemble weight tuning used **Validation Fold 0 exclusively** (`1,011` training-split patients; zero test-set leakage).

![9 Single Models and 3-Family Ensembles Comparison Charts](figures/comparison_charts.png)

### Headline Benchmark Table (Locked Official Blind Test Set, `N = 1,000` Patients)

| Model / Ensemble | Backbone Family | Res | Train (M) | **Primary** | **Core4 AUC** | **AnyAbn (Spec@90%)** | **Mass** | **Calc (AP)** | **Asym** | **ArchDist** | **BI-RADS≥4 (Spec@90%)** | **PG** | **IoU@0.25** | **Class-PG** | **CV-PG** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E0`** Single-View | DINOv3-ViT Frozen | `768×448` | 1.45 | 0.8559 | 0.8438 | 0.8421 (42.5%) | 0.8471 | 0.9239 (0.676) | 0.7568 | 0.8472 | 0.8819 (54.8%) | 61.6% | 4.2% | 59.5% | — |
| **`E1-A`** Frozen Geo | DINOv3-ViT Frozen | `768×448` | 7.23 | 0.8444 | 0.8379 | 0.8306 (46.9%) | 0.8546 | 0.9211 (0.614) | 0.7096 | 0.8662 | 0.8647 (46.3%) | 52.8% | 11.3% | 46.5% | **63.0%** |
| **`E1-C`** LoRA Geo | DINOv3-ViT LoRA | `768×448` | 7.82 | 0.8519 | 0.8382 | 0.8452 (48.3%) | 0.8470 | 0.9000 (0.645) | 0.7368 | 0.8691 | 0.8722 (49.9%) | 53.4% | 33.6% | 43.1% | 56.8% |
| **`E2-C`** Unconstrained | DINOv3-ViT LoRA | `768×448` | 7.82 | 0.8410 | 0.8264 | 0.8359 (43.5%) | 0.8442 | 0.8730 (0.587) | 0.7669 | 0.8214 | 0.8607 (46.9%) | 60.5% | 20.1% | 26.1% | 55.6% |
| **`E4-A`** High-Res LoRA | DINOv3-ViT LoRA | `1520×912` | 7.82 | 0.8368 | 0.8411 | 0.8288 (50.4%) | 0.8208 | 0.9412 (0.660) | 0.7677 | 0.8346 | 0.8406 (43.6%) | 59.9% | 33.6% | 55.2% | 51.9% |
| **`E3-A1`** Frozen CNN | DINOv3-ConvNeXt Frz | `1520×912` | 7.33 | 0.8199 | 0.8110 | 0.8127 (42.4%) | 0.8046 | 0.9223 (0.627) | 0.7546 | 0.7625 | 0.8359 (45.6%) | 52.8% | 13.3% | 46.9% | 47.5% |
| **`E3-A2`** LoRA CNN | DINOv3-ConvNeXt LoRA | `1520×912` | 8.56 | 0.8459 | 0.8337 | 0.8393 (47.5%) | 0.8268 | 0.9218 (0.631) | 0.7690 | 0.8172 | 0.8647 (46.7%) | 55.9% | 24.3% | 47.4% | 48.2% |
| **`E3-B`** Medical Frz | Mammo-FM Frozen | `1520×912` | 7.72 | 0.8586 | 0.8487 | 0.8398 (46.5%) | 0.8139 | 0.9875 (0.846) | 0.7418 | 0.8517 | 0.8873 (59.5%) | 59.6% | 32.2% | 47.4% | 32.7% |
| **`E3-C`** Medical FT | Mammo-FM FT (9 blk) | `1520×912` | 27.17 | 0.8532 | 0.8460 | 0.8309 (43.4%) | 0.8111 | 0.9575 (0.813) | 0.7654 | 0.8499 | 0.8826 (58.0%) | 60.7% | 34.7% | 53.6% | 40.7% |
| **`E1-C + E3-A2`** *(prob_avg)* | **Pure DINOv3 (No Med Pretrain)** | Mixed | — | 0.8659 | 0.8495 | 0.8614 (54.0%) | 0.8478 | 0.9191 (0.670) | 0.7699 | 0.8611 | 0.8869 (55.3%) | 62.1% | 38.1% | 55.0% | — |
| **`E3-B+E3-C+E1-C+E4-A`** | 2-Family Quad (`logit_avg`) | Mixed | — | 0.8824 | 0.8758 | 0.8711 (**60.5%**) | 0.8597 | 0.9763 (0.814) | 0.7886 | 0.8787 | 0.9003 (64.3%) | **72.9%** | 51.1% | **68.0%** | — |
| **3-Family Triad** (`E3-B+E1-C+E3-A2`) | **Mammo-FM + ViT + ConvNeXt** (`logit_avg`) | Mixed | — | 0.8859 | 0.8728 | 0.8766 (56.4%) | 0.8581 | 0.9795 (0.806) | 0.7813 | 0.8724 | **0.9084** (68.3%*) | 71.8% | 47.5% | 57.8% | — |
| **3-Family All-Best (5 Models)** | **All 3 Families** (`logit_avg`) | Mixed | — | **0.8861** | 0.8771 | **0.8771** (60.0%) | **0.8625** | 0.9789 (0.803) | 0.7957 | 0.8713 | 0.9042 (69.9%) | 71.8% | **51.7%** | 64.9% | — |
| **3-Family All-Best (5 Models)** | **All 3 Families** (`val_pertask`) | Mixed | — | 0.8847 | **0.8801** | 0.8764 (59.9%) | 0.8541 | **0.9881** (0.833) | **0.7987** | **0.8794** | 0.8977 (64.8%) | 71.8% | **51.7%** | 64.9% | — |

*\*Under validation-tuned global weights `val_glob [0.4, 0.2, 0.4]`, the 3-Family Triad reaches **`71.0% Spec@90%Sens`** on `BI-RADS ≥ 4` (`+11.3%` over the best single model), and `0.9888` Calcification AUC under `val_pertask`.*  
Full 63-row ensemble tables, AP scores, and per-epoch histories are in [`docs/RESULTS.md`](docs/RESULTS.md) and [`results/ensemble/ensemble_summary.md`](results/ensemble/ensemble_summary.md).

### Five Core Scientific Takeaways

1. **Zero-Retraining 3-Family Ensembling Shatters Both Diagnostic & Localization Ceilings**:
   - Combining all three backbone families with **zero extra training** boosts `Primary Score` by **`+2.75%`** (`0.8586 → 0.8861`), `BI-RADS ≥ 4` AUROC to **`0.9084`** (`71.0% Spec@90%Sens`), and weakly-supervised **`IoU@0.25` from `34.7% → 51.7%`** (over half of all lesions localized at `≥ 0.25` IoU without a single training box).
   - Remarkably, ensembling **pure natural-image DINOv3 models (`E1-C ViT LoRA` + `E3-A2 ConvNeXt LoRA`, zero medical pretraining)** achieves **`Primary = 0.8659`**, surpassing the strongest domain-pretrained single model (`E3-B Mammo-FM`, `0.8586`).
2. **2×2 Factorial Disentanglement (`Architecture × Pretraining Domain`)**:
   - **Pretraining Domain Effect (`E3-B` vs `E3-A1`, both stride-32 CNNs at `1520×912`)**: Medical-pretrained `Mammo-FM` beats generalist `DINOv3-ConvNeXt-B` by **`+3.87%` Primary**, **`+6.52%` Calcification** (`0.9875 vs 0.9223`), and **`+18.9%` `IoU@0.25`** — proving the calcification advantage comes from mammography domain pretraining, not CNN inductive bias or pixel resolution alone.
   - **Architecture Effect (`E1-A` vs `E3-A1`, both frozen Meta DINOv3 SSL)**: ViT beats ConvNeXt by **`+2.45%` Primary**, **`+5.00%` Mass**, **`+10.37%` ArchDist**, and **`+15.5%` Cross-View Consistency (`CV-PG`: `63.0% vs 47.5%`)**.
   - **Monotonic Receptive-Field Law for Cross-View Consistency (`CV-PG`)**: `DINOv3-ViT (63.0% / 56.8%) > DINOv3-ConvNeXt 7×7 DWConv (47.5% / 48.1%) > Mammo-FM 3×3/5×5 MBConv (32.7% / 40.7%)`.
3. **PEFT LoRA Bridges the Natural→Medical Gap Across Both ViT and ConvNeXt**:
   - Adding `+1.23M` LoRA parameters to `DINOv3-ConvNeXt-B` (`E3-A2` vs `E3-A1`) lifted `Primary` by **`+2.60%`**, `BI-RADS ≥ 4` by `+2.88%`, `ArchDist` by `+5.47%` (`4.1×` AP), `Asymmetry` to **`0.7690`** (best single model), and `IoU@0.25` by **`+11.0%`**.
   - Adding `+0.59M` LoRA parameters to `DINOv3-ViT-B/16` (`E1-C` vs `E1-A`) achieved the highest single-model `Any_Abnormality` (`0.8452`) and `ArchDist` (`0.8691`) AUROC while **nearly tripling `IoU@0.25` (`11.3% → 33.6%`)**.
4. **Anatomical AP-Slice Constraints Prevent Semantic Collapse (`E1-C` vs `E2-C`)**:
   - Removing the `|x_CC − x_MLO| ≤ 3` geometric band degraded `Primary (-1.09%)`, `ArchDist (-4.77%)`, `Calc (-2.70%)`, `IoU@0.25 (-13.5%)`, and caused **`Class-Matched Pointing Game` to collapse by `-17.06%`** (`43.1% → 26.1%`).
5. **Constructive Spatial Interference & Morphological Specialization**:
   - Because all three families project onto the exact same canonical `48 × 28` grid, uncorrelated architecture-specific background peaks cancel out while true lesions reinforce (`PG: 60.7% → 72.9%`, `Class-PG: 55.2% → 68.0%`). Validation-tuned per-task weights automatically assign **`Mammo-FM` (`0.70`)** to microcalcifications, **`DINOv3-ViT` (`0.70`)** to architectural distortion, and **`DINOv3-ConvNeXt` (`0.60`)** to bilateral asymmetry.

---

## 4. Qualitative Explainability Showcase (Locked Blind Test Set)

All heatmaps below are rendered in **native un-flipped mammogram coordinates** from the locked blind test set (`Any_Abnormality` query). Green boxes denote radiologist ground-truth lesion annotations used **solely for evaluation**.

### Case 1 — Dual-View Microcalcifications (`Patient 014d843f`): Single Frozen ViT vs. 3-Family Ensemble
*Frozen DINOv3-ViT (`E1-A`) exhibits vertical background attention-sink artifacts; the 3-Family All-Best Ensemble eliminates background noise and produces simultaneous bullseyes inside both R-CC and R-MLO ground-truth boxes.*

| `E1-A` Frozen DINOv3-ViT (`768×448`) |
| :---: |
| ![E1-A Frozen ViT on Patient 014d843f](results/heatmaps/e1a_dinov3_frozen_geo/heatmap_00_014d843f.png) |
| **3-Family All-Best Ensemble (`Mammo-FM + DINOv3-ViT + DINOv3-ConvNeXt`)** |
| ![3-Family Ensemble on Patient 014d843f](results/heatmaps/ens_3family_all_best/heatmap_00_014d843f.png) |

### Case 2 — Dual-View Left Breast Mass (`Patient 0910d926`) & Right Breast Mass/Asymmetry (`Patient 0f19f51d`)
*Strong unilateral discrimination (`L p=0.65 vs R p=0.34`; `R p=0.84 vs L p=0.23`) with sharp dual-view localization inside both CC and MLO lesion boxes.*

| `Patient 0910d926` — 3-Family All-Best Ensemble (Left Breast Dual-View Mass) |
| :---: |
| ![3-Family Ensemble on Patient 0910d926](results/heatmaps/ens_3family_all_best/heatmap_06_0910d926.png) |
| **`Patient 0f19f51d` — 3-Family All-Best Ensemble (Right Breast Mass & Asymmetry)** |
| ![3-Family Ensemble on Patient 0f19f51d](results/heatmaps/ens_3family_all_best/heatmap_10_0f19f51d.png) |

Additional side-by-side single-model vs. ensemble heatmaps (`E1-A`, `E1-C`, `E3-A2`, `E3-C`, `E4-A`, and `ens_3family_all_best`) are browsable under [`results/heatmaps/`](results/heatmaps/).

---

## 5. Getting Started & Usage Instructions

### 5.1 Environment Installation

Requires **Python ≥ 3.10** and **PyTorch ≥ 2.4** (CUDA GPU recommended for training; CPU is sufficient for unit tests and result plotting).

```bash
# Clone the repository
git clone https://github.com/<your-username>/geo-multiview-mammo.git
cd geo-multiview-mammo

# Option A: Using pip
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Option B: Using uv
uv venv && source .venv/bin/activate
uv pip install -e ".[dev,data]"
```

### 5.2 Offline Unit Tests (Zero Dataset or GPU Required)

Verify all four fusion modes (`single_view`, `unconstrained_cross_attn`, `ap_slice_only`, `full_geo_bilateral`), Stage 1/Stage 2 gradient flow, `SpatialAttentionPool2d` downsampling, `LoRSALinear` straight-through gradients, multi-task losses, and localization metrics locally:

```bash
PYTHONPATH=. python tests/test_forward_shapes.py
# Or via pytest:
pytest tests/test_forward_shapes.py -v
```

### 5.3 Dataset Setup (VinDr-Mammo)

Due to clinical dataset licensing, raw VinDr-Mammo images and per-patient annotation CSVs are not redistributed in this repository.

1. **Download the preprocessed `1520×912` 8-bit PNG dataset & metadata CSV**:
   - Source: Kaggle [`shantanughosh/vindr-mammogram-dataset-dicom-to-png`](https://www.kaggle.com/datasets/shantanughosh/vindr-mammogram-dataset-dicom-to-png) (derived from [PhysioNet VinDr-Mammo](https://physionet.org/content/vindr-mammo/1.0.0/), requiring compliance with the dataset's data use agreement).
   - Place `vindr_detection_v1_folds.csv` under `data/vindr_detection_v1_folds.csv` and extract all `20,000` PNGs into `data/pngs/`.

2. **Generate the deduplicated 4-view exam manifest**:
   ```bash
   python -m src.data.manifest \
     --csv data/vindr_detection_v1_folds.csv \
     --out data/exam_manifest.json
   ```
   This automatically resolves three dataset pitfalls discovered during auditing:
   - Deduplicates multi-lesion rows (`20,486` CSV rows → `20,000` unique images → `5,000` patient exams) via logical `OR` label aggregation.
   - Flags and excludes the 1 incomplete exam (`dbca9d28baa3207b3187c4d07dc81a80`, missing `L-MLO`, normal training case), leaving `4,999` complete 4-view exams (`3,999` official `training` + `1,000` official `test`).
   - Clips out-of-bounds bounding boxes to `[0, 912] × [0, 1520]` and locks `split == "test"` strictly away from cross-validation folds.

3. *(Optional)* **Download via `kagglehub` & audit image dimensions / chest-wall orientation**:
   ```bash
   python scripts/prepare_data.py \
     --manifest data/exam_manifest.json \
     --work-dir data/vindr_prep \
     --skip-shards --skip-upload
   ```
   Aggregate dataset audit statistics from our full run are committed in [`results/data_audit_report.json`](results/data_audit_report.json) (`600/600` sampled PNGs verified `1520×912`, 8-bit grayscale `L`, `100%` `L_*` chest-wall-left and `100%` `R_*` chest-wall-right).

### 5.4 Pretrained Foundation Model Access

- **Meta DINOv3 (`facebook/dinov3-vitb16-pretrain-lvd1689m`, `facebook/dinov3-convnext-base-pretrain-lvd1689m`)**: Accept the gated model license on Hugging Face and export your token:
  ```bash
  export HF_TOKEN="hf_your_token_here"
  ```
- **Mammo-FM (`batmanLab/Mammo-FM`)**: `src/train.py` and `scripts/eval_ensemble.py` automatically download the upstream CLIP visual encoder (`Mammo-FM_BatmanlabTrained_CLIP.tar`) to `pretrained/mammo_fm_clip.tar` on first run via `huggingface_hub`.
- *(Optional)* Set `export WANDB_API_KEY="..."` for Weights & Biases logging, or pass `--no-wandb` to run completely offline.

### 5.5 Reproducing Single-Model Training Runs

First verify end-to-end data loading and VRAM on a 2-minute smoke test:

```bash
python -m src.train \
  --config configs/e1c_dinov3_lora_geo.yaml \
  --manifest data/exam_manifest.json \
  --image-dir data/pngs \
  --output-dir runs/_smoke_e1c \
  --smoke-test --no-wandb
```

Run any full experiment (automatically saves `best.pt`, `last.pt`, `metrics.jsonl`, `test_metrics.json`, `test_predictions.npz`, and `test_heatmaps/`):

```bash
python -m src.train \
  --config configs/e1c_dinov3_lora_geo.yaml \
  --manifest data/exam_manifest.json \
  --image-dir data/pngs \
  --output-dir runs/e1c_dinov3_lora_geo \
  --no-wandb
```

#### Experiment Config Reference (All 9 Trained Models + LoRSA Extension)

| Exp | Config Path | Backbone & Adaptation | Resolution | Batch (`mb×acc`) | Peak VRAM | L4 Time |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **`E0`** | [`configs/e0_dinov3_singleview.yaml`](configs/e0_dinov3_singleview.yaml) | DINOv3-ViT Frozen, Single-View | `768×448` | `8×2 = 16` | 1.66 GB | ~46 min |
| **`E1-A`** | [`configs/e1a_dinov3_frozen_geo.yaml`](configs/e1a_dinov3_frozen_geo.yaml) | DINOv3-ViT Frozen + Geo Bilateral | `768×448` | `8×2 = 16` | 3.21 GB | ~64 min |
| **`E1-C`** | [`configs/e1c_dinov3_lora_geo.yaml`](configs/e1c_dinov3_lora_geo.yaml) | DINOv3-ViT LoRA (last 6 blk) + Geo | `768×448` | `6×3 = 18` | 3.20 GB | ~87 min |
| **`E2-C`** | [`configs/e2c_dinov3_lora_unconstrained.yaml`](configs/e2c_dinov3_lora_unconstrained.yaml) | DINOv3-ViT LoRA, Unconstrained Ablation | `768×448` | `4×4 = 16` | 2.29 GB | ~71 min |
| **`E4-A`** | [`configs/e4a_dinov3_lora_geo_1520.yaml`](configs/e4a_dinov3_lora_geo_1520.yaml) | DINOv3-ViT LoRA + Geo (Native High-Res) | `1520×912` | `2×8 = 16` | 3.11 GB | ~6.8 hr |
| **`E3-A1`** | [`configs/e3a1_dinov3_convnext_frozen_geo.yaml`](configs/e3a1_dinov3_convnext_frozen_geo.yaml) | DINOv3-ConvNeXt-B Frozen + Geo | `1520×912` | `4×4 = 16` | 4.26 GB | ~2.8 hr |
| **`E3-A2`** | [`configs/e3a2_dinov3_convnext_lora_geo.yaml`](configs/e3a2_dinov3_convnext_lora_geo.yaml) | DINOv3-ConvNeXt-B LoRA (last 12 blk) + Geo | `1520×912` | `2×8 = 16` | 7.83 GB | ~4.1 hr |
| **`E3-B`** | [`configs/e3b_mammofm_frozen_geo.yaml`](configs/e3b_mammofm_frozen_geo.yaml) | Mammo-FM (EffNet-B5) Frozen + Geo | `1520×912` | `4×4 = 16` | 5.46 GB | ~4.1 hr |
| **`E3-C`** | [`configs/e3c_mammofm_ft_geo.yaml`](configs/e3c_mammofm_ft_geo.yaml) | Mammo-FM FT (last 9 MBConv blk) + Geo | `1520×912` | `2×8 = 16` | 4.53 GB | ~4.8 hr |
| *`E1-D`* | [`configs/e1d_dinov3_lorsa_geo.yaml`](configs/e1d_dinov3_lorsa_geo.yaml) | *Optional Extension: DINOv3-ViT LoRSA + Geo* | `768×448` | `6×3 = 18` | — | — |

To evaluate an existing checkpoint without retraining, append `--eval-only --resume runs/<exp_name>/best.pt`.

### 5.6 Zero-Retraining Multi-Family Ensemble Evaluation

Once the desired checkpoints (`runs/<exp_name>/best.pt`) are trained, run the strictly leakage-free ensemble evaluator (caches Val Fold 0 & Blind Test predictions + `48×28` spatial activation maps, computes `prob_avg`, `logit_avg`, `val_global`, and `val_pertask`, and renders blind-test ensemble heatmaps):

```bash
python scripts/eval_ensemble.py \
  --models e1a_dinov3_frozen_geo e1c_dinov3_lora_geo e3b_mammofm_frozen_geo \
           e3c_mammofm_ft_geo e4a_dinov3_lora_geo_1520 \
           e3a1_dinov3_convnext_frozen_geo e3a2_dinov3_convnext_lora_geo \
  --manifest data/exam_manifest.json \
  --image-dir data/pngs \
  --runs-root runs \
  --output-dir runs/ensemble_eval
```

### 5.7 Regenerating Summary Tables & Figures

```bash
# Regenerate Markdown benchmark summary from committed results
python scripts/compare_results.py \
  --runs-dir results/single_models \
  --out-md results/summary_table.md

# Regenerate the 3-panel SVG comparison figure (requires no GPU or dataset)
python scripts/plot_results_svg.py \
  --results-dir results \
  --out figures/comparison_charts.svg

# Regenerate the graphical abstract diagram (requires ImageMagick `magick` & `rsvg-convert`)
python scripts/generate_pipeline_diagram.py
```

---

## 6. Trained Models & Reproducibility

- **Why checkpoints are not stored directly in Git**: Each full model checkpoint (`best.pt`) is `150–400 MB`, exceeding GitHub's `100 MB` file limit. All 9 models are **100% reproducible** from the exact YAML configurations in [`configs/`](configs/) (`seed: 42`, locked official splits, deterministic preprocessing) on a single `8–24 GB` GPU (`peak VRAM ≤ 7.83 GB`).
- **Complete Committed Experimental Artifacts**: Every single model's blind-test classification & localization JSON (`results/single_models/*/test_metrics.json`), epoch-by-epoch validation training trajectory (`metrics.jsonl`), complete 63-row ensemble evaluation JSON/Markdown (`results/ensemble/`), and 14 curated blind-test XAI heatmaps (`results/heatmaps/`) are included directly in this repository for full transparency and auditability.

---

## 7. Repository Structure

```text
geo-multiview-mammo/
├── README.md                              # Project overview, findings, and reproduction guide
├── LICENSE                                # MIT License
├── pyproject.toml                         # Package metadata & dependencies
├── requirements.txt                       # Pip-compatible dependency list
├── configs/                               # 10 reproducible YAML experiment configurations
├── docs/
│   └── RESULTS.md                         # Expanded experimental report & ablation deep-dive
├── figures/
│   ├── pipeline_dinov3_lora_xai.png/.svg  # Graphical abstract pipeline & blind-test XAI overview
│   └── comparison_charts.png/.svg         # Multi-panel classification, localization & convergence chart
├── src/
│   ├── train.py                           # Unified 2-stage stepped training, eval & XAI pipeline
│   ├── data/
│   │   ├── manifest.py                    # Deduplicated 4-view manifest builder & bbox sanitizer
│   │   └── dataset.py                     # Canonical chest-wall alignment & geometry-safe augs
│   ├── models/
│   │   ├── backbones.py                   # DINOv3-ViT, DINOv3-ConvNeXt & Mammo-FM wrappers + LoRA
│   │   ├── lorsa.py                       # Custom LoRSA (dense low-rank + sparse residual) layer
│   │   ├── fusion.py                      # SpatialAdapter, AP-Slice Cross-Attn & Bilateral Asymmetry
│   │   ├── heads.py                       # Class-Query Multi-Task Head with native spatial XAI
│   │   └── full_model.py                  # End-to-end 4-view assembly & stage switching
│   ├── losses/
│   │   └── multitask_loss.py              # ASL, Binary Focal, BI-RADS/Density CE & Asymmetry Margin
│   └── evaluation/
│       ├── metrics.py                     # AUROC, PR-AUC, Spec@90%Sens, bACC, QWK, Primary Score
│       └── explainability.py              # Pointing Game, EBPG, Weak-IoU, CV-PG & heatmap rendering
├── scripts/
│   ├── prepare_data.py                    # Kaggle download, orientation/bbox audit & optional sharding
│   ├── eval_ensemble.py                   # Leakage-free multi-family ensemble & spatial XAI evaluator
│   ├── compare_results.py                 # Aggregates test_metrics.json into Markdown summary tables
│   ├── plot_results_svg.py                # Generates the 3-panel SVG benchmark figure
│   └── generate_pipeline_diagram.py       # Generates the graphical abstract diagram
├── results/
│   ├── data_audit_report.json             # Aggregate verification report across 20,000 PNGs
│   ├── summary_table.md                   # Single-model benchmark summary table
│   ├── single_models/<exp>/               # test_metrics.json & metrics.jsonl for all 9 runs
│   ├── ensemble/                          # Full 13-combination / 63-row ensemble JSON & Markdown
│   └── heatmaps/<model>/                  # 14 curated blind-test qualitative comparison heatmaps
└── tests/
    └── test_forward_shapes.py             # Offline PyTorch unit tests for all modules & metrics
```

---

## 8. Clinical Scope & Limitations

- **Research Use Only**: This codebase is an academic research prototype and is **not** a certified medical device or cleared for clinical decision-making.
- **Label Semantics**: VinDr-Mammo provides radiologist-assigned BI-RADS assessments and screening finding annotations rather than biopsy-confirmed histopathology; metrics reflect suspicious abnormality screening and risk stratification.
- **8-bit Quantization Ceiling**: Training uses `1520×912` 8-bit PNG conversions of original 12/16-bit mammographic DICOMs, which slightly compresses high-frequency microcalcification dynamic range compared to full bit-depth DICOM pipelines.

---

## 9. References & Acknowledgments

- **VinDr-Mammo**: H. T. Nguyen et al., *"VinDr-Mammo: A large-scale benchmark dataset for computer-aided diagnosis in full-field digital mammography,"* Scientific Data, 2023.
- **DINOv3**: Meta AI, *"DINOv3: Self-Supervised Vision Foundation Models"* (`facebook/dinov3-vitb16-pretrain-lvd1689m`, `facebook/dinov3-convnext-base-pretrain-lvd1689m`).
- **Mammo-FM / Mammo-CLIP**: S. Ghosh et al., *"Mammo-CLIP: A Vision Language Foundation Model to Enhance Data Efficiency and Robustness in Mammography,"* MICCAI 2024 (`batmanLab/Mammo-FM`).
- **GLAM**: *"Geometry-Aware Local Alignment for Multi-View Mammography,"* arXiv:2509.10344.
- **STA-Risk**: *"Spatio-Temporal Asymmetry Risk Modeling for Breast Cancer Screening,"* arXiv:2505.21699.
- **LoRA / LoRSA**: E. J. Hu et al., ICLR 2022; *"LoRSA: Toward Generalizable Parameter-Efficient Fine-Tuning for Biomedical Downstream Tasks,"* arXiv:2608.07749.
- **Asymmetric Loss**: T. Ridnik et al., *"Asymmetric Loss For Multi-Label Classification,"* ICCV 2021.
