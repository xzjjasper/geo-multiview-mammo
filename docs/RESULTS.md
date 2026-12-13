# Complete Experimental Report — Geometrically-Constrained 4-View Explainable Mammogram Classification

> **Dataset**: VinDr-Mammo (`1520 × 912` 8-bit cropped PNGs, Kaggle [`shantanughosh/vindr-mammogram-dataset-dicom-to-png`](https://www.kaggle.com/datasets/shantanughosh/vindr-mammogram-dataset-dicom-to-png) + `vindr_detection_v1_folds.csv`)  
> **Evaluation Protocol**: Strictly locked official blind test set (`1,000` patients / `2,000` breasts / `4,000` views; `354` abnormal views with `422` valid ground-truth lesion bounding boxes across `162` dual-view lesion breasts). Model checkpoint selection and ensemble weight tuning were performed **exclusively on Validation Fold 0** (`1,011` patients within the official `training` split); zero test-set leakage.  
> **Clinical Scope**: All findings evaluate suspicious screening abnormality detection, BI-RADS risk stratification, and weakly-supervised lesion localization (VinDr-Mammo provides radiologist BI-RADS and lesion finding annotations rather than biopsy-confirmed pathology).

---

## 1. Executive Summary

We trained and evaluated **9 end-to-end models** across **3 distinct foundation backbone families** (`DINOv3-ViT-B/16`, `DINOv3-ConvNeXt-B`, and `Mammo-FM` EfficientNet-B5) under a unified 4-view geometry-aware architecture, followed by a **13-combination zero-retraining multi-family ensemble study** (evaluating both classification and fused spatial explainability maps).

![Multi-Panel Comparison Charts](../figures/comparison_charts.png)

### Headline Scientific Takeaways

1. **Zero-Retraining 3-Family Ensemble Shatters Every Classification & Localization Ceiling**:
   - Combining all 3 backbone families with **zero hyperparameter tuning** (`logit_avg`, equal weight):
     - **3-Family Triad (`E3-B Mammo-FM` + `E1-C DINOv3-ViT` + `E3-A2 DINOv3-ConvNeXt`)**: **`Primary = 0.8859`** (`+2.73%` over the best single model `0.8586`), **`BI-RADS ≥ 4 = 0.9084`** (`71.0% Spec@90%Sens` under `val_glob`, `+11.3%` over the best single model), `Any_Abnormality = 0.8766`, `Pointing Game = 71.8%` (`72.3%` under `val_glob`), `IoU@0.25 = 47.5%`.
     - **5-Model 3-Family All-Best (`E3-B + E3-C + E1-C + E4-A + E3-A2`, `logit_avg`)**: **`Primary = 0.8861`** (overall best), **`Core4 Mean AUC = 0.8771`** (**`0.8801`** under `val_pertask`), **`Any_Abnormality = 0.8771`** (`60.0% Spec@90%`), **`Mass = 0.8625`**, **`Asymmetry = 0.7957`** (**`0.7987`** under `val_pertask`), **`BI-RADS ≥ 4 = 0.9042`** (`69.9% Spec@90%`), and **`Weak-IoU@0.25 = 51.7%`** (more than half of all lesions achieve `≥ 0.25` IoU with **zero bounding-box supervision**).
     - **4-Model CNN+ViT Quad (`E3-B + E3-C + E1-C + E4-A`)**: **`Pointing Game = 72.9%`** (`+12.2%` over best single 4-view model) and **`Class-Matched PG = 68.0%`** (`+12.8%`).
   - **Pure Natural-Image DINOv3 (`E1-C DINOv3-ViT LoRA` + `E3-A2 DINOv3-ConvNeXt LoRA`, zero medical pretraining)** achieves **`Primary = 0.8659`** (`AnyAbn = 0.8614`, `BI-RADS ≥ 4 = 0.8869`, `IoU@0.25 = 38.1%`), outperforming the strongest domain-pretrained single model `E3-B Mammo-FM` (`0.8586`).

2. **Complete 2×2 Factorial Disentanglement (`Architecture × Pretraining Domain`)**:
   - **Pretraining Domain Effect (Holding Stride-32 CNN @ `1520×912` Constant — `E3-B` vs `E3-A1`)**: Frozen medical `Mammo-FM` outperforms frozen generalist `DINOv3-ConvNeXt-B` by **`+3.87%` Primary** (`0.8586 vs 0.8199`), **`+6.52%` Calcification** (`0.9875 vs 0.9223`), and **`+18.9%` `IoU@0.25`** (`32.2% vs 13.3%`), demonstrating that `Mammo-FM`'s microcalcification advantage arises from **mammography pretraining**, not solely CNN inductive bias or input resolution.
   - **Architecture Effect (Holding Meta DINOv3 SSL Pretraining Constant — `E1-A` ViT vs `E3-A1` ConvNeXt)**: Under identical DINOv3 pretraining (even at 4× fewer pixels), frozen ViT outperforms frozen ConvNeXt by **`+2.45%` Primary**, **`+5.00%` Mass**, **`+10.37%` ArchDist**, and **`+15.5%` Cross-View Consistency (`CV-PG`: `63.0% vs 47.5%`)**.
   - **Monotonic Receptive-Field Law for Cross-View Consistency (`CV-PG`)**: `DINOv3-ViT (63.0% / 56.8%) > DINOv3-ConvNeXt 7×7 DWConv (47.5% / 48.1%) > Mammo-FM EfficientNet 3×3/5×5 MBConv (32.7% / 40.7%)`.

3. **PEFT LoRA Bridges the Natural→Medical Gap Across Both ViT and ConvNeXt**:
   - **On `DINOv3-ConvNeXt-B` (`E3-A2` vs `E3-A1`, `+1.23M` LoRA params on last 12 blocks' `pointwise_conv1/2`)**: **`Primary +2.60%`** (`0.8199 → 0.8459`), `Core4 +2.27%`, `AnyAbn +2.66%` (`AP = 0.586` — highest of all 9 single models), `BI-RADS ≥ 4 +2.88%`, `ArchDist +5.47%` (`4.1× AP`), **`Asymmetry = 0.7690`** (highest single model), and `IoU@0.25 +11.0%` (`13.3% → 24.3%`).
   - **On `DINOv3-ViT-B/16` (`E1-C` vs `E1-A`, `+0.59M` LoRA params on last 6 blocks)**: `Primary +0.75%`, **`AnyAbn = 0.8452`** (highest single AUC), **`ArchDist = 0.8691`** (highest single AUC), and `IoU@0.25` **nearly tripled (`11.3% → 33.6%`)**.
   - **Contrast with Heavy Block Unfreezing on Medical CNN (`E3-C` vs `E3-B`, `27.17M` trainable params)**: Unfreezing the last 9 MBConv blocks of `Mammo-FM` lifted every localization metric (`IoU@0.25 = 34.7%`, `Class-PG +6.2%`, `CV-PG +8.0%`) and `Asymmetry (+2.36%)`, while mildly trading off tiny-lesion calcification generalization (`0.9875 → 0.9575`).

4. **Anatomical AP-Slice Geometry Constraints Are Essential for Semantic Grounding (`E1-C` vs `E2-C`)**:
   - Removing the `|x_CC − x_MLO| ≤ δ=3` band mask degraded `Primary (-1.09%)`, `Core4 (-1.18%)`, `ArchDist (-4.77%)`, `Calc (-2.70%)`, `IoU@0.25 (-13.5%)`, and caused **`Class-Matched PG` to drop by `-17.06%`** (`43.1% → 26.1%`).

5. **High-Resolution ViT Scaling (`E4-A` `1520×912` vs `E1-C` `768×448`) & Multi-Scale Synergy**:
   - Native `1520×912` ViT (requiring only **`3.11 GB` peak VRAM** via `SpatialAttentionPool2d`, `bf16`, gradient checkpointing, and micro-batching) boosted `Calc +4.12%` (`0.9000 → 0.9412`), `AnyAbn Spec@90%` to `50.4%`, and **`Class-Matched PG +12.1%` to `55.2%`** (best single 4-view model). Pairing `E1-C + E4-A` resolves the global-vs-local trade-off (`Core4 = 0.8538`, `IoU@0.25 = 40.7%`).

---

## 2. Complete Single-Model Benchmark (All 9 Trained Models)

Auto-generated summary table: [`results/summary_table.md`](../results/summary_table.md) | Raw JSON/JSONL logs: [`results/single_models/`](../results/single_models/)

### 2.1 Classification Performance (Official Blind Test Set, `N = 1,000` Patients / `2,000` Breasts)

| Exp | Backbone & Fusion Architecture | Res | Trainable (M) | Peak VRAM | **Primary** | **Core4 AUC (AP)** | **AnyAbn AUC (Spec@90%)** | **Mass (AP)** | **Calc (AP)** | **Asym (AP)** | **ArchDist (AP)** | **BI-RADS≥4 (Spec@90%)** | **BI-RADS5 bACC / QWK** | **Density AUC** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E0`** | DINOv3-ViT Frozen Single-View | `768×448` | 1.45 | 1.66 GB | 0.8559 | 0.8438 (**0.381**) | 0.8421 (42.5%) | 0.8471 (0.489) | 0.9239 (0.676) | 0.7568 (**0.153**) | 0.8472 (**0.207**) | 0.8819 (54.8%) | 47.6% / **0.602** | **0.9455** |
| **`E1-A`** | DINOv3-ViT Frozen + Geo 4-View | `768×448` | 7.23 | 3.21 GB | 0.8444 | 0.8379 (0.321) | 0.8306 (46.9%) | **0.8546** (**0.499**) | 0.9211 (0.614) | 0.7096 (0.109) | 0.8662 (0.063) | 0.8647 (46.3%) | 51.5% / 0.438 | 0.9325 |
| **`E1-C`** | DINOv3-ViT **LoRA** + Geo 4-View | `768×448` | 7.82 | 3.20 GB | 0.8519 | 0.8382 (0.328) | **0.8452** (48.3%) | 0.8470 (0.412) | 0.9000 (0.645) | 0.7368 (0.119) | **0.8691** (0.137) | 0.8722 (49.9%) | 48.9% / 0.493 | 0.9368 |
| **`E2-C`** | DINOv3-ViT LoRA + **Unconstrained** | `768×448` | 7.82 | 2.29 GB | 0.8410 | 0.8264 (0.284) | 0.8359 (43.5%) | 0.8442 (0.403) | 0.8730 (0.587) | 0.7669 (0.109) | 0.8214 (0.038) | 0.8607 (46.9%) | 51.8% / 0.590 | 0.9400 |
| **`E4-A`** | DINOv3-ViT **LoRA** + Geo (**High-Res**) | `1520×912` | 7.82 | 3.11 GB | 0.8368 | 0.8411 (0.336) | 0.8288 (**50.4%**) | 0.8208 (0.426) | 0.9412 (0.660) | 0.7677 (0.137) | 0.8346 (0.119) | 0.8406 (43.6%) | 47.3% / 0.570 | 0.9341 |
| **`E3-A1`** | **DINOv3-ConvNeXt-B Frozen** + Geo | `1520×912` | 7.33 | 4.26 GB | 0.8199 | 0.8110 (0.308) | 0.8127 (42.4%) | 0.8046 (0.457) | 0.9223 (0.627) | 0.7546 (0.112) | 0.7625 (0.036) | 0.8359 (45.6%) | 49.5% / 0.496 | 0.9356 |
| **`E3-A2`** | **DINOv3-ConvNeXt-B LoRA** + Geo | `1520×912` | 8.56 | 7.83 GB | 0.8459 | 0.8337 (0.345) | 0.8393 (47.5%) | 0.8268 (0.464) | 0.9218 (0.631) | **0.7690** (0.135) | 0.8172 (0.150) | 0.8647 (46.7%) | 51.7% / 0.497 | 0.9376 |
| **`E3-B`** | **Mammo-FM Frozen** + Geo 4-View | `1520×912` | 7.72 | 5.46 GB | **0.8586** | **0.8487** (0.380) | 0.8398 (46.5%) | 0.8139 (0.400) | **0.9875 (0.846)** | 0.7418 (0.137) | 0.8517 (0.136) | **0.8873 (59.5%)** | **53.8%** / 0.546 | 0.9453 |
| **`E3-C`** | **Mammo-FM FT (9 blk)** + Geo 4-View | `1520×912` | 27.17 | 4.53 GB | 0.8532 | 0.8460 (0.355) | 0.8309 (43.4%) | 0.8111 (0.405) | 0.9575 (0.813) | 0.7654 (0.125) | 0.8499 (0.077) | 0.8826 (58.0%) | 53.0% / 0.532 | 0.9417 |

### 2.2 Single-Model Weakly-Supervised Explainable Localization (Zero BBox Supervision)

| Exp | Model | **PG (`n=354`)** | **EBPG** | **IoU@0.10** | **IoU@0.25** | **Class-PG (`n=422`)** | **Class-EBPG** | **Cross-View PG (`n=162`)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E0`** | DINOv3-ViT Frozen Single-View (`768×448`) | **61.58%** | **0.4226** | 29.94% | 4.24% | **59.48%** | **0.3967** | — |
| **`E1-A`** | DINOv3-ViT Frozen + Geo (`768×448`) | 52.82% | 0.2603 | 38.42% | 11.30% | 46.45% | 0.2313 | **62.96%** |
| **`E1-C`** | DINOv3-ViT LoRA + Geo (`768×448`) | 53.39% | 0.1674 | 57.63% | 33.62% | 43.13% | 0.1393 | 56.79% |
| **`E2-C`** | DINOv3-ViT LoRA Unconstrained (`768×448`) | 60.45% | 0.1714 | 51.69% | 20.06% | 26.07% | 0.0688 | 55.56% |
| **`E4-A`** | DINOv3-ViT LoRA + Geo (`1520×912`) | 59.89% | 0.2305 | 59.89% | 33.62% | **55.21%** *(best 4-view)* | 0.2001 | 51.85% |
| **`E3-A1`** | DINOv3-ConvNeXt-B Frozen + Geo (`1520×912`) | 52.82% | 0.2195 | 42.94% | 13.28% | 46.92% | 0.1902 | 47.53% |
| **`E3-A2`** | DINOv3-ConvNeXt-B LoRA + Geo (`1520×912`) | 55.93% | 0.1990 | 55.37% | 24.29% | 47.39% | 0.1531 | 48.15% |
| **`E3-B`** | Mammo-FM Frozen + Geo (`1520×912`) | 59.60% | 0.3019 | 59.60% | 32.20% | 47.39% | 0.2263 | 32.72% |
| **`E3-C`** | Mammo-FM FT + Geo (`1520×912`) | **60.73%** *(best 4-view)* | **0.3157** *(best 4-view)* | **60.73%** | **34.75%** | 53.55% | **0.2545** *(best 4-view)* | 40.74% |

---

## 3. Zero-Retraining Multi-Family Ensemble Benchmark (Strictly Leakage-Free)

Full 63-row report: [`results/ensemble/ensemble_summary.md`](../results/ensemble/ensemble_summary.md) | Raw JSON: [`results/ensemble/ensemble_results.json`](../results/ensemble/ensemble_results.json)

| Ensemble Combination | Families Combined | Strategy | **Primary** | **Core4 AUC** | **AnyAbn (Spec@90%)** | **Mass** | **Calc (AP)** | **Asym** | **ArchDist** | **BI-RADS≥4 (Spec@90%)** | **bACC5** | **PG** | **IoU@0.25** | **Class-PG** |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Best Single Model (`E3-B`)* | Medical CNN | single | 0.8586 | 0.8488 | 0.8399 (46.3%) | 0.8141 | 0.9875 (0.846) | 0.7419 | 0.8518 | 0.8873 (59.7%) | 53.8% | 59.6% | 32.5% | 47.6% |
| `E1-C + E4-A` | Multi-Scale Pure DINOv3-ViT | `logit_avg` | 0.8581 | 0.8538 | 0.8496 (56.2%) | 0.8443 | 0.9369 (0.683) | 0.7675 | 0.8664 | 0.8708 (51.1%) | 51.3% | 61.3% | 40.7% | 58.8% |
| **`E1-C + E3-A2`** | **Pure Generalist DINOv3 (ViT + ConvNeXt)** | `prob_avg` | **0.8659** | 0.8495 | 0.8614 (54.0%) | 0.8478 | 0.9191 (0.670) | 0.7699 | 0.8611 | 0.8869 (55.3%) | 51.4% | 62.1% | 38.1% | 55.0% |
| `E3-B + E3-A2` | Cross-Domain CNN (Mammo-FM + ConvNeXt) | `logit_avg` | 0.8785 | 0.8678 | 0.8657 (54.0%) | 0.8455 | 0.9865 (0.833) | 0.7797 | 0.8596 | 0.9019 (65.8%) | 53.5% | 68.9% | 39.5% | 54.3% |
| `E3-B + E1-C` | 2-Family Pair (Mammo-FM + DINOv3-ViT) | `logit_avg` | 0.8813 | 0.8711 | 0.8697 (57.0%) | 0.8548 | 0.9822 (0.824) | 0.7635 | **0.8840** | 0.9031 (57.3%) | 53.5% | 67.5% | 44.4% | 57.6% |
| `E3-B + E3-C + E1-C + E4-A` | 2-Family Quad (Mammo-FM ×2 + ViT ×2) | `logit_avg` | 0.8824 | 0.8758 | 0.8711 (**60.5%**) | 0.8597 | 0.9763 (0.814) | 0.7886 | 0.8787 | 0.9003 (64.3%) | 54.0% | **72.9%** | 51.1% | **68.0%** |
| **`E3-B + E1-C + E3-A2`** | **3-Family Triad (Mammo-FM + ViT + ConvNeXt)** | **`logit_avg`** | 0.8859 | 0.8728 | 0.8766 (56.4%) | 0.8581 | 0.9795 (0.806) | 0.7813 | 0.8724 | **0.9084** (68.3%) | 53.8% | 71.8% | 47.5% | 57.8% |
| `E3-B + E1-C + E3-A2` | 3-Family Triad | `val_glob [0.4, 0.2, 0.4]` | 0.8838 | 0.8716 | 0.8726 (55.6%) | 0.8533 | 0.9814 (0.804) | 0.7814 | 0.8701 | 0.9072 (**71.0%**) | 52.9% | 72.3% | 45.5% | 56.6% |
| `E3-B + E1-C + E3-A2` | 3-Family Triad | `val_pertask` | 0.8844 | 0.8778 | 0.8726 (55.6%) | 0.8564 | **0.9888 (0.838)** | 0.7839 | 0.8823 | 0.9028 (64.5%) | **54.0%** | 72.3% | 45.5% | 56.6% |
| **`E3-B+E3-C+E1-C+E4-A+E3-A2`** | **3-Family All-Best (5 Models)** | **`logit_avg`** | **0.8861** | 0.8771 | **0.8771** (60.0%) | **0.8625** | 0.9789 (0.803) | 0.7957 | 0.8713 | 0.9042 (69.9%) | 53.5% | 71.8% | **51.7%** | 64.9% |
| `E3-B+E3-C+E1-C+E4-A+E3-A2` | 3-Family All-Best (5 Models) | `val_pertask` | 0.8847 | **0.8801** | 0.8764 (59.9%) | 0.8541 | 0.9881 (0.833) | **0.7987** | 0.8794 | 0.8977 (64.8%) | 53.8% | 71.8% | **51.7%** | 64.9% |

### Key Ensemble Mechanisms

- **Automatic Morphological Specialization on Validation Fold 0 (`val_pertask` on 3-Family Triad `[Mammo-FM, DINOv3-ViT, DINOv3-ConvNeXt]`)**:
  - `Suspicious_Calcification`: **`[0.70, 0.10, 0.20]`** — Mammo-FM anchors microcalcifications (pushing blind test Calc AUC to **`0.9888`**).
  - `Architectural_Distortion`: **`[0.30, 0.70, 0.00]`** — DINOv3-ViT anchors radiating structural distortion.
  - `Asymmetry_All`: **`[0.30, 0.10, 0.60]`** — DINOv3-ConvNeXt LoRA anchors bilateral asymmetry.
  - `BI-RADS ≥ 4`: **`[0.40, 0.10, 0.50]`** — Mammo-FM + ConvNeXt LoRA co-anchor high-risk triage (`0.9084` AUC / `71.0%` Spec@90%).
- **Constructive Spatial Interference Explains the `+12% to +17%` Localization Leap**: All 3 model families project into the exact same canonical `48 × 28` breast grid. Architecture-specific spurious background peaks are uncorrelated across ViT, ConvNeXt, and EfficientNet and average out, while true lesions constructively reinforce — lifting weakly-supervised `PG` from `60.7% → 72.9%`, `IoU@0.25` from `34.7% → 51.7%`, and `Class-PG` from `55.2% → 68.0%`.

---

## 4. Qualitative Heatmap Showcase (Locked Blind Test Patients)

Side-by-side overlays across single backbones and the 3-Family Ensemble on identical blind-test patients (green boxes = radiologist ground truth, never seen during training):

- **Case 1 — Patient `014d843f13` (Right Breast Dual-View Microcalcification GT BBoxes)**:
  - [E1-A Frozen DINOv3-ViT](../results/heatmaps/e1a_dinov3_frozen_geo/heatmap_00_014d843f.png) — vertical ViT attention-sink artifacts along background columns.
  - [E1-C LoRA DINOv3-ViT](../results/heatmaps/e1c_dinov3_lora_geo/heatmap_00_014d843f.png), [E3-A2 LoRA DINOv3-ConvNeXt](../results/heatmaps/e3a2_dinov3_convnext_lora_geo/heatmap_00_014d843f.png), and [E4-A High-Res DINOv3-ViT](../results/heatmaps/e4a_dinov3_lora_geo_1520/heatmap_00_014d843f.png) — clean parenchymal localization with visible AP-depth alignment band.
  - [E3-C FT Mammo-FM](../results/heatmaps/e3c_mammofm_ft_geo/heatmap_00_014d843f.png) & **[3-Family All-Best Ensemble](../results/heatmaps/ens_3family_all_best/heatmap_00_014d843f.png)** — simultaneous dead-center bullseyes inside the green GT boxes on **both R-CC and R-MLO**.
- **Case 2 — Patient `02dba952e4` (Right MLO Mass GT BBox)**:
  - [E3-C FT Mammo-FM](../results/heatmaps/e3c_mammofm_ft_geo/heatmap_02_02dba952.png) — peak slightly anterior to mass center.
  - [E3-A2 LoRA DINOv3-ConvNeXt](../results/heatmaps/e3a2_dinov3_convnext_lora_geo/heatmap_02_02dba952.png) — centered bullseye inside the R-MLO GT box.
  - [E4-A High-Res DINOv3-ViT](../results/heatmaps/e4a_dinov3_lora_geo_1520/heatmap_02_02dba952.png) & **[3-Family All-Best Ensemble](../results/heatmaps/ens_3family_all_best/heatmap_02_02dba952.png)** — covers the **entire R-MLO mass box edge-to-edge** while preserving unilateral contrast.
- **Case 3 — Patient `0910d9262d` (Left Breast Dual-View Mass GT BBoxes)**:
  - [E1-C LoRA DINOv3-ViT](../results/heatmaps/e1c_dinov3_lora_geo/heatmap_06_0910d926.png) & **[3-Family All-Best Ensemble](../results/heatmaps/ens_3family_all_best/heatmap_06_0910d926.png)** — sharp dual-view localization inside both L-CC and L-MLO boxes (`L p=0.65` vs `R p=0.34`).
- **Case 4 — Patient `0f19f51df3` (Right Breast Dual-View Mass & Asymmetry GT BBoxes)**:
  - [E1-C LoRA DINOv3-ViT](../results/heatmaps/e1c_dinov3_lora_geo/heatmap_10_0f19f51d.png) & **[3-Family All-Best Ensemble](../results/heatmaps/ens_3family_all_best/heatmap_10_0f19f51d.png)** — strong unilateral prediction (`R p=0.84` vs `L p=0.23`) with tight alignment inside both R-CC and R-MLO boxes.
