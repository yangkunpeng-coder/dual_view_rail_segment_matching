<div align="center">

# Dual-View Rail Segment Matching

**Dual-View Rail Instance Segmentation and Cross-Camera Association**

Industrial Computer Vision · Instance Segmentation · Geometric Matching

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.12-EE4C2C?logo=pytorch&logoColor=white)
![YOLO26m-seg](https://img.shields.io/badge/Segmentation-YOLO26m--seg-475569)
[![MIT License](https://img.shields.io/badge/License-MIT-2F855A)](LICENSE)

[简体中文](README.md) | **English**

[Algorithms](#algorithm-overview) · [Showcase](#showcase) · [Methods](#core-methods) · [Results](#experimental-results) · [Quick Start](#quick-start) · [Reproduction](docs/reproduction.md)

</div>

This project addresses individual rail localization and separation in industrial high-speed railway track-beam operations. Given time-paired south and north camera images, it produces per-rail instance masks, shared cross-view IDs and unmatched-instance records. Its research covers geometry-aware segmentation, five in-house geometric matching methods for perspective and missing-instance ambiguity, and end-to-end evaluation.

## Algorithm Overview

All five geometric association methods accept instance masks from both cameras and produce ordered, partial one-to-one associations, allowing instances to remain unmatched. Select an abbreviation to inspect its implementation.

<p align="center">
  <img src="assets/readme-tables/en-01.svg" alt="Algorithm Overview — table 1">
</p>

<details>
<summary>View source table (copyable)</summary>

<table align="center">
  <thead><tr><th align="left">Algorithm</th><th align="left">Core mechanism</th></tr></thead>
  <tbody>
    <tr>
      <td valign="middle"><strong>Single-Section<br>Geometric Matching</strong><br><a href="core_algorithm/matching/rail_matching.py"><strong>Baseline</strong></a></td>
      <td valign="middle">Fit a lateral affine mapping from rail order and three-rail spacing ratios at 50% height;<br>use ordered dynamic programming with instance skipping.</td>
    </tr>
    <tr>
      <td valign="middle"><strong>Multi-Section Layout &amp;<br>Local Consensus Rail Matching</strong><br><a href="core_algorithm/matching/rail_matching_mslc.py"><strong>MSLC</strong></a> · <strong>Current method</strong></td>
      <td valign="middle">Combine observations at 25%, 50% and 75% heights, rail-group layout and pair-level path consensus;<br>use edge-removal margins to reduce ambiguity and excessive rejection.</td>
    </tr>
    <tr>
      <td valign="middle"><strong>Global Multi-Section<br>Structural Alignment</strong><br><a href="core_algorithm/matching/rail_matching_gmsa.py"><strong>GMSA</strong></a></td>
      <td valign="middle">Compare cross-anchor span curves over 18 sections with constrained dynamic time warping;<br>handle local missing instances and longitudinal sampling misalignment.</td>
    </tr>
    <tr>
      <td valign="middle"><strong>Integer-Shift Alignment</strong><br><a href="core_algorithm/matching/rail_matching_isa.py"><strong>ISA</strong></a></td>
      <td valign="middle">Enumerate integer-shift hypotheses and fit lateral mappings;<br>use ordered dynamic programming and alternative-partner margins for near-equally spaced rails.</td>
    </tr>
    <tr>
      <td valign="middle"><strong>Chain-Graph Matching</strong><br><a href="core_algorithm/matching/rail_matching_cgm.py"><strong>CGM</strong></a></td>
      <td valign="middle">Represent rails as nodes and adjacent spacing as edges;<br>combine node, edge and stable large-gap evidence to resolve shifts.</td>
    </tr>
  </tbody>
</table>

</details>

### Key Experimental Metrics

<p align="center">
  <img src="assets/readme-tables/en-02.svg" alt="Key Experimental Metrics — table 2">
</p>

<details>
<summary>View source table (copyable)</summary>

<table align="center">
  <thead>
    <tr>
      <th align="center">MSLC relation<br>F1</th>
      <th align="center">MSLC<br>precision</th>
      <th align="center">Test Mask<br>mAP50–95</th>
      <th align="center">Median matching<br>time</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><strong>91.37%</strong><br><sub>Manual masks · 33 pairs</sub></td>
      <td align="center"><strong>94.70%</strong><br><sub>Manual masks · 33 pairs</sub></td>
      <td align="center"><strong>69.34%</strong><br><sub>Three-scale baseline · 28 test images</sub></td>
      <td align="center"><strong>56.30 ms</strong><br><sub>MSLC · 117 non-empty pairs</sub></td>
    </tr>
  </tbody>
</table>

</details>

## Project Highlights

<p align="center">
  <img src="assets/readme-tables/en-03.svg" alt="Project Highlights — table 3">
</p>

<details>
<summary>View source table (copyable)</summary>

| Area | Contribution |
| --- | --- |
| Data engineering | Define valid work regions, pair images before splitting by acquisition group and time. None of the 117 checked complete pairs crosses dataset splits. |
| Geometry-aware segmentation | Explore centerline auxiliary supervision, per-instance soft Dice and high-resolution P2 on YOLO26m-seg, using morphology diagnostics for model selection. |
| In-house cross-view association | Five geometric methods using ordering, spacing, multi-section structure and ambiguity margins for partial one-to-one matching. |
| Manual ground truth | An [association annotation tool](annotation/rail_match_gt/annotate.py) supports per-rail confirmation, reassignment and ambiguity recording. The evaluation contains 486 manually confirmed relations across 33 pairs. |
| Experimental pipeline | Common mask interface for independent segmentation, manual-mask matching, end-to-end evaluation and postprocessing ablations. |

</details>

The current system uses **YOLO26m-seg three-scale baseline + Mask IoU deduplication + MSLC**. Original-image single-pass inference is the default; predicted-ROI two-pass inference is supported. Shared IDs are valid within each image pair, not across time.

## Showcase

### Cross-Camera Rail Matching

Comparison of MSLC using manual and predicted masks. Each pair shows south on the left and north on the right. Identical colors and IDs indicate predicted associations; correctness is evaluated against manual ground truth.

[![South–north matching with manual and predicted masks](showcase/matching/examples.png)](showcase/matching/examples.png)

### Instance Segmentation

South/north validation and test examples. Colored areas represent predicted instance masks; numbers indicate correct detections and annotated instances.

[![South and north instance segmentation examples](showcase/segmentation/examples.png)](showcase/segmentation/examples.png)

See the [showcase guide](showcase/README.md).

## Core Methods

### 1. Data Processing and End-to-End Pipeline

**South/north images → Temporal pairing → Segmentation → Mask IoU deduplication → Multi-section geometry → Ordered matching → Shared IDs and unmatched records**

- Pair by capture timestamps in filenames, at most one second apart with mutually unique candidates. Split by acquisition group so paired images do not cross splits.
- Extract valid work regions, fill the outside with gray, crop gray borders and transform instance annotation coordinates.
- Support original-image single-pass inference and a second pass over a valid region generated from predicted masks.
- Deduplicate same-image instances using the configured Mask IoU threshold of 0.65. Normalize lateral ordering for partial one-to-one matching.

Source: [Temporal pairing](data_preprocess/match_pair_image.py) · [Dataset export](data_preprocess/create_YOLO_dataset.py) · [Postprocessing](core_algorithm/postprocess/) · [Demo](experiments/rail_match_demo.py)

### 2. Instance Segmentation for Elongated Rails

Use YOLO26m-seg P3/P4/P5 as the baseline to explore geometric supervision, mask overlap constraints and high-resolution features.

<p align="center">
  <img src="assets/readme-tables/en-04.svg" alt="2. Instance Segmentation for Elongated Rails — table 4">
</p>

<details>
<summary>View source table (copyable)</summary>

| Method | Mechanism | Implementation |
| --- | --- | --- |
| **Centerline supervision (GAS-Rail)** | Extract centerlines, generate Gaussian heatmaps, and train a lightweight Mask Proto auxiliary head with centerline BCE. Target weight 0.05; training-only head. | [Head and loss](core_algorithm/gas_rail/) · [Config](config/train/gas_rail.yaml) |
| **Centerline + Dice** | Add a soft Dice term inside each instance box, coefficient 0.5, to complement pixel-wise supervision. | [Loss](core_algorithm/gas_rail/criterion.py) · [Config](config/experiments/gas_center_dice.yaml) |
| **P2 four-scale model** | Fuse upsampled P3 and shallow P2 at stride 4; increase Mask Proto resolution from 1/4 to 1/2 of input resolution and warm-start the new branch with P3 weights. | [Model config](config/model/yolo26m-seg-p2.yaml) · [Weight transfer](data_preprocess/transfer_yolo26m_seg_p2.py) |

</details>

Current centerline experiments disable orientation, smoothness and width supervision and use centerline-weight warmup. SAM3 with the fixed prompt `steel rail` is a comparison: [Prediction config](config/predict/sam3_predict.yaml) · [Experiment](experiments/sam3_seg/).

### 3. MSLC: Multi-Section Layout & Local Consensus Rail Matching

MSLC is the current demo's matching algorithm. Multiple sections and pair-level evidence mitigate excessive rejection caused by competing single-section mappings and strict whole-path consensus.

<p align="center">
  <img src="assets/readme-tables/en-05.svg" alt="3. MSLC: Multi-Section Layout &amp; Local Consensus Rail Matching — table 5">
</p>

<details>
<summary>View source table (copyable)</summary>

| Stage | Core Computation |
| --- | --- |
| Multi-section measurement | Extract lateral rail positions and spacing at 25%, 50% and 75% heights. |
| Candidate alignment | Generate candidate mappings and ordered paths with instance skipping at each section. |
| Layout and local consensus | Measure section support for each association; integrate stable large gaps, local spacing and centerline trends. |
| Final matching | Apply ordered dynamic programming and edge-removal margins; retain unmatched or ambiguous records. |

</details>

[MSLC implementation](core_algorithm/matching/rail_matching_mslc.py)

### 4. Other Geometric Matching Methods

**Single-Section Geometric Matching (Baseline).** Measure centers at 50% height, normalize ordering, use three-rail spacing ratios to establish anchors and fit a lateral affine mapping. Dynamic programming chooses among match, skip-south and skip-north transitions; competing-path consistency filters associations. [Implementation](core_algorithm/matching/rail_matching.py)

**Global Multi-Section Structural Alignment (GMSA).** Endpoint anchors allow span comparison even with missing intermediate instances. Sample 18 sections over 10%–95% height, normalize spans by median adjacent spacing, apply constrained dynamic time warping (DTW) to log-span curves and solve global ordered alignment with local spacing. [Implementation](core_algorithm/matching/rail_matching_gmsa.py)

**Integer-Shift Alignment (ISA).** Model near-equally spaced rail-group offsets by matching south rail i to north rail i+k as initial hypotheses. Fit lateral mappings, run monotonic dynamic programming and compare alternative-partner full-path costs and competing shifts. Avoid span-curve DTW. [Implementation](core_algorithm/matching/rail_matching_isa.py)

**Chain-Graph Matching (CGM).** Represent rails as chain nodes and spacing as edges. Fuse position residuals, widths, neighborhood-spacing fingerprints and counts of stable large gaps in aligned intervals. Use pair and shift margins to evaluate candidates. [Implementation](core_algorithm/matching/rail_matching_cgm.py)

## Experimental Results

### 1. Cross-Camera Matching

**33 pairs (21 validation, 12 test) · 486 manually confirmed relations · Manual masks**

<p align="center">
  <img src="assets/readme-tables/en-06.svg" alt="1. Cross-Camera Matching — table 6">
</p>

<details>
<summary>View source table (copyable)</summary>

| Algorithm | F1 | Precision | Recall | Mismatch Rate | Exact Pairs |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline**<br><sub>Single-section</sub> | 66.58% | 87.58% | 53.70% | 12.42% | 1/33 |
| **MSLC**<br><sub>Multi-section local consensus</sub> | **91.37%** | **94.70%** | **88.27%** | **5.30%** | **12/33** |
| **GMSA**<br><sub>Global multi-section alignment</sub> | 79.76% | 93.87% | 69.34% | 6.13% | 5/33 |
| **ISA**<br><sub>Integer-shift alignment</sub> | 68.18% | 81.43% | 58.64% | 18.57% | 2/33 |
| **CGM**<br><sub>Chain-graph matching</sub> | 74.91% | 84.50% | 67.28% | 15.50% | 2/33 |

</details>

Exact pairs require predicted relation sets to equal ground truth. MSLC outputs 453 relations, with 429 correct and 57 ground-truth relations missed.

<p align="center">
  <img src="assets/readme-tables/en-07.svg" alt="1. Cross-Camera Matching — table 7">
</p>

<details>
<summary>View source table (copyable)</summary>

| Improvement over baseline | Value |
| :--- | :---: |
| F1 | **+24.79 pp** |
| Recall | **+34.57 pp** |
| Precision | **+7.12 pp** |

</details>

MSLC achieves the highest precision, recall and F1 in this evaluation.

### 2. Instance Segmentation

**Validation: 57 images, 957 instances · Test: 28 images, 376 instances**

<p align="center">
  <img src="assets/readme-tables/en-08.svg" alt="2. Instance Segmentation — table 8">
</p>

<details>
<summary>View source table (copyable)</summary>

<table>
  <thead>
    <tr><th rowspan="2" align="left" valign="middle">Segmentation Method</th><th colspan="2" align="center">Validation</th><th colspan="2" align="center">Test</th></tr>
    <tr><th>mAP50</th><th>mAP50–95</th><th>mAP50</th><th>mAP50–95</th></tr>
  </thead>
  <tbody>
    <tr><td>YOLO26m-seg three-scale baseline</td><td align="center">87.29%</td><td align="center">62.23%</td><td align="center"><strong>94.57%</strong></td><td align="center"><strong>69.34%</strong></td></tr>
    <tr><td>Three-scale + centerline supervision</td><td align="center">86.70%</td><td align="center">62.58%</td><td align="center">91.15%</td><td align="center">69.05%</td></tr>
    <tr><td>Three-scale + centerline &amp; Dice</td><td align="center"><strong>90.22%</strong></td><td align="center"><strong>63.74%</strong></td><td align="center">91.78%</td><td align="center">68.56%</td></tr>
    <tr><td>YOLO26m-seg P2 four-scale</td><td align="center">71.16%</td><td align="center">41.07%</td><td align="center">76.78%</td><td align="center">48.80%</td></tr>
    <tr><td>SAM3 · steel rail</td><td align="center">30.29%</td><td align="center">14.94%</td><td align="center">58.39%</td><td align="center">31.37%</td></tr>
  </tbody>
</table>

</details>

Values are Mask mAP, with best results bolded by column. Four YOLO variants use content-cropped images, input size 1280 and seed 42. P2 uses batch size 1; the other YOLO variants use 4. Independent evaluation uses confidence 0.25 and mask deduplication threshold 0.65. SAM3 uses gray-filled images, pretrained weights and the fixed prompt `steel rail`.

Centerline + Dice improves validation mAP50–95 by 1.51 percentage points; the three-scale baseline achieves the highest test mAP50–95 and is retained given the downstream sensitivity to missed instances.

### 3. Mask Morphology Diagnostics and Deduplication Ablation

Validation diagnostics count fragmented masks and missed detections after box NMS and before mask deduplication.

<p align="center">
  <img src="assets/readme-tables/en-09.svg" alt="3. Mask Morphology Diagnostics and Deduplication Ablation — table 9">
</p>

<details>
<summary>View source table (copyable)</summary>

| YOLO26m-seg variant | Fragmentations | Missed Detections |
| :--- | :---: | :---: |
| Three-scale baseline | 40 | **40** |
| Three-scale + centerline | 27 | 66 |
| Three-scale + centerline and Dice | **17** | 61 |
| P2 four-scale | 41 | 55 |

</details>

Centerline + Dice reduces fragmentations from 40 to 17 (**57.50%**), while missed detections increase, illustrating a continuity–recall trade-off.

Deduplication sorts by confidence, prefilters by box IoU and suppresses lower-scoring candidates when both box and mask IoU exceed 0.65.

<p align="center">
  <img src="assets/readme-tables/en-10.svg" alt="3. Mask Morphology Diagnostics and Deduplication Ablation — table 10">
</p>

<details>
<summary>View source table (copyable)</summary>

| Fixed-prediction validation ablation | Before | After IoU 0.65 Deduplication |
| :--- | :---: | :---: |
| False detections | 275 | **120** |
| Correct detections | 860 | **860** |

</details>

False detections decrease by **56.36%** without reducing correct detections on validation. On test, false detections decrease from 96 to 33, with one fewer correct detection.

### 4. Matching Efficiency

**117 non-empty image pairs · Manual masks · Median matching-function runtime**

<p align="center">
  <img src="assets/readme-tables/en-11.svg" alt="4. Matching Efficiency — table 11">
</p>

<details>
<summary>View source table (copyable)</summary>

| Algorithm | Median Runtime |
| :--- | :---: |
| **MSLC** · Multi-section local consensus | **56.30 ms** |
| GMSA · Global multi-section alignment | 388.26 ms |
| ISA · Integer-shift alignment | 91.52 ms |

</details>

GMSA's median runtime is approximately 4.24× ISA's. ISA avoids span-curve DTW.

### 5. From Original Images to Relations

**21 validation image pairs · 340 manually confirmed relations**

Both variants use the three-scale baseline, MSLC and deduplication. Correct relations require both masks to meet the specified IoU against corresponding masks of the same ground-truth relation, with one-to-one scoring.

<p align="center">
  <img src="assets/readme-tables/en-12.svg" alt="5. From Original Images to Relations — table 12">
</p>

<details>
<summary>View source table (copyable)</summary>

| Inference | Bilateral IoU | F1 | Precision | Recall | Correct Relations |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Original image, single pass | 0.50 | 44.05% | **65.32%** | 33.24% | 113 |
| Predicted ROI, two passes | 0.50 | **47.10%** | 61.32% | **38.24%** | **130** |
| Original image, single pass | 0.75 | 30.02% | 44.51% | 22.65% | 77 |
| Predicted ROI, two passes | 0.75 | **38.77%** | **50.47%** | **31.47%** | **107** |

</details>

At IoU 0.50, two passes recover 17 additional correct relations, improving F1 by 3.05 percentage points while reducing precision by 4.00 percentage points. Median per-pair time increases from 0.88 s to 1.55 s. Manual-mask MSLC F1 on the same 21 validation pairs is 90.72%.

[Relation evaluation](utils/relation_eval.py)

## Error Analysis

Typical errors include missed detections, fragmented masks and merged instances. Manual annotations appear on the left and predictions on the right.

[![Typical instance segmentation errors](showcase/segmentation/error-types.png)](showcase/segmentation/error-types.png)

These errors inform centerline supervision, deduplication and valid-work-region design and help diagnose downstream matching.

## Engineering Features

<p align="center">
  <img src="assets/readme-tables/en-13.svg" alt="Engineering Features — table 13">
</p>

<details>
<summary>View source table (copyable)</summary>

| Module | Capabilities |
| --- | --- |
| Data processing | Temporal pairing, acquisition-group splitting, LabelMe conversion and ROI cropping |
| Training | Configuration-driven training, weight transfer, TensorBoard, separate validation and testing |
| Matching and annotation | Five algorithms, diagnostics, manual pair annotation and export |
| Evaluation | Mask and relation evaluation, comparisons and artifact archiving |
| Entry point | CLI, interactive menu and Windows BAT |
| Tests | 12 test files covering data processing, postprocessing, matching and evaluation |

</details>

## Quick Start

### Inspect Available Commands

From the repository root:

```bash
python tools/run_pipeline.py --list-all
python tools/run_pipeline.py yolo-train --dry-run
```

Run [run_pipeline.py](tools/run_pipeline.py) without arguments for the interactive menu or use [run_pipeline.bat](tools/run_pipeline.bat) on Windows.

### Prepare Environment and Data

Historical environment: Python 3.12.16, PyTorch 2.12.1+cu130, torchvision 0.27.1+cu130 and an NVIDIA GPU supporting CUDA 13.0. Prepare the corresponding third-party sources in `ultralytics_src/` and `sam3_src/` before environment creation. See the [reproduction guide](docs/reproduction.md#环境与源码依赖) for exact requirements, source revisions and the local P2 patch constraint.

```bash
conda env create -f environment.yml
conda activate rail
python -m pip check
```

Prepare your own south/north images, LabelMe annotations and pretrained weights. Configure and export the training data:

```bash
python tools/run_pipeline.py check-data
python tools/run_pipeline.py yolo-data-export
python tools/run_pipeline.py bbox-export
```

### Run the End-to-End Demo

Replace `WEIGHTS_FILE` with your local trained weights:

```bash
python tools/run_pipeline.py rail-match-demo --weights "WEIGHTS_FILE" --limit 5
python tools/run_pipeline.py rail-match-demo --weights "WEIGHTS_FILE" --limit 5 --roi-mode predicted
```

Outputs include preview images, `matches.csv` and `unmatched.csv`. Complete training, ground-truth and evaluation commands are in the [reproduction guide](docs/reproduction.md).

## Repository Structure

~~~text
annotation/          Cross-camera ground-truth annotation tools
config/              Data, model, training, prediction and evaluation configs
core_algorithm/      Geometry, auxiliary supervision, postprocessing, matching
data_preprocess/     Data checks, conversion, valid regions, weight transfer
experiments/         YOLO/SAM3 experiments, comparisons and demo
showcase/            Selected segmentation, matching and error examples
tests/               Core algorithm and data-processing tests
tools/               Unified entry point and local Git tools
utils/               Prediction, evaluation, archiving and plotting utilities
docs/                Reproduction guide
environment.yml      Environment dependencies
~~~

## Reproduction and Data Availability

The repository publishes source code, configurations and selected result images. **Original data and annotations, cross-camera ground truth, model weights, full experiment artifacts and independently managed third-party sources are not distributed.** The historical numerical results cannot be fully reproduced from the public repository alone. The workflows can be run with your own data and corresponding dependencies.

<p align="center">
  <img src="assets/readme-tables/en-14.svg" alt="Reproduction and Data Availability — table 14">
</p>

<details>
<summary>View source table (copyable)</summary>

| Document | Contents |
| --- | --- |
| [Reproduction Guide](docs/reproduction.md) | Environment, third-party versions, data preparation, training, evaluation and demo |
| [Configuration Guide](config/README.md) | Configuration folders and responsibilities |
| [Showcase Guide](showcase/README.md) | Selected results and legends |

</details>

## License

Project source and documentation use the [MIT License](LICENSE). Ultralytics, SAM3 and their weights remain subject to their respective licenses and terms.
