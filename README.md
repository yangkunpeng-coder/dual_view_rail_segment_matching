<div align="center">

# Dual-View Rail Segment Matching

**双视角钢轨实例分割与跨相机匹配**

Industrial Computer Vision · Instance Segmentation · Geometric Matching

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.12-EE4C2C?logo=pytorch&logoColor=white)
![YOLO26m-seg](https://img.shields.io/badge/Segmentation-YOLO26m--seg-475569)
[![MIT License](https://img.shields.io/badge/License-MIT-2F855A)](LICENSE)

[成果展示](#成果展示) · [核心算法](#核心算法) · [实验结果](#实验结果) · [快速开始](#快速开始) · [实验复现](docs/reproduction.md)

</div>

| 测试 Mask mAP50–95 | MSLC 匹配 F1 | MSLC 匹配 Precision | 端到端关系 F1 |
| :---: | :---: | :---: | :---: |
| **69.34%** | **91.37%** | **94.70%** | **47.10%** |
| 三尺度基线 · 28 张测试图 | 人工掩码 · 33 对图像 | 人工掩码 · 33 对图像 | 二遍分割 · 21 对验证图 |

<sub>以上为项目历史实验实测结果，来自不同评价设置。人工掩码匹配指标不等同于原图端到端指标，详细评价条件见实验结果。</sub>

## 项目概述

本项目面向工业场景下密集排列、细长钢轨的实例分割与跨相机关联问题，构建从南北双视角图像输入到逐根钢轨掩码、配对关系及共享 ID 分配的完整算法流程。

针对远端钢轨窄小、相邻实例密集、掩码断裂、两侧可见实例数量不同及重复排列造成的匹配歧义，项目开展了三方面研究：

- **分割方法改进：** 基于 YOLO26m-seg，探索中心线辅助监督、soft Dice 损失和 P2 高分辨率特征分支。
- **自研几何匹配：** 实现单截面基线、MSLC、GMSA、ISA 和 CGM 五种有序匹配算法，允许跳过证据不足的实例。
- **实验与工程实现：** 建立数据处理、训练、掩码去重、人工匹配真值标注、独立算法对比和端到端关系评价流程。

当前端到端方案采用 **YOLO26m-seg 三尺度基线 + Mask IoU 去重 + MSLC**。共享 ID 仅在当前图对内有效，并非跨时间追踪 ID。

## 成果展示

### 跨相机钢轨匹配

下图对比人工掩码与模型预测掩码输入下的 MSLC 结果。每组图左南右北，同色同编号表示算法输出的一条配对关系；正确关系由人工真值评价。

[![人工掩码与模型掩码的南北匹配对比](showcase/matching/examples.png)](showcase/matching/examples.png)

### 实例分割

南北视角的验证集和测试集样例。彩色区域为逐根钢轨的预测掩码，图中数字为正确检出数与标注实例数。

[![南北视角实例分割样例](showcase/segmentation/examples.png)](showcase/segmentation/examples.png)

更多说明见 [成果展示目录](showcase/README.md)。

## 核心算法

### 1. 数据处理与端到端流程

**南北图像 → 时间配对 → 实例分割 → Mask IoU 去重 → 多截面几何测量 → 有序匹配 → 共享 ID 与未匹配记录**

- 南北图像按文件名采集时间配对，时间差最多 1 秒且双方互为唯一候选；按采集组划分训练、验证、测试集，避免同一图对跨集合。
- 训练数据提取有效作业区域，外围填灰并裁去灰边，同时变换实例标注坐标。
- 推理支持直接分割原图，或由首遍预测掩码生成有效区域后二遍分割。
- 同图实例通过 Mask IoU 去重，当前配置阈值为 0.65；几何匹配统一南北横向排序方向，输出部分一对一关系。

源码：[时间配对](data_preprocess/match_pair_image.py) · [数据导出](data_preprocess/create_YOLO_dataset.py) · [Mask 后处理](core_algorithm/postprocess/) · [端到端 Demo](experiments/rail_match_demo.py)

### 2. 细长钢轨实例分割

以 YOLO26m-seg 的 P3/P4/P5 三尺度模型为基线，分别检验几何监督、掩码重叠约束和高分辨率特征的作用。

| 研究方法 | 核心机制 | 实现 |
| --- | --- | --- |
| **中心线辅助监督（GAS-Rail）** | 从实例标注提取中心线，构建高斯热力图，在 Mask Proto 上增加轻量辅助头，以中心线 BCE 联合训练；目标权重 0.05，辅助头仅在训练时使用。 | [辅助头与损失](core_algorithm/gas_rail/) · [配置](config/train/gas_rail.yaml) |
| **Centerline + Dice** | 保留中心线监督，在实例框内增加 soft Dice 项，系数 0.5，以整体区域重叠补充逐像素约束。 | [损失实现](core_algorithm/gas_rail/criterion.py) · [实验配置](config/experiments/gas_center_dice.yaml) |
| **P2 四尺度模型** | 新增 stride 4 高分辨率分支，融合上采样 P3 与浅层 P2 特征；Mask Proto 分辨率由输入的 1/4 提升至 1/2，新分支从 P3 权重热启动。 | [模型配置](config/model/yolo26m-seg-p2.yaml) · [权重迁移](data_preprocess/transfer_yolo26m_seg_p2.py) |

当前中心线实验关闭方向、平滑和宽度监督；中心线权重采用预热策略。另以 SAM3 文本提示 `steel rail` 作为分割对照：[预测配置](config/predict/sam3_predict.yaml) · [实验模块](experiments/sam3_seg/)。

上述方法是针对实际误差开展的研究方案，其收益以实验结果为准。

### 3. MSLC：多截面结构分组与局部共识钢轨匹配

**Multi-Section Layout & Local Consensus Rail Matching**

MSLC 是当前 Demo 采用的自研匹配算法。它使用多个截面的几何证据，缓解单截面候选映射竞争及整条路径严格共识导致的过度拒绝问题。

| 阶段 | 核心计算 |
| --- | --- |
| 多截面测量 | 在 25%、50%、75% 高度提取两侧钢轨的横向几何位置及间距信息。 |
| 候选对齐 | 各截面分别构建候选映射与允许跳过实例的有序对齐路径。 |
| 结构与局部共识 | 统计单条关联的截面支持率，融合稳定大间距布局、局部间距与中心线趋势。 |
| 最终匹配 | 通过有序动态规划及删边裕度筛选部分一对一关系，保留未匹配或歧义记录。 |

[MSLC 算法实现](core_algorithm/matching/rail_matching_mslc.py)

### 4. 五种自研匹配算法

各算法使用同一图对的逐实例掩码，探索不同几何证据与有序匹配机制。

| 算法 | 核心机制 | 设计目标 |
| --- | --- | --- |
| [单截面基线](core_algorithm/matching/rail_matching.py) | 50% 高度截面、非对称三点间距、仿射映射、有序 DP、竞争映射共识 | 建立可解释的几何基线 |
| **[MSLC](core_algorithm/matching/rail_matching_mslc.py)** | 三截面结构、局部共识、有序 DP、删边裕度 | 缓解过度拒绝，改善配对召回 |
| [GMSA](core_algorithm/matching/rail_matching_gmsa.py) · Global Multi-Section Structural Alignment | 10%–95% 的 18 个截面、跨度曲线 DTW、全局有序 DP | 处理重复排列、局部缺失和中间漏检 |
| [ISA](core_algorithm/matching/rail_matching_isa.py) · Integer-Shift Alignment | 整数错移假设、单调 DP、映射迭代、配对与假设裕度 | 处理近等距轨束的整列错位 |
| [CGM](core_algorithm/matching/rail_matching_cgm.py) · Chain-Graph Matching | 单轨节点、邻边间距、稳定大间隙、链式 DP、两类裕度 | 联合单轨、相邻轨与整束结构证据 |

DP：动态规划；DTW：动态时间规整。各算法的内部支持率与覆盖率用于诊断，不能替代人工真值评价。

## 实验结果

以下均为项目阶段实验的历史实测结果。更换数据、模型或重新划分后，以重新评价的指标为准。

### 1. 跨相机匹配

五种算法使用同一批人工掩码，在 **33 对图像、486 条人工确认关系**上评价。整对正确要求预测关系集合与真值完全一致。

| 算法 | Precision | Recall | F1 | 整对正确 |
| --- | ---: | ---: | ---: | ---: |
| 单截面基线 | 87.58% | 53.70% | 66.58% | 1/33 |
| **MSLC** | **94.70%** | **88.27%** | **91.37%** | **12/33** |
| GMSA | 93.87% | 69.34% | 79.76% | 5/33 |
| ISA | 81.43% | 58.64% | 68.18% | 2/33 |
| CGM | 84.50% | 67.28% | 74.91% | 2/33 |

相较单截面基线，MSLC 的 Precision 提高 **7.12 个百分点**、Recall 提高 **34.57 个百分点**、F1 提高 **24.79 个百分点**。在这批人工掩码评价中，MSLC 的三项指标均为五种算法中最高，因此作为当前 Demo 的匹配方法。

### 2. 实例分割

历史数据划分包含 **57 张验证图与 28 张测试图**。

| 方案 | 验证 Mask mAP50–95 | 测试 Mask mAP50–95 |
| --- | ---: | ---: |
| YOLO26m-seg 三尺度基线 | 62.23% | **69.34%** |
| 三尺度 + 中心线辅助监督 | 62.58% | 69.05% |
| 三尺度 + 中心线辅助监督与 Dice 损失 | **63.74%** | 68.56% |
| YOLO26m-seg P2 四尺度 | 41.07% | 48.80% |
| SAM3 文本提示 `steel rail` | 14.94% | 31.37% |

中心线与 Dice 组合取得最高验证集指标，但未超过三尺度基线的测试集指标；P2 四尺度在本组实验中表现下降。因此目前没有证据表明这些改进带来稳定的测试集收益，当前 Demo 仍选用三尺度基线。

### 3. 从原图到匹配关系

采用三尺度基线与 MSLC，在同一批 **21 对验证图**上评价。预测关系与真值关系的两侧 Mask IoU 均须达到 0.50，并通过一对一关系匹配计分。

| 推理方式 | 关系 F1 |
| --- | ---: |
| 原图单遍分割后匹配 | 44.05% |
| 首遍预测掩码生成有效区域后二遍分割与匹配 | **47.10%** |

二遍分割方案相较单遍方案提高 3.05 个百分点。人工掩码匹配和端到端评价的输入、样本不同，不能将两者差值直接归因于分割误差。

关系评价实现：[relation_eval.py](utils/relation_eval.py)。

## 误差分析

当前关注漏检、断裂和粘连三类典型分割错误。下图左列为人工标注掩码，右列为模型预测掩码。

[![典型实例分割错例](showcase/segmentation/error-types.png)](showcase/segmentation/error-types.png)

这些错误是后续分割改进和关系级误差诊断的重要研究对象。现有中心线监督、Dice 和 P2 实验保留完整正负结果，不将设计目标表述为已证实的效果。

## 工程特性

| 模块 | 已实现能力 |
| --- | --- |
| 数据处理 | 时间配对、采集组划分、LabelMe 转换、ROI 裁剪 |
| 模型训练 | 配置驱动训练、权重迁移、TensorBoard、独立验证与测试 |
| 匹配与标注 | 五种算法、几何诊断、人工配对真值标注及导出 |
| 实验评价 | 掩码评价、关系级评价、算法对比、实验产物归档 |
| 统一入口 | CLI、交互菜单、Windows BAT |
| 测试 | 12 个测试文件，覆盖数据处理、分割后处理、匹配和评价等模块 |

## 快速开始

### 查看运行入口

在项目根目录执行：

```bash
python tools/run_pipeline.py --list-all
python tools/run_pipeline.py yolo-train --dry-run
```

无参数运行 [run_pipeline.py](tools/run_pipeline.py) 可打开交互菜单，Windows 也可使用 [run_pipeline.bat](tools/run_pipeline.bat)。

### 准备环境与数据

历史实验环境为 Python 3.12.16、PyTorch 2.12.1+cu130、torchvision 0.27.1+cu130，依赖支持 CUDA 13.0 的 NVIDIA GPU。

创建环境前，必须将相应版本的第三方源码放入 `ultralytics_src/` 和 `sam3_src/`。完整环境要求、源码版本和 P2 本地补丁限制见 [实验复现指南](docs/reproduction.md#环境与源码依赖)。

```bash
conda env create -f environment.yml
conda activate rail
python -m pip check
```

准备自己的南北图像、LabelMe 标注和预训练权重，完成配置后依次生成训练数据：

```bash
python tools/run_pipeline.py check-data
python tools/run_pipeline.py yolo-data-export
python tools/run_pipeline.py bbox-export
```

### 运行端到端 Demo

将 `WEIGHTS_FILE` 替换为本地训练得到的权重路径：

```bash
python tools/run_pipeline.py rail-match-demo --weights "WEIGHTS_FILE" --limit 5
python tools/run_pipeline.py rail-match-demo --weights "WEIGHTS_FILE" --limit 5 --roi-mode predicted
```

输出包含预览图、`matches.csv` 和 `unmatched.csv`。模型训练、人工真值评价及关系指标生成的完整命令见 [实验复现指南](docs/reproduction.md)。

## 项目结构

```text
annotation/          跨相机匹配真值标注工具
config/              数据、模型、训练、预测与评价配置
core_algorithm/      几何测量、辅助监督、掩码后处理与匹配算法
data_preprocess/     数据检查、格式转换、有效区域处理与权重迁移
experiments/         YOLO、SAM3 实验、算法对比与端到端 Demo
showcase/            精选分割、匹配与误差展示图
tests/               核心算法与数据处理测试
tools/               统一运行入口与本机 Git 工具
utils/               预测、评价、实验归档和绘图等公共工具
docs/                实验复现指南
environment.yml      环境依赖清单
```

## 实验复现与数据说明

本仓库公开项目源码、配置与精选结果图。**原始数据及其标注、跨相机匹配真值、模型权重、完整实验产物和独立管理的第三方源码不随仓库分发。** 因此历史实验结果无法仅凭公开仓库完整复现；使用自己的数据和相应依赖可运行相关流程。

| 文档 | 内容 |
| --- | --- |
| [实验复现指南](docs/reproduction.md) | 环境配置、第三方版本、数据准备、分割训练、匹配评价与 Demo |
| [配置说明](config/README.md) | 配置目录及主要用途 |
| [成果展示](showcase/README.md) | 原始精选结果图及图例 |

## License

项目源码及相关文档采用 [MIT License](LICENSE)。Ultralytics、SAM3 及其模型权重遵循各自的许可与使用条件，不因本仓库采用 MIT License 而改变。
