<div align="center">

# Dual-View Rail Segment Matching

**双视角钢轨实例分割与跨相机关联**

Industrial Computer Vision · Instance Segmentation · Geometric Matching

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.12-EE4C2C?logo=pytorch&logoColor=white)
![YOLO26m-seg](https://img.shields.io/badge/Segmentation-YOLO26m--seg-475569)
[![MIT License](https://img.shields.io/badge/License-MIT-2F855A)](LICENSE)

**简体中文** | [English](README_EN.md)

[算法速览](#算法速览) · [成果展示](#成果展示) · [核心算法](#核心算法) · [实验结果](#实验结果) · [快速开始](#快速开始) · [实验复现](docs/reproduction.md)

</div>

本项目面向高铁轨梁现场的分钢定位任务，输入同一次采集的南北双视角图像，输出逐根钢轨的实例掩码、跨视角共享 ID 与未匹配记录。围绕细长目标分割、透视排列歧义和单侧实例缺失，开展几何感知分割、五种自研匹配算法及端到端验证。

## 算法速览

五种几何关联方法均以南北两侧逐实例掩码为输入，输出允许跳过实例的有序一对一关系。点击算法缩写可查看对应源码。

<p align="center">
  <img src="assets/readme-tables/zh-01.svg" alt="算法速览 — 表格 1">
</p>

<details>
<summary>查看原始表格（可复制）</summary>

<table align="center">
  <thead>
    <tr><th align="left">算法</th><th align="left">核心机制</th></tr>
  </thead>
  <tbody>
    <tr>
      <td valign="middle"><strong>单截面几何匹配</strong><br><a href="core_algorithm/matching/rail_matching.py"><strong>Baseline</strong></a></td>
      <td valign="middle">利用 50% 高度截面的排列与三轨间距比例，<br>拟合横向仿射映射；通过有序动态规划完成允许跳过实例的配对。</td>
    </tr>
    <tr>
      <td valign="middle"><strong>多截面结构分组与<br>局部共识钢轨匹配</strong><br><a href="core_algorithm/matching/rail_matching_mslc.py"><strong>MSLC</strong></a> · <strong>当前采用</strong></td>
      <td valign="middle">融合 25%、50%、75% 截面观测、轨束分组与单条配对的路径共识，<br>借助删边裕度降低歧义与过度拒绝。</td>
    </tr>
    <tr>
      <td valign="middle"><strong>全局多截面结构对齐</strong><br><a href="core_algorithm/matching/rail_matching_gmsa.py"><strong>GMSA</strong></a></td>
      <td valign="middle">比较 18 个截面上的跨锚点跨度曲线，<br>利用受约束的动态时间规整处理局部缺失与纵向采样错位。</td>
    </tr>
    <tr>
      <td valign="middle"><strong>整数错移对齐</strong><br><a href="core_algorithm/matching/rail_matching_isa.py"><strong>ISA</strong></a></td>
      <td valign="middle">显式枚举整列整数错移并拟合横向映射，<br>通过有序动态规划与替代伙伴裕度判断近等距轨束的配对歧义。</td>
    </tr>
    <tr>
      <td valign="middle"><strong>链式图匹配</strong><br><a href="core_algorithm/matching/rail_matching_cgm.py"><strong>CGM</strong></a></td>
      <td valign="middle">将钢轨建模为节点、相邻轨距建模为边，<br>结合节点、邻边及整束稳定大间隙证据裁决错移。</td>
    </tr>
  </tbody>
</table>

</details>

### 核心实验指标

<p align="center">
  <img src="assets/readme-tables/zh-02.svg" alt="核心实验指标 — 表格 2">
</p>

<details>
<summary>查看原始表格（可复制）</summary>

<table align="center">
  <thead>
    <tr>
      <th align="center">MSLC 关系<br>F1</th>
      <th align="center">MSLC<br>精确率</th>
      <th align="center">测试 Mask<br>mAP50–95</th>
      <th align="center">匹配函数<br>中位耗时</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><strong>91.37%</strong><br><sub>人工掩码 · 33 对图像</sub></td>
      <td align="center"><strong>94.70%</strong><br><sub>人工掩码 · 33 对图像</sub></td>
      <td align="center"><strong>69.34%</strong><br><sub>三尺度基线 · 28 张测试图</sub></td>
      <td align="center"><strong>56.30 ms</strong><br><sub>MSLC · 117 个非空图对</sub></td>
    </tr>
  </tbody>
</table>

</details>

## 项目亮点

<p align="center">
  <img src="assets/readme-tables/zh-03.svg" alt="项目亮点 — 表格 3">
</p>

<details>
<summary>查看原始表格（可复制）</summary>

| 技术方向 | 核心贡献 |
| --- | --- |
| 数据工程 | 从现场工况出发限定有效作业区域，先配对再按采集组及时间切分数据；核查的 117 个完整图对均未跨集合。 |
| 几何感知分割 | 基于 YOLO26m-seg 探索中心线辅助监督、逐实例 soft Dice 与 P2 高分辨率分支，结合形态诊断选择分割方案。 |
| 自研跨视角关联 | 设计五种几何匹配方法，利用排列、轨间距、多截面结构及歧义裕度建立可跳过的部分一对一关联。 |
| 人工真值评价 | 自建[关联标注工具](annotation/rail_match_gt/annotate.py)，支持逐根确认、改配及歧义记录，建立 33 对图像、486 条人工确认关系。 |
| 完整实验流程 | 统一掩码接口，支持独立分割评价、人工掩码匹配、原图端到端评价及后处理消融。 |

</details>

当前系统采用 **YOLO26m-seg 三尺度基线 + Mask IoU 去重 + MSLC 多截面局部共识匹配**。默认原图单遍推理，支持预测 ROI 二遍推理。共享 ID 仅在当前图对内有效，并非跨时间追踪 ID。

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

<p align="center">
  <img src="assets/readme-tables/zh-04.svg" alt="2. 细长钢轨实例分割 — 表格 4">
</p>

<details>
<summary>查看原始表格（可复制）</summary>

| 研究方法 | 核心机制 | 实现 |
| --- | --- | --- |
| **中心线辅助监督（GAS-Rail）** | 从实例标注提取中心线，构建高斯热力图，在 Mask Proto 上增加轻量辅助头，以中心线 BCE 联合训练；目标权重 0.05，辅助头仅在训练时使用。 | [辅助头与损失](core_algorithm/gas_rail/) · [配置](config/train/gas_rail.yaml) |
| **Centerline + Dice** | 保留中心线监督，在实例框内增加 soft Dice 项，系数 0.5，以整体区域重叠补充逐像素约束。 | [损失实现](core_algorithm/gas_rail/criterion.py) · [实验配置](config/experiments/gas_center_dice.yaml) |
| **P2 四尺度模型** | 新增 stride 4 高分辨率分支，融合上采样 P3 与浅层 P2 特征；Mask Proto 分辨率由输入的 1/4 提升至 1/2，新分支从 P3 权重热启动。 | [模型配置](config/model/yolo26m-seg-p2.yaml) · [权重迁移](data_preprocess/transfer_yolo26m_seg_p2.py) |

</details>

当前中心线实验关闭方向、平滑和宽度监督；中心线权重采用预热策略。另以 SAM3 文本提示 `steel rail` 作为分割对照：[预测配置](config/predict/sam3_predict.yaml) · [实验模块](experiments/sam3_seg/)。

### 3. MSLC：多截面结构分组与局部共识钢轨匹配

**Multi-Section Layout & Local Consensus Rail Matching**

MSLC 是当前 Demo 采用的自研匹配算法。它使用多个截面的几何证据，缓解单截面候选映射竞争及整条路径严格共识导致的过度拒绝问题。

<p align="center">
  <img src="assets/readme-tables/zh-05.svg" alt="3. MSLC：多截面结构分组与局部共识钢轨匹配 — 表格 5">
</p>

<details>
<summary>查看原始表格（可复制）</summary>

| 阶段 | 核心计算 |
| --- | --- |
| 多截面测量 | 在 25%、50%、75% 高度提取两侧钢轨的横向几何位置及间距信息。 |
| 候选对齐 | 各截面分别构建候选映射与允许跳过实例的有序对齐路径。 |
| 结构与局部共识 | 统计单条关联的截面支持率，融合稳定大间距布局、局部间距与中心线趋势。 |
| 最终匹配 | 通过有序动态规划及删边裕度筛选部分一对一关系，保留未匹配或歧义记录。 |

</details>

[MSLC 算法实现](core_algorithm/matching/rail_matching_mslc.py)

### 4. 其他几何匹配方法

除最终选用的 MSLC 外，项目探索了不同的结构证据与匹配裁决方式。

#### 单截面几何匹配（Baseline）

在南北两侧 50% 高度截面测量钢轨中心，统一排序方向，用三轨间距比例建立锚点并拟合横向仿射映射。动态规划在配对、跳过南侧实例、跳过北侧实例三种转移中选择最低累计代价，结合竞争路径的一致性筛选关系。

[算法源码](core_algorithm/matching/rail_matching.py)

#### 全局多截面结构对齐（GMSA）

**Global Multi-Section Structural Alignment**

在中间实例漏检时，只要两端锚点仍可测量，就可以利用跨锚点跨度比较整段轨束。在 10%–95% 高度采样 18 个截面，以截面中位相邻轨距归一化跨度，对南北对数跨度曲线执行受约束的动态时间规整（DTW），再联合局部间距进行全局有序求解。

[算法源码](core_algorithm/matching/rail_matching_gmsa.py)

#### 整数错移对齐（ISA）

**Integer-Shift Alignment**

将近等距轨束的整体错位建模为整数错移假设，即南侧第 i 根与北侧第 i+k 根生成初始候选。每个假设拟合横向映射并执行单调动态规划，最终比较替代伙伴的完整路径代价与不同错移假设的代价。无需跨度曲线 DTW，可减少求解耗时。

[算法源码](core_algorithm/matching/rail_matching_isa.py)

#### 链式图匹配（CGM）

**Chain-Graph Matching**

将钢轨实例作为链式图节点、相邻轨距作为边，在有序链式动态规划中融合位置残差、宽度、邻域间距指纹，并比较对齐区间内稳定大间隙的数量。结合配对裕度与错移裕度评价候选，探索整束布局对配对歧义的裁决作用。

[算法源码](core_algorithm/matching/rail_matching_cgm.py)

## 实验结果

### 1. 跨相机匹配

**33 对图像（21 对验证、12 对测试） · 486 条人工确认关系 · 人工掩码输入**

<p align="center">
  <img src="assets/readme-tables/zh-06.svg" alt="1. 跨相机匹配 — 表格 6">
</p>

<details>
<summary>查看原始表格（可复制）</summary>

| 算法 | F1 | Precision | Recall | 误配率 | 整对正确 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline**<br><sub>单截面基线</sub> | 66.58% | 87.58% | 53.70% | 12.42% | 1/33 |
| **MSLC**<br><sub>多截面局部共识</sub> | **91.37%** | **94.70%** | **88.27%** | **5.30%** | **12/33** |
| **GMSA**<br><sub>全局多截面对齐</sub> | 79.76% | 93.87% | 69.34% | 6.13% | 5/33 |
| **ISA**<br><sub>整数错移对齐</sub> | 68.18% | 81.43% | 58.64% | 18.57% | 2/33 |
| **CGM**<br><sub>链式图匹配</sub> | 74.91% | 84.50% | 67.28% | 15.50% | 2/33 |

</details>

整对正确要求预测关系集合与人工真值完全一致。MSLC 输出 453 条关系，其中 429 条正确，57 条真值关系未找回。

<p align="center">
  <img src="assets/readme-tables/zh-07.svg" alt="1. 跨相机匹配 — 表格 7">
</p>

<details>
<summary>查看原始表格（可复制）</summary>

| 相对单截面基线的提升 | 数值 |
| :--- | :---: |
| F1 | **+24.79 pp** |
| Recall | **+34.57 pp** |
| Precision | **+7.12 pp** |

</details>

MSLC 在本组评价中的精确率、召回率和 F1 均为五种方法中最高，因此作为当前系统匹配算法。

### 2. 实例分割

**验证集：57 张图、957 个标注实例 · 测试集：28 张图、376 个标注实例**

<p align="center">
  <img src="assets/readme-tables/zh-08.svg" alt="2. 实例分割 — 表格 8">
</p>

<details>
<summary>查看原始表格（可复制）</summary>

<table>
  <thead>
    <tr><th rowspan="2" align="left" valign="middle">分割方案</th><th colspan="2" align="center">验证集 · Validation</th><th colspan="2" align="center">测试集 · Test</th></tr>
    <tr><th>mAP50</th><th>mAP50–95</th><th>mAP50</th><th>mAP50–95</th></tr>
  </thead>
  <tbody>
    <tr><td>YOLO26m-seg 三尺度基线</td><td align="center">87.29%</td><td align="center">62.23%</td><td align="center"><strong>94.57%</strong></td><td align="center"><strong>69.34%</strong></td></tr>
    <tr><td>三尺度 + 中心线辅助监督</td><td align="center">86.70%</td><td align="center">62.58%</td><td align="center">91.15%</td><td align="center">69.05%</td></tr>
    <tr><td>三尺度 + 中心线与 Dice</td><td align="center"><strong>90.22%</strong></td><td align="center"><strong>63.74%</strong></td><td align="center">91.78%</td><td align="center">68.56%</td></tr>
    <tr><td>YOLO26m-seg P2 四尺度</td><td align="center">71.16%</td><td align="center">41.07%</td><td align="center">76.78%</td><td align="center">48.80%</td></tr>
    <tr><td>SAM3 · steel rail</td><td align="center">30.29%</td><td align="center">14.94%</td><td align="center">58.39%</td><td align="center">31.37%</td></tr>
  </tbody>
</table>

</details>

表中为 Mask mAP，最优值按列加粗。四个 YOLO26m-seg 方案使用内容裁剪图、1280 输入尺寸与随机种子 42；P2 的 batch 为 1，其余为 4。独立评估采用 0.25 候选置信度及 0.65 掩码 IoU 去重门限。SAM3 使用填灰图和预训练权重，固定文本提示 `steel rail`。

中心线与 Dice 组合的验证集 mAP50–95 提高 1.51 个百分点，三尺度基线取得最高测试集 mAP50–95。结合下游关联对漏检的敏感性，系统选用三尺度基线。

### 3. 掩码形态诊断与去重消融

验证集诊断使用框 NMS 后、掩码去重前的预测，检查钢轨断裂和漏检。

<p align="center">
  <img src="assets/readme-tables/zh-09.svg" alt="3. 掩码形态诊断与去重消融 — 表格 9">
</p>

<details>
<summary>查看原始表格（可复制）</summary>

| YOLO26m-seg 方案 | 断裂数 | 漏检数 |
| :--- | :---: | :---: |
| 三尺度基线 | 40 | **40** |
| 三尺度 + 中心线 | 27 | 66 |
| 三尺度 + 中心线与 Dice | **17** | 61 |
| P2 四尺度 | 41 | 55 |

</details>

中心线与 Dice 组合将断裂数由 40 降至 17（减少 **57.50%**），体现形态连续性改善；同时漏检增加，说明连续性与召回之间存在取舍。

掩码去重按置信度排序，以框 IoU 预筛并在框、掩码 IoU 均超过 0.65 时抑制低分候选。

<p align="center">
  <img src="assets/readme-tables/zh-10.svg" alt="3. 掩码形态诊断与去重消融 — 表格 10">
</p>

<details>
<summary>查看原始表格（可复制）</summary>

| 验证集固定预测消融 | 去重前 | IoU 0.65 去重后 |
| :--- | :---: | :---: |
| 误检数 | 275 | **120** |
| 正确检出数 | 860 | **860** |

</details>

误检减少 **56.36%**，正确检出数保持不变。测试集误检由 96 降至 33，正确检出减少 1 个。

### 4. 匹配计算效率

**117 个非空图对 · 人工掩码批量评价 · 匹配函数耗时中位数**

<p align="center">
  <img src="assets/readme-tables/zh-11.svg" alt="4. 匹配计算效率 — 表格 11">
</p>

<details>
<summary>查看原始表格（可复制）</summary>

| 算法 | 中位耗时 |
| :--- | :---: |
| **MSLC** · 多截面局部共识 | **56.30 ms** |
| GMSA · 全局多截面对齐 | 388.26 ms |
| ISA · 整数错移对齐 | 91.52 ms |

</details>

ISA 相较 GMSA 的中位耗时之比约为 4.24×，通过避免跨度曲线 DTW 降低计算开销。

### 5. 从原图到匹配关系

**21 对验证图 · 340 条人工确认关系**

两种推理方式均使用 YOLO26m-seg 三尺度基线、MSLC 与掩码去重。关系正确要求预测关系的南北掩码均与同一条真值关系的对应掩码达到指定 IoU，并进行一对一关系计分。

<p align="center">
  <img src="assets/readme-tables/zh-12.svg" alt="5. 从原图到匹配关系 — 表格 12">
</p>

<details>
<summary>查看原始表格（可复制）</summary>

| 推理方式 | 双侧 IoU | F1 | Precision | Recall | 正确关系数 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 原图单遍 | 0.50 | 44.05% | **65.32%** | 33.24% | 113 |
| 预测 ROI 二遍 | 0.50 | **47.10%** | 61.32% | **38.24%** | **130** |
| 原图单遍 | 0.75 | 30.02% | 44.51% | 22.65% | 77 |
| 预测 ROI 二遍 | 0.75 | **38.77%** | **50.47%** | **31.47%** | **107** |

</details>

IoU 0.50 下，二遍推理多找回 17 条正确关系，F1 提高 3.05 个百分点，精确率下降 4.00 个百分点；每图对中位耗时从 0.88 s 增至 1.55 s。同一批 21 对验证图使用人工掩码时，MSLC 的关系 F1 为 90.72%。

关系评价实现：[relation_eval.py](utils/relation_eval.py)。

## 误差分析

当前关注漏检、断裂和粘连三类典型分割错误。下图左列为人工标注掩码，右列为模型预测掩码。

[![典型实例分割错例](showcase/segmentation/error-types.png)](showcase/segmentation/error-types.png)

这些典型形态误差用于指导中心线监督、掩码去重和有效作业区域的设计，并帮助分析分割误差对下游关联的影响。

## 工程特性

<p align="center">
  <img src="assets/readme-tables/zh-13.svg" alt="工程特性 — 表格 13">
</p>

<details>
<summary>查看原始表格（可复制）</summary>

| 模块 | 已实现能力 |
| --- | --- |
| 数据处理 | 时间配对、采集组划分、LabelMe 转换、ROI 裁剪 |
| 模型训练 | 配置驱动训练、权重迁移、TensorBoard、独立验证与测试 |
| 匹配与标注 | 五种算法、几何诊断、人工配对真值标注及导出 |
| 实验评价 | 掩码评价、关系级评价、算法对比、实验产物归档 |
| 统一入口 | CLI、交互菜单、Windows BAT |
| 测试 | 12 个测试文件，覆盖数据处理、分割后处理、匹配和评价等模块 |

</details>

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

<p align="center">
  <img src="assets/readme-tables/zh-14.svg" alt="实验复现与数据说明 — 表格 14">
</p>

<details>
<summary>查看原始表格（可复制）</summary>

| 文档 | 内容 |
| --- | --- |
| [实验复现指南](docs/reproduction.md) | 环境配置、第三方版本、数据准备、分割训练、匹配评价与 Demo |
| [配置说明](config/README.md) | 配置目录及主要用途 |
| [成果展示](showcase/README.md) | 原始精选结果图及图例 |

</details>

## License

项目源码及相关文档采用 [MIT License](LICENSE)。Ultralytics、SAM3 及其模型权重遵循各自的许可与使用条件，不因本仓库采用 MIT License 而改变。
