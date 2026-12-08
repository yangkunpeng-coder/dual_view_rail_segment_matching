# 实验复现指南

[返回项目首页](../README.md) · [配置说明](../config/README.md)

本指南保留项目原有完整运行步骤与方法说明。所有命令均从项目根目录执行，文档中的相对链接指向仓库内对应文件。

公开仓库不包含原始数据及标注、匹配真值、训练权重、完整实验产物或独立管理的第三方源码。以下为使用自备数据与依赖的运行流程，不保证复现历史数值。历史 P2 实验另需原本地验证补丁，公开仓库不含该补丁源码。

## 运行方式

### 环境与源码依赖

环境配置见 [environment.yml](../environment.yml)，使用 Python 3.12.16、PyTorch 2.12.1+cu130 和 torchvision 0.27.1+cu130，需要支持 CUDA 13.0 的 NVIDIA GPU 环境。

环境文件以可编辑方式安装以下两套独立管理的源码，创建环境前需将对应版本放到项目根目录。

| 本地目录 | 源码来源 | 实验使用版本 |
| --- | --- | --- |
| `ultralytics_src/` | [Ultralytics](https://github.com/ultralytics/ultralytics) | 官方基准 `675c55692`，叠加本地 P2 验证补丁后的提交为 `9c69b49d7` |
| `sam3_src/` | [Meta SAM3](https://github.com/facebookresearch/sam3) | `f1647e8` |

Ultralytics 的本地补丁将验证时固定为 4 的掩码原型比例改为按模型最小 stride 推导：三尺度为 4，P2 四尺度为 2；复现 P2 需使用含该补丁的源码。

在项目根目录执行：

```console
conda env create -f environment.yml
conda activate rail
python -m pip check
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.version.cuda); print(torch.cuda.is_available())"
python -c "import ultralytics, sam3; print(ultralytics.__file__); print(sam3.__file__)"
```

Windows PowerShell 会话在运行前设置 UTF-8 与显存分配选项：

```powershell
chcp 65001 | Out-Null
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
```

Linux 终端在训练与推理前执行 `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。

### 准备本地数据与权重

默认数据根目录为 `data/rail_data/`，可在 [数据路径配置](../config/data/rail_data.yaml) 中修改 `dataset_path`，路径相对于项目根目录。两侧文件名使用 14 位采集时间 `YYYYMMDDHHMMSS`，训练和掩码评价需要同名 LabelMe JSON，每根钢轨标为一个 `rail` 多边形。

```text
data/rail_data/
├── south/
│   ├── YYYYMMDDHHMMSS.png
│   └── YYYYMMDDHHMMSS.json
└── north/
    ├── YYYYMMDDHHMMSS.png
    └── YYYYMMDDHHMMSS.json
```

YOLO 预训练权重放到 `pretrain_pt/yolo26m-seg.pt`，可在环境安装完成后下载：

```console
python -c "from ultralytics.utils.downloads import attempt_download_asset; print(attempt_download_asset('pretrain_pt/yolo26m-seg.pt'))"
```

运行 SAM3 对照时，从 [Meta SAM3 模型页](https://huggingface.co/facebook/sam3) 获取权重，放到 `pretrain_pt/sam3.pt`，并在 [SAM3 预测配置](../config/predict/sam3_predict.yaml) 中设置提示词。

### 统一入口与数据处理

[tools/run_pipeline.py](../tools/run_pipeline.py) 无参数运行时打开分组菜单，带阶段名时直接执行。Windows 也可双击 [run_pipeline.bat](../tools/run_pipeline.bat)。

```console
python tools/run_pipeline.py --list-all
python tools/run_pipeline.py yolo-train -h
python tools/run_pipeline.py yolo-train --dry-run
```

首次生成训练数据，依次执行：

```console
python tools/run_pipeline.py check-data
python tools/run_pipeline.py yolo-data-export
python tools/run_pipeline.py bbox-export
```

数据导出使用 [有效区域配置](../config/data/rail_roi.yaml)，生成填灰数据集 `data/clop_seg/` 和裁去外围灰边的数据集 `data/clop_seg_bbox/`。上游数据变更后按顺序重建，并给 `bbox-export` 加 `--refresh`。配对预览、成对标注导出和几何诊断可分别使用 `view-data`、`pair-export`、`geometry` 阶段。

### 分割训练与评价

默认 `yolo-train` 启用中心线辅助监督。训练三尺度基线时，复制 [默认训练配置](../config/train/train_rail_seg.yaml) 为 `config/experiments/three_scale_baseline.yaml`，设置 `gas.enabled: false`，保持 `p2.enabled: false`，再通过 `--config` 指定。

```console
python tools/run_pipeline.py yolo-train --config config/experiments/three_scale_baseline.yaml
python tools/run_pipeline.py yolo-train
python tools/run_pipeline.py yolo-train --config config/experiments/gas_center_dice.yaml
python tools/run_pipeline.py p2-init
python tools/run_pipeline.py yolo-train --config config/experiments/p2_four_scale.yaml
```

P2 训练先执行 `p2-init` 生成热启动权重；复现表中的历史 P2 实验时，将其 [实验配置](../config/experiments/p2_four_scale.yaml) 的顶层 `batch` 设为 `1`。

YOLO 每次训练在 `out/yolo_seg/` 下建立独立实验目录，保存配置、环境记录、训练曲线及最优权重，并自动执行独立验证和测试。以下 `RUN_DIR` 替换为本机实验目录，叠加图按需通过 `--overlays` 生成。

```console
python tools/run_pipeline.py yolo-valid --run "RUN_DIR" --overlays
python tools/run_pipeline.py yolo-test --run "RUN_DIR" --overlays
python tools/run_pipeline.py mask-analyze --run "RUN_DIR"
python tools/run_pipeline.py sam3-valid
python tools/run_pipeline.py sam3-test
python tools/run_pipeline.py seg-compare
```

YOLO 指标位于实验目录的 `valid/<时间戳>/metrics/evaluation.csv` 与 `test/<时间戳>/metrics/evaluation.csv`；SAM3 产物位于 `out/sam3_seg/`。`seg-compare` 对比已有独立验证结果；实验汇总使用 [报告清单](../config/eval/experiment_report.yaml) 和 `seg-report` 阶段。

### 匹配对比与人工真值评价

准备好本地图像及 LabelMe 掩码后，运行五种匹配算法的统一对比：

```console
python tools/run_pipeline.py match-eval
```

结果位于 `out/evaluate_rail_match/<时间戳>/`，包含算法对比报告、配对表和几何诊断。首次可加 `--max-pairs 5` 抽样检查。

使用自己的数据建立跨相机匹配真值，再评价配对正确性：

```console
python tools/run_pipeline.py gt-manifest
python tools/run_pipeline.py gt-annotate --split valid
python tools/run_pipeline.py gt-annotate --split test
python tools/run_pipeline.py gt-export
python tools/run_pipeline.py gt-eval-algo
```

标注结果保存在本地 `data/rail_match_gt/`，真值评价写入 `out/rail_match_label/gt/<时间戳>/`。更换数据时，需同步检查 [真值配置](../config/eval/rail_match_gt.yaml) 中的划分路径和历史排除项 `excluded_pairs`。

### 端到端 Demo

将 `WEIGHTS_FILE` 替换为训练得到的最优权重路径，分别运行原图单遍分割和预测有效区域二遍分割：

```console
python tools/run_pipeline.py rail-match-demo --weights "WEIGHTS_FILE" --limit 5
python tools/run_pipeline.py rail-match-demo --weights "WEIGHTS_FILE" --limit 5 --roi-mode predicted
```

已建立并复核本地匹配真值后，可对指定划分计算关系级指标：

```console
python tools/run_pipeline.py rail-match-demo --weights "WEIGHTS_FILE" --gt-split valid --limit 0 --roi-mode predicted
```

结果保存在 `out/rail_match_demo/<时间戳>/`，包含 `previews/`、`matches.csv` 和 `unmatched.csv`；指定 `--gt-split` 时另有 `relation_metrics.csv`。

## 详细方法设计

### 单摄像头实例分割：中心线辅助监督与高分辨率特征

以 YOLO26m-seg 的 P3/P4/P5 三尺度模型为基线，分别检验几何监督、区域重叠约束与高分辨率特征对钢轨分割的作用。

| 方案 | 修改目的 | 原理与实现 |
| --- | --- | --- |
| 三尺度 + 中心线辅助监督 | 强化细长钢轨的中心结构表达，尝试缓解中段缺口和断裂。 | 从实例标注提取中心线并生成高斯热力图，在 Mask 原型上接轻量辅助头，以中心线 BCE 与原生分割损失联合训练。当前中心线权重为 0.05，方向、平滑和宽度监督关闭；辅助头只在训练时参与损失计算，推理仍使用原实例分割输出。[训练配置](../config/train/train_rail_seg.yaml) · [辅助头与损失](../core_algorithm/gas_rail/) |
| 三尺度 + 中心线辅助监督与 Dice 损失 | 在中心结构监督之外，直接约束实例区域重叠，尝试改善细窄前景的覆盖完整性。 | 保留中心线监督，在每个实例框内为原生掩码损失叠加 soft Dice 项，系数为 0.5，以预测掩码与真值的整体重叠补充逐像素约束。[实验配置](../config/experiments/gas_center_dice.yaml) · [Dice 实现](../core_algorithm/gas_rail/criterion.py) |
| YOLO26m-seg P2 四尺度 | 提高远端窄轨和小尺度钢轨的特征分辨率，检验增加浅层分支的收益。 | 在 P3/P4/P5 基础上增加 stride 4 的 P2 分支，融合上采样的 P3 与浅层 P2 特征；掩码原型由输入的 1/4 提升到 1/2 分辨率，新分支从 P3 权重热启动。[模型结构](../config/model/yolo26m-seg-p2.yaml) · [权重迁移](../data_preprocess/transfer_yolo26m_seg_p2.py) |

另以 SAM3 文本提示 `steel rail` 作为分割对照，配置与入口分别位于 [SAM3 预测配置](../config/predict/sam3_predict.yaml) 和 [SAM3 实验模块](../experiments/sam3_seg/)。

### 自研南北钢轨匹配

各算法接收同一图对的两侧逐实例掩码，利用有序约束求部分一对一匹配，并保留证据不足的未匹配或歧义记录。

| 算法与实现 | 算法全称 | 设计目的 | 核心原理 |
| --- | --- | --- | --- |
| [单截面基线](../core_algorithm/matching/rail_matching.py) | 单截面有序一对一钢轨匹配 | 建立基于几何位置和间距的可解释基线，处理两侧实例数量不同的情况。 | 以 50% 高度截面中心为主位置，反向归一化南侧横坐标；用不对称三点间距生成仿射映射，在各映射下用允许跳过实例的有序动态规划求解，再以竞争映射共识和删边代价筛选配对。 |
| [MSLC](../core_algorithm/matching/rail_matching_mslc.py) | Multi-Section Layout & Local Consensus Rail Matching<br>多截面结构分组与局部共识钢轨匹配 | 补充单截面证据，缓解竞争映射下整条路径严格共识造成的过度拒绝。 | 在 25%、50%、75% 三个截面分别生成候选映射与对齐路径，统计单条关联的截面支持率；结合稳定大间距布局、局部间距和中心线趋势，再以有序动态规划及删边裕度确定最终关系。 |
| [GMSA](../core_algorithm/matching/rail_matching_gmsa.py) | Global Multi-Section Structural Alignment<br>全局多截面结构对齐 | 利用沿钢轨纵向变化的整体结构，处理重复排列、局部缺失和中间漏检。 | 在 10%–95% 高度的 18 个截面测量归一化间距与跨锚点跨度，通过受约束动态时间规整（DTW）比较跨度曲线，允许间距子序列合并；全局动态规划搜索有序锚点路径，以近优路径、方向共识和配对排除裕度判断可靠性。 |
| [ISA](../core_algorithm/matching/rail_matching_isa.py) | Integer-Shift Alignment<br>整数错移对齐 | 显式处理近等距轨束的整列错位，探索减少 DTW 计算开销的匹配路线。 | 以整数错移和稳定大间隙生成少量映射假设，迭代执行单调动态规划与映射重估；分别比较更换伙伴、更换错移假设后的完整路径代价，利用配对裕度和假设裕度拒绝歧义。 |
| [CGM](../core_algorithm/matching/rail_matching_cgm.py) | Chain-Graph Matching<br>链式图匹配 | 联合单轨、相邻钢轨与整束排列证据，检验图结构约束能否改善整列错位裁决。 | 以钢轨为节点、相邻间距为边，枚举整数错移并拟合映射；将节点位置与宽度、邻边间距和整束稳定大间隙一致性共同计入代价，使用链式动态规划与两类裕度完成判定。 |
