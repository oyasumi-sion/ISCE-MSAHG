# ISCE-MSAHG

> Individual-State and Continuous-Environment Enhanced Multifaceted Scenario-Aware Hypergraph Learning for Next POI Recommendation

ISCE-MSAHG 是一个面向下一兴趣点（Next POI）推荐的轻量研究原型。项目以 MSAHG 为 backbone，在全局多场景超图之外显式建模用户当前会话与历史会话状态，并通过锚定软场景和动态门控完成个体状态与群体规律的协同。

![ISCE-MSAHG architecture](assets/ISCE-MSAHG_architecture.png)

## 方法概览

MSAHG 从全部用户中学习 Local/Tourist、Workday/Weekend、Downtown/Suburban 等粗粒度场景规律。ISCE-MSAHG 在保留多场景超图结构的基础上增加三个模块：

1. **个体状态编码器**：使用双 GRU 编码当前会话和当前时刻之前已完成的历史会话；
2. **锚定软场景**：以粗场景作为先验锚点，学习连续、可混合的会话状态；
3. **动态融合门**：按样本融合全局图分数与个体状态分数，输出下一 POI 排名。

所有用户共享同一模型。状态分支只改变当前查询调用共享知识的方式，不会为每位用户单独训练模型。

## 实验摘要

所有方法采用相同的用户内时间划分、训练集构图、验证集选模、完整候选 POI 排名和测试协议。表中指标是六个相互重叠场景边际组的描述性 macro。

### 数据集特征

| 数据集 | 来源 | 用户 | 候选 POI | 训练轨迹 | 主要特征与实验作用 |
|---|---|---:|---:|---:|---|
| NYC | MSAHG 作者公开 sample 的衍生版本 | 159 | 6,870 | 1,874 | 规模最小，候选空间相对训练轨迹较大，用于检验稀疏条件下的表现。 |
| London | Foursquare TIST2015 | 197 | 3,209 | 5,220 | 候选 POI 最少，用于小规模跨城市验证。 |
| Chicago | Foursquare TIST2015 | 200 | 3,580 | 6,643 | 数据规模居中，同时用于多随机种子稳定性检查。 |
| Singapore | Foursquare TIST2015 | 200 | 4,488 | 9,794 | 四个小数据集中训练轨迹最多，用于观察较高交互密度下的收益。 |
| Tokyo | Foursquare TSMC2014 | 1,490 | 6,460 | 38,672 | 用户数和训练轨迹显著增加，是主要的大规模验证集。 |

NYC 沿用作者公开样例的场景定义；London、Chicago 和 Singapore 采用统一的 TIST2015 处理流程，并删除私人住宅类 POI；Tokyo 从 TSMC2014 原始签到构建。所有数据集均按用户时间顺序划分，图结构仅由训练集生成。

### 统一结果比较

对比方法包括多场景超图 backbone **MSAHG**、长短期序列模型 **DeepMove**、多视图超图模型 **DCHL**，以及本文方法 **ISCE-MSAHG**。粗体表示同一数据集上的最优结果。

| 数据集 | 方法 | Acc@1 | Acc@5 | Acc@10 | Acc@20 | MRR |
|---|---|---:|---:|---:|---:|---:|
| NYC | MSAHG | .1874 | .4471 | **.5496** | .6213 | .3038 |
|  | DeepMove | .2452 | .4679 | .5017 | .5264 | .3396 |
|  | DCHL | .1956 | .4483 | .5361 | **.6391** | .3095 |
|  | **ISCE-MSAHG** | **.2537** | **.4787** | .5185 | .5363 | **.3474** |
| London | MSAHG | .1590 | .3760 | .4302 | .4737 | .2530 |
|  | DeepMove | .2178 | .3966 | .4515 | .4923 | .2943 |
|  | DCHL | .1528 | .3824 | **.4825** | **.5643** | .2591 |
|  | **ISCE-MSAHG** | **.2194** | **.4000** | .4557 | .4984 | **.2991** |
| Chicago | MSAHG | .1497 | .3402 | .4180 | .4607 | .2329 |
|  | DeepMove | .1888 | .3567 | .4293 | .4816 | .2651 |
|  | DCHL | .1527 | .3494 | **.4612** | **.5475** | .2471 |
|  | **ISCE-MSAHG** | **.1899** | **.3607** | .4264 | .4800 | **.2669** |
| Singapore | MSAHG | .1297 | .2895 | .3525 | .4019 | .2031 |
|  | DeepMove | .1665 | .3313 | .3922 | .4523 | .2445 |
|  | DCHL | .1282 | .2819 | .3735 | .4485 | .2076 |
|  | **ISCE-MSAHG** | **.1776** | **.3463** | **.4009** | **.4682** | **.2560** |
| Tokyo | MSAHG | .1974 | .4397 | .5371 | **.6196** | .3120 |
|  | DeepMove | .2680 | .4505 | .5111 | .5557 | .3523 |
|  | DCHL | .2009 | .4464 | .5321 | .6071 | .3152 |
|  | **ISCE-MSAHG** | **.2771** | **.4781** | **.5411** | .5908 | **.3680** |

当前结果属于预研。ISCE-MSAHG 在五个数据集的 Acc@1 和 MRR 上均取得当前四种方法中的最优结果；DCHL 与 MSAHG 在部分 Acc@10/20 指标上更强，说明全局超图结构仍具有长列表覆盖优势。

## 仓库结构

```text
ISCE-MSAHG/
├── README.md
├── environment.yml
├── code/
│   ├── baselines/
│   │   ├── MSAHG/                # backbone、APS 与训练入口
│   │   ├── DCHL/                 # DCHL 模型与训练入口
│   │   └── DeepMove/             # DeepMove 模型与训练入口
│   ├── ISCE-MSAHNG/              # 本文方法、状态预训练与训练入口
│   └── common/                   # 数据、评测、预处理、审计与测试
├── scripts/
│   └── run_tokyo_pipeline.sh     # 数据构建到完整对比的一键流程
├── results/                       # 可复核的 JSON 结果与审计记录
└── assets/                        # README 使用的模型架构图
```

## 环境安装

推荐使用 Linux、Python 3.10 和支持 CUDA 的 PyTorch：

```bash
conda env create -f environment.yml
conda activate isce-msahg
```

随后安装与本机驱动匹配的 PyTorch。RTX 50 系显卡建议使用支持 Blackwell 的 CUDA 构建；本项目已在 PyTorch 2.8、CUDA 12.8 环境运行。

## 数据准备

由于数据许可和仓库体积限制，本仓库不分发 Foursquare 原始数据或派生 pickle。TSMC2014 原始文件可由数据集发布页面获取。以 Tokyo 为例：

```bash
python code/common/prepare_tsmc2014_city.py \
  --raw-file /path/to/dataset_TSMC2014_TKY.txt \
  --output-dir data/processed/TKY_TSMC2014_subset \
  --dataset-name TKY_TSMC2014_subset \
  --city-name Tokyo \
  --city-center-lat 35.681236 \
  --city-center-lon 139.767125 \
  --user-fraction 0.70 \
  --sampling-seed 2023 \
  --min-train-poi-count 5 \
  --tourist-threshold 0.05 \
  --downtown-radius-km 10

python code/common/audit_tsmc2014_reconstruction.py \
  --data-dir data/processed/TKY_TSMC2014_subset
```

处理后的目录应包含 `train/valid/test` 对应的轨迹、时间、POI 坐标与场景标签 pickle，以及 `split_manifest.json` 和 `audit_report.json`。下载数据、派生数据、checkpoint 和训练输出均由 `.gitignore` 排除。

## 一键运行

一键流程依次完成数据构建、审计、MSAHG、DeepMove、DCHL、状态塔预训练、ISCE-MSAHG 和两组消融：

```bash
bash scripts/run_tokyo_pipeline.sh \
  /path/to/dataset_TSMC2014_TKY.txt
```

脚本没有自动超时；已完成阶段会根据结果标记跳过，可在中断后继续。常用覆盖参数如下：

```bash
PYTHON_BIN=/path/to/python DEVICE_ID=0 SEED=2023 \
BATCH_SIZE=200 EVAL_BATCH_SIZE=256 \
bash scripts/run_tokyo_pipeline.sh /path/to/dataset_TSMC2014_TKY.txt
```

## 分步运行

训练 MSAHG：

```bash
python code/baselines/MSAHG/run_clean.py \
  --dataset TKY_TSMC2014_subset \
  --data_dir data/processed/TKY_TSMC2014_subset \
  --save_dir outputs/TKY_TSMC2014_subset/MSAHG \
  --seed 2023 --deviceID 0 --aps_mode on
```

训练 DeepMove 与 DCHL：

```bash
python code/baselines/DeepMove/run.py \
  --data_dir data/processed/TKY_TSMC2014_subset \
  --save_dir outputs/TKY_TSMC2014_subset/DeepMove \
  --seed 2023 --deviceID 0

python code/baselines/DCHL/run.py \
  --data_dir data/processed/TKY_TSMC2014_subset \
  --save_dir outputs/TKY_TSMC2014_subset/DCHL \
  --seed 2023 --deviceID 0
```

预训练个体状态塔并训练 ISCE-MSAHG：

```bash
python code/ISCE-MSAHNG/run_state_pretrain.py \
  --data_dir data/processed/TKY_TSMC2014_subset \
  --save_dir outputs/TKY_TSMC2014_subset/state_pretrain \
  --seed 2023 --deviceID 0

python code/ISCE-MSAHNG/run.py \
  --data_dir data/processed/TKY_TSMC2014_subset \
  --backbone_checkpoint outputs/TKY_TSMC2014_subset/MSAHG/TKY_TSMC2014_subset.pt \
  --state_checkpoint outputs/TKY_TSMC2014_subset/state_pretrain/individual_state.pt \
  --save_dir outputs/TKY_TSMC2014_subset/ISCE \
  --seed 2023 --deviceID 0
```

消融参数：

- 去掉软场景：`--disable_scenes`；
- 仅个体状态：`--disable_scenes --disable_graph`；
- 场景数、锚点强度和温度：`--num_scenes`、`--anchor_weight`、`--scene_temperature`。

## 测试

不依赖真实数据的测试可直接运行；需要本地数据的协议测试会自动跳过：

```bash
PYTHONPATH=code/common:code/baselines/MSAHG \
python -m unittest discover -s code/common/tests -v
```

## 方法来源与许可

| 方法 | 来源 | 固定版本 | 许可 | 本仓库目录 |
|---|---|---|---|---|
| MSAHG | <https://github.com/COCOMiss/MSAHG> | `3d74d70c852c56adcc09d907488410be5eda2744` | MIT | `code/baselines/MSAHG/` |
| DCHL | <https://github.com/icmpnorequest/SIGIR2024_DCHL> | `307cadf4fca7d49d71c14ebcb535da7953a51439` | Apache-2.0 | `code/baselines/DCHL/` |
| DeepMove | <https://github.com/vonfeng/DeepMove> | `6a969a430e177e87004ca39bea4adba93072bcad` | GPL-2.0 | `code/baselines/DeepMove/` |
