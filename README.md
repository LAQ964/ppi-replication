# 预测辅助推断（PPI）实验复现

[![Reproduction checks](https://github.com/LAQ964/ppi-replication/actions/workflows/check.yml/badge.svg)](https://github.com/LAQ964/ppi-replication/actions/workflows/check.yml)

在给定少量标签和大量预测时，怎样判断预测能否提高推断精度？这个仓库收录综述第 5、6 章和补充材料的统计实验，比较仅标签估计、原始 PPI、调权、再校准和分层抽样，并检验依据同一批标签选择方法后，置信区间的覆盖率如何变化。

复现从**固定的标签与预测评分**开始。仓库保留重抽样、估计、区间构造、结果汇总和图表核对的代码。原始特征、模型权重、上游模型训练和论文全文不在发布范围内。全部推断使用 CPU。

| 想做什么 | 入口 | 需要哪些数据 |
|---|---|---|
| 核对表 5.1–5.7、表 6.1 的总体值与频率、补充表 C.1–C.11 和 3 张实验图 | `python reproduce.py check` | 仓库内汇总表，Python 标准库即可 |
| 从逐条观测复算银行诊断、脉冲星选择效应和收益区间 | `python reproduce.py examples` | 仓库内评分，安装依赖后可离线运行 |
| 重跑某组实验 | `python reproduce.py experiment --group budget` | 见[实验索引](docs/EXPERIMENTS.md) |
| 从固定评分重跑全部统计实验，核对 18 份汇总结果 | `python reproduce.py full --jobs 4` | 另需 3 份上游评分文件，见[数据说明](docs/DATA.md) |

## 快速开始

推荐 Linux x86-64 和 Python 3.12。请在仓库根目录执行命令，保留 Python 的断言检查。

```bash
git clone https://github.com/LAQ964/ppi-replication.git
cd ppi-replication
python3.12 -m venv .venv
source .venv/bin/activate
python reproduce.py check
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python reproduce.py examples
```

看到 `PASS check` 表示汇总表与稿件显示值一致。看到 `PASS examples` 表示表 6.1 的单次抽样及其余示例与留存结果一致。GitHub Actions 自动执行这两项和单元测试。

### 一个可核对的例子

在脉冲星实验中，每轮用 80 个标签和 1,280 个额外评分做推断，改变方法选择与区间估计共用的标签数。运行 `examples`，在以 `12000 80` 开头的一行可以看到，共 12,000 轮，诊断选中原始 PPI 的有 2,135 轮，其中 79.63% 的区间覆盖真值。分母是**选中该方法的轮数**。增加至 120,000 轮后，相同条件下的覆盖率为 78.10%。[补充表 C.8 的数据行](data/expected/tables/c8.tex)还列出了其余重叠程度。

## 完整复算

安装依赖后，选择一种方式准备原始评分。已有原文件时，用 `python tools/prepare.py --source /path/to/npz` 替代下方第一条命令。

```bash
python tools/prepare.py --download
python reproduce.py validate
python reproduce.py full --jobs 4
```

`validate` 核对 13 份输入的字段、维度和数组摘要。`full` 启动 13 组、共 62 个独立计算任务，随后汇总、逐列比对并核对图表。默认串行，`--jobs` 控制同时运行的进程数。使用计算集群时请在分配的计算节点上运行，并将并发数限制在分配的 CPU 核数以内。

- `outputs/raw/` 记录分任务结果和日志。已有全部任务结果时可用 `python reproduce.py collect` 重新汇总。
- `outputs/recomputed/` 保存复算汇总表，可与 [data/reference/](data/reference/) 对照。
- `outputs/figures/`、`outputs/tables/` 保存 TikZ 图和补充表数据行。仓库检查 LaTeX 源码，不要求安装 TeX。
- [实验索引](docs/EXPERIMENTS.md)列出每张图表对应的代码、指标、抽样设计和数值误差标准。[数据说明](docs/DATA.md)列出每份输入的来源、用途及引用。

## 文献与实现

基础方法见 [Prediction-Powered Inference](https://arxiv.org/abs/2301.09633) 和 [PPI++](https://arxiv.org/abs/2311.01453)。文献复现实验对照 [Calibeating Prediction-Powered Inference](https://arxiv.org/abs/2604.21260v2) 的[公开实现](https://github.com/Larsvanderlaan/ppi-aipw)与对应数值汇总。引用本仓库结果时，请注明具体提交版本、实验组和所用数据来源。
