# 从论文图表找到实验

所有命令从仓库根目录执行。每个组名对应 `experiments/<组名>.py`。例如直接运行下面的命令，就可以重新生成标签和评分预算比较的逐项结果。

```bash
python reproduce.py experiment --group budget
```

单组运行只写入 `outputs/raw/`，日志按组名和任务编号保存。同组重跑会更新已有输出。需要外部评分的组先按[数据说明](DATA.md)完成准备。全部组完成后用 `python reproduce.py collect` 汇总。

## 对照索引

| 位置 | 组名 | 设计和对照 | 汇总文件（省略 .csv） | 额外输入 |
|---|---|---|---|---|
| 表 5.1 | published | 文献复现，每套评分按 10 档标签量随机划分，比较 6 种方法 | v5_reproduction、v5_pairs | 全部三份 |
| 图 5.1、补充图 C.1 和表 C.1 | budget | 400 个标签，16 档额外评分量，考察理论分界附近的宽度与覆盖 | CD_result | 无 |
| 补充图 C.1 | synthetic | 改变真实信号强度、预测尺度和样本量，检验原始 PPI 与调权的差别 | final_summary | 无 |
| 表 5.2、补充表 C.2 | forest | 森林数据，区分随机划分与两份独立样本，分解调权的影响 | forest_results、forest_decomposition | forest |
| 表 5.3 | weights | 在五组评分中比较固定权重、总体最优权重、估计权重和截断权重 | means | 无 |
| 表 5.3 的保险对照 | insurance | 保险赔付次数，单独使用另一条随机序列检查结果 | insurance | 无 |
| 表 5.4、补充表 C.3、C.6 | calibration | 同一回归评分估计响应均值或阈值事件概率，比较直线与保序校准 | objectives | census_income |
| 补充表 C.4 | controls | 变动阈值、标签量和评分处理方式 | v5_controls | census_income |
| 表 5.5、补充表 C.5、C.7 | strata | 按评分分层，对比按比例分配、最低配额与合层 | quota、layers | galaxies |
| 表 5.6、补充表 C.10 | selection | 固定方法、同样本选择、拆分样本和匹配选择频率的对照 | selection | forest |
| 表 5.7、补充表 C.8 | overlap | 配对保持推断样本不变，逐步替换用于诊断的标签 | control12000、control120000 | 无 |
| 表 6.1、补充表 C.9 | diagnosis | 估计方差收益并评估诊断区间，表 6.1 的单轮抽样另见 examples.py | decide | 无 |
| 补充表 C.11 | gains | 估计标准差的相对降低幅度，记录失效与两侧漏盖 | gains | 无 |
| 补充图 C.2 | 汇总时生成 | 对三套回归评分各分 20 组，比较经验比例和预测概率 | targets-source | 无 |

位置列表示相关实验。自动核对范围以[下方说明](#复算与核对)为准。

## 读数时要区分的量

- **抽样目标。** `published` 把每套评分视作有限总体，每次打乱后取前 n 条作为标注，其余为额外评分。每个配置重复 500 次。森林的名义覆盖率为 95%，星系和收入为 90%，由 [published.csv](../data/published.csv) 的 alpha 列决定。其余实验应按各自设计解释，通常采用 95% 区间。
- **样本关系。** 重抽样实验一般从固定观测池有放回地分别抽取标注样本与额外评分。每轮待比较方法共用样本。分层实验在层内抽样，森林实验专门区分两种样本关系。实验内的重复次数 R 衡量模拟精度，不能当成新增的真实观测量。
- **误差与区间。** `mse_ratio`、`width_ratio` 通常为方法均方误差、平均区间全宽与参照方法对应量的比。参照见 `ref` 或相应脚本。CSV 中的覆盖率一般按 0–1 记录，正文中以百分比表示。点估计的均方误差、区间全宽与覆盖率应分开读取。
- **选择后的分母。** `selection.csv` 中 `cover` 统计完整决策规则的覆盖，`conditional_ppi` 只统计选中原始 PPI 的轮次。若没有选中，条件覆盖率无定义。`control*.csv` 中数字组名为共用的标签数，`total` 是对应条件下的有效轮数。
- **可实施性。** 使用整个观测池参数的 `ideal` 或 `oracle` 仅用于衡量已知总体信息时的参照水平。

## 复算与核对

1. `check` 读取 [reference](../data/reference/) 中的留存结果，依据 [paper_digits.json](../data/reference/paper_digits.json) 和 [companion_digits.json](../data/reference/companion_digits.json) 核对表 5.1–5.7、表 C.1–C.5 和表 6.1 的总体值与重复抽样频率，误差不超过末位舍入的半个单位。另生成 6 份补充表数据行和 3 张 TikZ 实验图，逐份与 [expected](../data/expected/) 比较。若持有同版正文 TeX，可用 `python tools/verify.py path/to/chapter5.tex` 直接读取其表格。
2. `examples` 独立抽样复算表 6.1 的诊断、12,000 与 120,000 轮的重叠实验及 6 组收益区间。它适合在安装依赖后快速确认环境。
3. `full` 先校验输入并启动全部实验，再执行 `collect`。汇总阶段逐列比较 18 张 CSV，数值容差为绝对 1e-9、相对 1e-8，随后用复算结果核对稿件。实验程序固定种子，同一组的并行顺序不影响种子。
4. 补充图 C.1 另用 `sim.csv`、`budget52.csv` 和 `catalog.csv` 中留存的绘图序列。全量运行时，合成对照复核 620 个数值，预算实验复核 192 个数值，汇总程序从观测池重算标准差和理论分界点。图表检查只覆盖图中呈现的统计内容和 TeX 文件，未编译整篇论文。

## 环境差异与排查

参考环境为 Linux x86-64、Python 3.12、NumPy 2.0.2、SciPy 1.13.1、pandas 2.3.3、scikit-learn 1.6.1。安装命令见[首页](../README.md)。多线程数学库的线程数由调度脚本限制为 1。

- `published` 中的保序校准先排序再按块聚合。同分的顺序会影响跨块边界的标签均值。[compute.py](../tools/compute.py) 在该组子进程导入 NumPy 前关闭若干向量化排序路径，以复现参考环境的快速排序。其他架构和依赖版本可能产生不同的并列顺序。
- 遇到 `Input digest mismatch` 请先确认上游版本和文件名，保留原校验标准。若任务中断，查看 `outputs/raw/<组名>-<编号>.log`，用单组命令重跑相应组。
- 各版本的中间结果应放在各自工作目录。需要完全重建时，在干净检出中执行 `full`，不要跨版本拼接旧输出。
