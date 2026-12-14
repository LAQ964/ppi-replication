# 数据来源与输入约定

实验把同一观测的响应与预测放在同一行。每次抽样后，方法只使用标注行的响应与两组评分。完整观测池用于定义对照真值、评估覆盖率及计算已知总体参数的参照方法。训练阶段的特征、标识符、原图、模型权重及个人账户信息均不随仓库发布。

## 需要另行取得的输入

[ppi_py 的数据入口](https://github.com/aangelopoulos/ppi_py/blob/main/ppi_py/datasets/datasets.py)列出了三份原始 NPZ 的下载标识。请遵循原始数据的访问和使用条件。

| 上游文件 | 行数 | 用途 |
|---|---:|---|
| forest.npz | 1,596 | 森林事件比例、调权与抽样对照 |
| galaxies.npz | 16,743 | 文献星系实验与分层抽样 |
| census_income.npz | 380,091 | 收入均值及留出子集的响应 |

安装依赖后，在仓库根目录执行以下任一命令。

```bash
# 有权访问上游 Google Drive 时下载到 upstream/
python tools/prepare.py --download

# 或从包含上表三个文件的目录导入，无需网络
python tools/prepare.py --source /path/to/npz
```

[准备脚本](../tools/prepare.py)先校验上游文件 SHA-256，再读出 `Y` 与 `Yhat`。从收入数据另取 95,023 行作为 `census` 观测池。它以行号为分组，使用种子 20261204、20261205 连续两次按一半比例留出，按原次序匹配 [census.npz](../data/predictions/census.npz) 中的固定森林评分和阈值。该评分文件不含收入标签。

准备完成后执行 `python reproduce.py validate`。全部 13 份输入的字段、形状和数组 SHA-256 见 [manifest.json](../data/manifest.json)。`array_sha256` 按 C 连续顺序的数组字节计算。`sha256` 记录生成时的压缩包摘要，重新打包可能改变容器字节。`source_sha256` 对三份上游文件指原始下载文件，其余记录研究中所用评分文件的摘要。

若下载受限，可在有访问权限的环境中获取原始文件，再用离线导入命令。校验失败时先检查文件是否被重新压缩或版本是否变化。请勿将网页或同名的其他数据集作为 NPZ 导入。

## 随仓库提供的九份观测池

均为统计实验所需的精简派生数据。下表行数表示用于推断的观测数，不代表上游数据集的总行数。

| 文件名（省略 .npz） | 行数 | 数据与出处 | 响应和预测 |
|---|---:|---|---|
| bank | 11,305 | Moro、Rita、Cortez，[Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) | 定期存款订购，去掉通话时长后拟合逻辑回归 |
| pulsar | 4,475 | Lyon，[HTRU2](https://archive.ics.uci.edu/dataset/372/htru2) | 脉冲星指示量，高斯朴素贝叶斯 |
| web-hgb | 2,823 | Mohammad、Thabtah、McCluskey，[Phishing Websites](https://archive.ics.uci.edu/dataset/327/phishing+websites) | 原标签 −1 视为钓鱼网页，直方图梯度提升树 |
| bike | 4,352 | Fanaee-T，[Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) | 按日期分组的租车量，随机森林与提升树 |
| power | 2,396 | Tüfekci、Kaya，[Combined Cycle Power Plant](https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant) | 电厂输出，随机森林与回归树 |
| wine | 1,638 | Cortez 等，[Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) | 葡萄酒质量评分，随机森林 |
| material | 5,317 | Hamidieh，[Superconductivity Data](https://archive.ics.uci.edu/dataset/464/superconductivty+data) | 超导临界温度，随机森林 |
| insurance | 169,504 | Charpentier、CASdatasets，[freMTPL2freq](https://www.openml.org/d/41214) | 车险索赔次数，结合暴露量计算的提升模型预测 |
| galaxy | 15,000 | [Galaxy Zoo 2 图像与映射](https://zenodo.org/records/3565489)、[Hart 等的投票数据](https://gz2hart.s3.amazonaws.com/gz2_hart16.csv.gz) | 自定义二元形态标签，独立训练的 ResNet-50 |

前七份数据来自 UCI Machine Learning Repository，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 标注来源。改动包括筛选留出样本、构造目标及生成预测，派生数据不含原始特征。保险数据的来源与许可见 [OpenML 元数据](https://www.openml.org/api/v1/json/data/41214)。相关使用仍须遵循各来源的许可与引用要求。

感谢 Galaxy Zoo 志愿者及项目团队。星系分类参考 Willett 等（2013）和 Hart 等（2016）。`galaxy` 使用首个形态问题的有效投票，以目标选项票数严格超过一半为正类，仅保留标签和评分。`galaxies` 是另行下载的公开评分。两者的样本和模型不同，请勿互换。

## 数组与文献参照

- `y` 为响应，`f` 为单一评分。多评分文件使用 `f_forest`、`f_tree` 或 `f_boost`。
- `cuts` 为训练样本响应的 10%、50%、90% 分位点，`cdf` 为三个阈值下的预测累计概率。森林均值模型使用 80 棵树，最大深度 14，叶节点最少 12 个样本，特征比例 0.75，关闭 bootstrap，随机种子 231205。实验中固定这些预测后再抽样。
- [published.csv](../data/published.csv) 摘录自 van der Laan 与 van der Laan 的[公开数值汇总](https://github.com/Larsvanderlaan/ppi-aipw/blob/main/reproduction/published/real_data/summary.csv)。对应[作者实验程序](https://github.com/Larsvanderlaan/ppi-aipw/blob/main/experiments/ppi_mean_reproduction.py)可用于核对划分方式和方法定义。复算时将本仓库的估计偏差、均方误差、覆盖率、平均区间全宽分别与原汇总值比较。
