# 锂离子电池容量与剩余寿命预测

用过去一段放电容量预测下一时刻的健康状态（SOH），并估算电池到达寿命终点前还剩多少循环（RUL）。实验覆盖四套公开数据、140 只电芯。每次留出一整只电芯测试，防止同一只电芯的相邻窗口同时出现在训练集和测试集。

## 一条命令查看结果

```sh
python -X utf8 review_results.py
```

脚本用 Python 标准库核对 140 份训练与测试名单，读取仓库附带的实验汇总，输出单步容量误差、寿命误差和有效预测起点数。

| 数据集 | 电芯 | 上一时刻容量 RMSE | 增量岭回归 RMSE | 直接 RUL 岭回归 MAE |
| --- | ---: | ---: | ---: | ---: |
| NASA | 4 | 0.993 | 0.949 | 11.37 |
| CALCE | 4 | 0.500 | 0.447 | 95.17 |
| MIT / MATR | 124 | 0.110 | 0.093 | 230.26 |
| Oxford | 8 | 0.355 | 0.141 | 559.09 |

RMSE 是单步 SOH 误差，以额定容量的百分点计。MAE 是有寿命真值且给出预测的起点上的平均绝对循环数误差。起点取观测寿命或观测期的 30%、50%、70%，用于回顾性评估。Oxford 两次容量检查约相隔 100 个循环，各数据集的循环口径和寿命阈值不同。[原始汇总表](results/)

## 从数据重跑

环境为 Python 3.11。以 NASA 数据为例，先安装依赖，从官方数据归档取得 FY08Q4 子包，命名为 `原始数据/NASA_FY08Q4.zip`，然后运行以下命令。[NASA 电池数据](https://data.nasa.gov/dataset/li-ion-battery-aging-datasets)

```sh
python -m pip install -r requirements.txt
python 代码/处理数据.py --datasets NASA
python 代码/留一基线.py --datasets NASA
```

也可以先运行 `python 代码/获取NASA与CALCE.py` 获取 NASA 和四个 CALCE 归档。原始容量、工作簿和训练输出均在本机生成。整理容量和 EOL 的结果写入 `数据/`，新评测写入 `结果/`。

- **NASA** 使用 4 只电芯，额定容量的 70% 为阈值，连续 3 次有效观测确认。额外比较 LSTM、TCN、等权和验证误差加权融合，融合权重只用外层训练电芯做内层验证。
- **CALCE** 使用 CS2_35 至 CS2_38 的工作簿，以放电容量和电流积分交叉检查，保留质控产生的循环间断。[CALCE 数据](https://calce.umd.edu/data)
- **MIT / MATR** 处理三个批次的容量摘要，合并续测通道。运行 `python 代码/读取MIT摘要.py --remote` 可从官方归档提取摘要，也支持同目录下的原始 MAT 文件。[MATR 数据](https://data.matr.io/1/projects/5c48dd2bc625d700019f3204)
- **Oxford** 使用 Birkl 和 Howey 的 Oxford Battery Degradation Dataset 1，经 Lemonergy 的 `cycles.csv` 读取 1C 放电容量。下载后保存为 `原始数据/Oxford_Lemonergy_cycles.csv`。数据及派生表的版权、许可和引用说明随仓库列出。[Oxford 原始数据](https://doi.org/10.5287/bodleian:KO2kdmYGg) · [Lemonergy 数据](https://lemonergy.com/data/ageing/oxford-2017/) · [数据声明](third_party/Oxford-data-notice.md)

四套输入就绪后，可以移除两个命令中的 `--datasets NASA` 运行完整实验。LSTM 网络定义取自 Amirhossein Honardoust 的时间序列示例，保留其 MIT 许可。电芯划分、RUL 评估和融合实验见 `代码/留一基线.py`。[上游项目](https://github.com/AmirhosseinHonardoust/LSTM-Time-Series-Forecasting) · [上游许可证](third_party/LSTM-MIT-LICENSE.txt)
