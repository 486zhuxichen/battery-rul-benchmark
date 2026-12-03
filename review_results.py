"""检查按电芯留一的划分，并展示历史评测结果。仅使用 Python 标准库。"""

import csv
from collections import defaultdict
from pathlib import Path


RESULTS = Path(__file__).resolve().parent / "results"
EXPECTED = {"NASA": 4, "CALCE": 4, "MIT": 124, "Oxford": 8}


def read_rows(name):
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_folds(rows):
    held_out = defaultdict(set)
    for row in rows:
        dataset, test = row["dataset"], row["outer_test"]
        if test in held_out[dataset]:
            raise ValueError(f"{dataset}/{test} 有重复的测试折")
        held_out[dataset].add(test)
    if {ds: len(cells) for ds, cells in held_out.items()} != EXPECTED:
        raise ValueError("测试电芯数量与四套基准数据不一致")
    for row in rows:
        dataset, test = row["dataset"], row["outer_test"]
        train = row["train_cells"].split("、")
        if (set(train) != held_out[dataset] - {test}
                or len(train) != len(set(train)) or len(train) != int(row["n_train_cells"])):
            raise ValueError(f"{dataset}/{test} 的训练名单与留一方案不符")


def main():
    folds = read_rows("留一折划分.csv")
    check_folds(folds)
    one_step = {(r["dataset"], r["method"]): r for r in read_rows("留一单步汇总.csv")}
    rul = {r["dataset"]: r for r in read_rows("滚动与RUL汇总.csv")
           if r["method"] == "岭回归直接RUL" and r["phase_pct"] == "全部"}
    print(f"通过 {len(folds)} 折按电芯核查。每只电芯只留出一次。")
    print("数据集 | 电芯 | 单步 SOH RMSE（上一时刻 / 增量岭回归，百分点） | 直接 RUL 岭回归 MAE（循环） | 有预测 / 有真值的起点")
    for dataset, cells in EXPECTED.items():
        naive = float(one_step[dataset, "上一时刻容量"]["mean_RMSE_soh_pp"])
        ridge = float(one_step[dataset, "增量岭回归"]["mean_RMSE_soh_pp"])
        row = rul[dataset]
        print(f"{dataset} | {cells} | {naive:.3f} / {ridge:.3f} | "
              f"{float(row['RUL_MAE_cycles_on_reported']):.2f} | "
              f"{row['n_produced_rul']}/{row['n_with_true_rul']}")


if __name__ == "__main__":
    main()
