"""四套数据的按电芯留一基线，含 NASA 融合预实验。"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from 模型 import ROOT, SEEDS, fit_network, make_windows, ridge
from 处理数据 import RULES, crossing, write_csv


PHASES = (30, 50, 70)
NAIVE = "上一时刻容量"
RIDGE = "增量岭回归"
DIRECT = "岭回归直接RUL"
COUNTDOWN = "寿命倒计时"
NETWORKS = ("增量LSTM", "小型TCN")
MEMBERS = (RIDGE, *NETWORKS)
FUSIONS = ("等权融合", "验证RMSE加权")


@dataclass
class Cell:
    name: str
    cycle: np.ndarray
    q: np.ndarray                   # 额定容量归一化
    eol: int | None
    x: np.ndarray
    y: np.ndarray
    t: np.ndarray                   # 每个 y 对应的循环坐标


def read_rows(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_cells(dataset, window, step):
    path = ROOT / "数据"
    labels = {row["cell"]: row for row in read_rows(path / f"{dataset}_逐电芯EOL.csv")}
    groups = defaultdict(list)
    for row in read_rows(path / f"{dataset}_容量.csv"):
        groups[row["cell"]].append(row)
    cells = []
    for name, rows in groups.items():
        capacity = np.array([float(r["soh_pct"]) / 100 for r in rows])
        cycle = np.array([int(r["cycle"]) for r in rows])
        label = labels[name]["eol_cycle"]
        eol = int(label) if label else None
        indices, x, y = make_windows(capacity, window)
        cycle_windows = np.lib.stride_tricks.sliding_window_view(cycle, window + 1)
        ok = np.all(np.diff(cycle_windows, axis=1) == step, axis=1)
        if eol is not None:
            ok &= cycle[indices] < eol
        cells.append(Cell(name, cycle, capacity, eol, x[ok], y[ok], cycle[indices][ok]))
    return cells


def training_arrays(cells):
    return np.concatenate([c.x for c in cells]), np.concatenate([c.y for c in cells])


def increment_ridge(x, y):
    increment = ridge(x, y - x[:, -1], alpha=.01)
    return lambda z: z[:, -1] + increment(z)


def fit_members(train, neural_seed):
    x, y = training_arrays(train)
    predictors = {RIDGE: increment_ridge(x, y)}
    if neural_seed is not None:
        # 固定训练轮数。每次内层验证电芯和最终测试电芯都不参与模型拟合。
        mean, scale = x.mean(), x.std()
        for name, architecture in zip(NETWORKS, ("LSTM", "TCN"), strict=True):
            predictors[name], _, _ = fit_network(
                x, y, None, None, mean, scale, seed=neural_seed, delta=True,
                architecture=architecture, epochs=50, batch_size=64,
            )
    return predictors


def get_origins(cell, step, window):
    endpoint = cell.eol if cell.eol is not None else int(cell.cycle[-1])
    origins = []
    for stage in PHASES:
        target = endpoint * stage / 100
        for index in range(np.searchsorted(cell.cycle, target, side="right") - 1, window - 2, -1):
            sl = slice(index - window + 1, index + 1)
            if np.all(np.diff(cell.cycle[sl]) == step):
                origins.append((stage, int(cell.cycle[index]), cell.q[sl]))
                break
    return origins


def rollout(model, windows, steps):
    """每个预测点回填该模型自己的窗口。"""
    x = windows.copy()
    result = np.empty((len(x), steps))
    for i in range(steps):
        next_q = np.clip(model(x), 0, 1.25)
        result[:, i] = next_q
        x[:, :-1] = x[:, 1:]
        x[:, -1] = next_q
    return result


def matched_actual(cell, cycle, step, short_steps):
    known = {int(t): q for t, q in zip(cell.cycle, cell.q, strict=True)}
    target = cycle + np.arange(1, short_steps + 1) * step
    return np.array([
        known.get(t, np.nan) if cell.eol is None or t <= cell.eol else np.nan
        for t in target
    ])


def calibrated_fusion(train, seed, step, width, short, fold, correlations, weights):
    """内层电芯留一，外层测试电芯不进入相关性或权重计算。"""
    by_cell_errors, rolling_by_cell = [], []
    for validation in train:
        inner = [c for c in train if c.name != validation.name]
        members = fit_members(inner, seed)
        errors = np.stack([m(validation.x) - validation.y for m in members.values()], axis=1)
        by_cell_errors.append(errors)
        origins = get_origins(validation, step, width)
        actual = np.array([matched_actual(validation, t, step, short) for _, t, _ in origins])
        ok = np.isfinite(actual)
        hist = np.stack([x for _, _, x in origins])
        rolling_by_cell.append([
            np.mean((rollout(m, hist, short)[ok] - actual[ok]) ** 2) for m in members.values()
        ])
    e = np.concatenate(by_cell_errors, axis=0)
    matrix = np.corrcoef(e, rowvar=False)
    for i, j in combinations(range(len(MEMBERS)), 2):
        correlations.append({
            "outer_test": fold, "seed": seed, "model_a": MEMBERS[i], "model_b": MEMBERS[j],
            "validation_cells": "、".join(c.name for c in train), "n_predictions": len(e),
            "pearson": matrix[i, j],
        })
    validation_rmse = np.sqrt(np.mean(rolling_by_cell, axis=0))
    inverse = 1 / np.maximum(validation_rmse, 1e-5)
    normalized = inverse / inverse.sum()
    for member, rmse, weight in zip(MEMBERS, validation_rmse, normalized, strict=True):
        weights.append({
            "outer_test": fold, "seed": seed, "member": member,
            "validation_rolling_RMSE_soh_pp": rmse * 100, "weight": weight,
        })
    return normalized


def score_one_step(dataset, test, method, seed, pred, output):
    errors = (pred - test.y) * 100
    output.append({
        "dataset": dataset, "test_cell": test.name, "method": method, "seed": seed,
        "target_points": len(errors), "MAE_soh_pp": np.mean(np.abs(errors)),
        "RMSE_soh_pp": np.sqrt(np.mean(errors**2)), "bias_soh_pp": np.mean(errors),
    })


def score_origins(dataset, test, origins, method, seed, step, short, horizon,
                  output, *, capacity_path=None, direct_rul=None):
    _, threshold, _, consecutive = RULES[dataset]
    for i, (stage, start, _) in enumerate(origins):
        future_t = start + np.arange(1, horizon + 1) * step
        pred_eol = None
        rmse = None
        n_matched = 0
        if capacity_path is not None:
            pred_eol = crossing(future_t, capacity_path[i], threshold, consecutive, step)
            actual = matched_actual(test, start, step, short)
            ok = np.isfinite(actual)
            n_matched = int(ok.sum())
            if n_matched:
                rmse = np.sqrt(np.mean((capacity_path[i, :short][ok] - actual[ok])**2)) * 100
        rul = float(direct_rul[i]) if direct_rul is not None else (pred_eol - start if pred_eol else None)
        actual_rul = test.eol - start if test.eol is not None else None
        output.append({
            "dataset": dataset, "test_cell": test.name, "method": method, "seed": seed,
            "phase_pct": stage, "phase_basis": "寿命" if test.eol is not None else "观察期",
            "origin_cycle": start, "actual_eol_cycle": test.eol, "predicted_eol_cycle": pred_eol,
            "actual_rul_cycles": actual_rul, "predicted_rul_cycles": rul,
            "absolute_RUL_error_cycles": abs(rul - actual_rul) if rul is not None and actual_rul is not None else None,
            "status": (
                "实测EOL缺失" if actual_rul is None else "给出寿命"
                if rul is not None else "预测范围内未过阈"
            ),
            "roll_horizon_observations": short if capacity_path is not None else None,
            "roll_matched_points": n_matched if capacity_path is not None else None,
            "roll_RMSE_soh_pp": rmse,
            "eol_search_horizon_cycles": horizon * step if capacity_path is not None else None,
        })


def dataset_run(dataset, one, stage_rows, folds, correlations, weights, graph):
    _, _, step, _ = RULES[dataset]
    width, short = (5, 5) if dataset == "Oxford" else (10, 20)
    cells = load_cells(dataset, width, step)
    for test in cells:
        train = [c for c in cells if c.name != test.name]
        ends = [c.eol for c in train if c.eol is not None]
        horizon = int(np.ceil(1.25 * max(ends + [int(c.cycle[-1]) for c in train]) / step))
        origins = get_origins(test, step, width)
        if not len(test.x) or not origins or not ends:
            raise ValueError(f"{dataset}/{test.name} 缺少测试窗口、预测起点或训练寿命")
        x, y = training_arrays(train)
        fold = {
            "dataset": dataset, "outer_test": test.name, "train_cells": "、".join(c.name for c in train),
            "n_train_cells": len(train), "n_train_observed_eol": len(ends), "n_train_windows": len(x),
            "test_windows": len(test.x), "window_observations": width,
            "forecast_horizon_cycles": horizon * step, "mean_train_eol": np.mean(ends),
        }
        folds.append(fold)
        predictors = {NAIVE: lambda z: z[:, -1], RIDGE: increment_ridge(x, y)}
        windows = np.stack([window for _, _, window in origins])
        for method, model in predictors.items():
            one_pred = np.clip(model(test.x), 0, 1.25)
            score_one_step(dataset, test, method, None, one_pred, one)
            path = rollout(model, windows, horizon)
            score_origins(dataset, test, origins, method, None, step, short, horizon, stage_rows,
                          capacity_path=path)
            if dataset == "NASA" and test.name == "B0005":
                graph[method] = path
        observed_train = [c for c in train if c.eol is not None]
        direct_x = np.concatenate([c.x for c in observed_train])
        # c.x 的最后一点循环数是 c.t - step。
        direct_y = np.concatenate([c.eol - (c.t - step) for c in observed_train])
        direct = np.maximum(0, ridge(direct_x, direct_y, alpha=.01)(windows))
        countdown = np.maximum(0, np.mean(ends) - np.array([t for _, t, _ in origins]))
        for method, rul in ((COUNTDOWN, countdown), (DIRECT, direct)):
            score_origins(dataset, test, origins, method, None, step, short, horizon, stage_rows, direct_rul=rul)

        if dataset != "NASA":
            continue
        if test.name == "B0005":
            graph["observed"] = test
            graph["origins"] = origins
        for seed in SEEDS:
            weight = calibrated_fusion(train, seed, step, width, short, test.name, correlations, weights)
            models = fit_members(train, seed)
            trajectories = np.stack([rollout(m, windows, horizon) for m in models.values()])
            predictions = np.stack([np.clip(m(test.x), 0, 1.25) for m in models.values()])
            for i, method in enumerate(MEMBERS):
                if method == RIDGE:
                    continue
                score_one_step(dataset, test, method, seed, predictions[i], one)
                score_origins(dataset, test, origins, method, seed, step, short, horizon, stage_rows,
                              capacity_path=trajectories[i])
            for method, coeff in zip(FUSIONS, (np.ones(len(MEMBERS)) / len(MEMBERS), weight), strict=True):
                one_pred = coeff @ predictions
                path = np.tensordot(coeff, trajectories, axes=1)
                score_one_step(dataset, test, method, seed, one_pred, one)
                score_origins(dataset, test, origins, method, seed, step, short, horizon, stage_rows,
                              capacity_path=path)
                if test.name == "B0005" and seed == 42:
                    graph[method] = path
            if test.name == "B0005" and seed == 42:
                for i, method in enumerate(MEMBERS):
                    graph[method] = trajectories[i]
        print(dataset, test.name, "完成 5 种子留一及内层验证", flush=True)
    print(dataset, len(cells), "外层留一折完成", flush=True)


def mean(values):
    return float(np.mean(values)) if values else None


def summarize(one, stages):
    by_method = defaultdict(list)
    for row in one:
        by_method[row["dataset"], row["method"]].append(row)
    results = []
    for (dataset, method), rows in by_method.items():
        seed_rmse = [mean([r["RMSE_soh_pp"] for r in rows if r["seed"] == seed])
                     for seed in sorted({r["seed"] for r in rows}, key=lambda s: s or 0)]
        results.append({
            "dataset": dataset, "method": method, "test_cells": len({r["test_cell"] for r in rows}),
            "runs_per_cell": len(seed_rmse), "mean_MAE_soh_pp": mean([r["MAE_soh_pp"] for r in rows]),
            "mean_RMSE_soh_pp": mean(seed_rmse),
            "sd_across_seeds_soh_pp": np.std(seed_rmse, ddof=1) if len(seed_rmse) > 1 else None,
        })
    by_phase = defaultdict(list)
    for row in stages:
        by_phase[row["dataset"], row["method"], row["phase_pct"]].append(row)
        by_phase[row["dataset"], row["method"], "全部"].append(row)
    roll = []
    for (dataset, method, stage), rows in by_phase.items():
        errors = [r["absolute_RUL_error_cycles"] for r in rows if r["absolute_RUL_error_cycles"] is not None]
        denom = sum(r["actual_rul_cycles"] is not None for r in rows)
        capacity = [r["roll_RMSE_soh_pp"] for r in rows if r["roll_RMSE_soh_pp"] is not None]
        seed_rul = [
            mean([r["absolute_RUL_error_cycles"] for r in rows
                  if r["seed"] == seed and r["absolute_RUL_error_cycles"] is not None])
            for seed in {r["seed"] for r in rows}
        ]
        finite = [value for value in seed_rul if value is not None]
        roll.append({
            "dataset": dataset, "method": method, "phase_pct": stage, "n_roll_cases": len(capacity),
            "roll_mean_RMSE_soh_pp": mean(capacity), "n_with_true_rul": denom,
            "n_produced_rul": len(errors), "prediction_coverage": len(errors) / denom if denom else None,
            "RUL_MAE_cycles_on_reported": mean(errors),
            "sd_RUL_MAE_across_seeds": np.std(finite, ddof=1) if len(finite) > 1 else None,
        })
    return results, roll


def plot_example(graph):
    observed = graph["observed"]
    stage_index = next(i for i, (stage, _, _) in enumerate(graph["origins"]) if stage == 50)
    _, start, _ = graph["origins"][stage_index]
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False})
    fig, ax = plt.subplots(figsize=(9.5, 5.1), layout="constrained")
    past = observed.cycle <= start
    ax.plot(observed.cycle[past], observed.q[past] * 100, color="#26333B", label="已知实测")
    ax.plot(observed.cycle[~past], observed.q[~past] * 100, ":", color="#26333B", label="后续实测")
    for method, color in (
        (NAIVE, "#777777"), (RIDGE, "#27698D"), (NETWORKS[0], "#A75632"),
        (NETWORKS[1], "#526E52"), (FUSIONS[1], "#74549A"),
    ):
        path = graph[method][stage_index, :len(observed.cycle[~past])]
        x = start + np.arange(1, len(path) + 1)
        ax.plot(np.r_[start, x], np.r_[observed.q[past][-1], path] * 100, lw=1.6,
                color=color, label=method)
    ax.axhline(70, color="#30373B", ls="--", lw=1, label="EOL 阈值")
    ax.axvline(start, color="#6C8481", ls="--", lw=1)
    ax.set(title=f"留出 B0005：从第 {start} 次放电起自由滚动（种子 42）",
           xlabel="放电记录序号", ylabel="SOH（额定容量的百分比）")
    ax.legend(ncols=3, fontsize=9)
    ax.grid(alpha=.2)
    fig.savefig(ROOT / "图" / "NASA_B0005_预EOL滚动示例.png", dpi=220, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=list(RULES), default=list(RULES))
    args = parser.parse_args()
    torch.set_num_threads(1)
    one, stage, folds, correlations, weights = [], [], [], [], []
    graph = {}
    for dataset in args.datasets:
        dataset_run(dataset, one, stage, folds, correlations, weights, graph)
    summary, roll_summary = summarize(one, stage)
    output = ROOT / "结果"
    output.mkdir(exist_ok=True)
    write_csv(output / "留一折划分.csv", folds)
    write_csv(output / "留一单步逐电芯.csv", one)
    write_csv(output / "留一单步汇总.csv", summary)
    write_csv(output / "滚动与RUL逐起点.csv", stage)
    write_csv(output / "滚动与RUL汇总.csv", roll_summary)
    if correlations:
        write_csv(output / "NASA_内层验证残差相关.csv", correlations)
        write_csv(output / "NASA_内层验证融合权重.csv", weights)
        plot_example(graph)


if __name__ == "__main__":
    main()
