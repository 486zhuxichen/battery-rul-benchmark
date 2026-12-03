"""提取四套全观测期容量序列、寿命标签与原始记录审计。"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta
from hashlib import sha256
from io import BytesIO
from itertools import groupby
import json
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat


ROOT = Path(__file__).resolve().parents[1]

SOURCE = {
    "NASA": "https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/",
    "CALCE": "https://web.calce.umd.edu/batteries/data/",
    "MIT": "https://data.matr.io/1/projects/5c48dd2bc625d700019f3204",
    "Oxford": "https://lemonergy.com/data/ageing/oxford-2017/",
}
# 容量基准、主阈值、相邻观测间隔、阈值确认次数。
RULES = {
    "NASA": (2.0, .70, 1, 3),
    "CALCE": (1.1, .80, 1, 3),
    "MIT": (1.1, .80, 1, 1),
    "Oxford": (.740, .80, 100, 1),
}
NASA_CELLS = ("B0005", "B0006", "B0007", "B0018")
CALCE_CELLS = ("CS2_35", "CS2_36", "CS2_37", "CS2_38")
MIT_EXCLUDED = {
    **dict.fromkeys(("b1c8", "b1c10", "b1c12", "b1c13", "b1c22"), "作者排除：未达到 80%"),
    **dict.fromkeys(("b3c37", "b3c2", "b3c23", "b3c32", "b3c42", "b3c43"), "作者排除：异常通道"),
}
MIT_PAIRS = dict(zip(
    ("b2c7", "b2c8", "b2c9", "b2c15", "b2c16"),
    ("b1c0", "b1c1", "b1c2", "b1c3", "b1c4"),
    strict=True,
))


@dataclass
class Trace:
    dataset: str
    cell: str
    cycle: np.ndarray
    capacity: np.ndarray
    source_id: list[str]
    published_eol: int | None = None

    def __post_init__(self):
        if len(self.cycle) != len(self.capacity) or len(self.cycle) != len(self.source_id):
            raise ValueError(f"{self.cell} 的时间、容量和来源数量不一致")
        if len(self.cycle) == 0 or np.any(np.diff(self.cycle) <= 0):
            raise ValueError(f"{self.cell} 缺少数据或循环编号重复/倒序")
        if np.any(~np.isfinite(self.capacity) | (self.capacity <= 0)):
            raise ValueError(f"{self.cell} 含无效容量")


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"{path.name} 没有输出记录")
    tmp = path.with_suffix(".writing")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def crossing(cycles, q, threshold, consecutive, step):
    """返回连续受支持过阈的第一点，保留缺测间隙。"""
    for i in np.flatnonzero(q <= threshold + 1e-10):
        end = i + consecutive
        if end <= len(q) and np.all(q[i:end] <= threshold + 1e-10):
            if np.all(np.diff(cycles[i:end]) == step):
                return int(cycles[i])
    return None


def lifespan(trace):
    ref, frac, step, confirm = RULES[trace.dataset]
    threshold = round(ref * frac, 6)
    first = crossing(trace.cycle, trace.capacity, threshold, 1, step)
    sustained = crossing(trace.cycle, trace.capacity, threshold, 2 if step == 100 else 3, step)
    if trace.published_eol is not None:
        eol = trace.published_eol
        status = "实测首达与作者标签一致" if first == eol else "作者寿命标签"
    else:
        eol = crossing(trace.cycle, trace.capacity, threshold, confirm, step)
        if eol is not None:
            status = "检查点观测" if step == 100 else "实测达阈"
        elif first is not None:
            status = "达阈但未持续"
        else:
            status = "右删失"
    return {
        "dataset": trace.dataset, "cell": trace.cell, "observations": len(trace.cycle),
        "first_cycle": int(trace.cycle[0]), "last_cycle": int(trace.cycle[-1]),
        "first_ah": trace.capacity[0], "last_ah": trace.capacity[-1],
        "rated_ah": ref, "eol_threshold_ah": threshold, "first_hit_cycle": first,
        "sustained_hit_cycle": sustained, "source_eol_cycle": trace.published_eol,
        "eol_cycle": eol, "eol_status": status,
        "prev_observation_cycle": (
            int(trace.cycle[trace.cycle < eol][-1])
            if eol is not None and np.any(trace.cycle < eol) else None
        ),
        "sampling_step_cycles": step,
    }


def load_nasa(raw):
    path = raw / "NASA_FY08Q4.zip"
    traces = []
    with ZipFile(path) as archive:
        for cell in NASA_CELLS:
            candidates = [p for p in archive.namelist() if PurePosixPath(p).name == f"{cell}.mat"]
            if len(candidates) != 1:
                raise ValueError(f"{path.name} 中应恰好有一个 {cell}.mat")
            member = candidates[0]
            blob = archive.read(member)
            data = loadmat(BytesIO(blob), squeeze_me=True, struct_as_record=False)[cell]
            cycle, capacity, keys = [], [], []
            discharge = 0
            invalid = []
            for original_id, record in enumerate(np.atleast_1d(data.cycle), 1):
                if record.type != "discharge":
                    continue
                discharge += 1
                values = np.asarray(getattr(record.data, "Capacity", []), dtype=float).reshape(-1)
                if values.size != 1 or not np.isfinite(values[0]) or values[0] <= 0:
                    invalid.append(original_id)
                    continue
                cycle.append(discharge)
                capacity.append(float(values[0]))
                keys.append(f"{cell}.mat#record={original_id}")
            traces.append(Trace("NASA", cell, np.array(cycle), np.array(capacity), keys))
            print(f"NASA {cell}：{len(cycle)}/{discharge} 条放电容量，缺值操作索引 {invalid}", flush=True)
    return traces


def timestamp(value):
    if isinstance(value, datetime):
        return value
    if isinstance(value, (float, int)):
        return datetime(1899, 12, 30) + timedelta(days=value)
    return datetime.fromisoformat(str(value))


def calce_workbook(contents, filename):
    from python_calamine import CalamineWorkbook

    required = (
        "Date_Time", "Data_Point", "Cycle_Index", "Step_Index", "Step_Time(s)",
        "Current(A)", "Voltage(V)", "Discharge_Capacity(Ah)",
    )
    tables = []
    with CalamineWorkbook.from_filelike(BytesIO(contents)) as workbook:
        for name in workbook.sheet_names:
            if not name.lower().startswith("channel"):
                continue
            sheet = workbook.get_sheet_by_name(name).to_python()
            if len(sheet) < 2:
                continue
            if not set(required).issubset(sheet[0]):
                raise ValueError(f"{filename}/{name} 缺少放电核验字段")
            idx = [sheet[0].index(k) for k in required]
            rows = [(
                timestamp(r[idx[0]]),
                *[float(r[i]) for i in idx[1:]],
            ) for r in sheet[1:] if r[idx[1]] != ""]
            if rows:
                tables.append(rows)
    if not tables:
        raise ValueError(f"{filename} 缺少 Channel 数据行")
    tables.sort(key=lambda table: table[0][0])
    rows = [r for table in tables for r in table]
    return rows[0][0], rows


def calce_segments(rows, filename):
    """用放电前累计值扣除基线，并用电流积分和电压核验。"""
    for local_cycle, group in groupby(rows, key=lambda r: int(r[2])):
        group = list(group)
        for step, indices in groupby(range(len(group)), key=lambda i: int(group[i][3])):
            idx = list(indices)
            ar = np.array([group[i][4:] for i in idx])
            step_time, current, voltage, accumulated = ar.T
            if np.count_nonzero(np.abs(current + 1.10) <= .17) < 3:
                continue
            pre = group[idx[0] - 1][7] if idx[0] > 0 else None
            if pre is None or pre > accumulated[0] + .001:
                pre = max(0.0, accumulated[0] - abs(current[0]) * step_time[0] / 3600)
            q = accumulated[-1] - pre
            integral = (abs(current[0]) * step_time[0] + np.trapezoid(np.abs(current), step_time)) / 3600
            preceding = group[:idx[0]]
            cv = any(0.015 <= r[5] <= .070 and r[6] >= 4.17 for r in preceding)
            pass_full = (
                2.55 <= voltage[-1] <= 2.79 and voltage[0] >= 3.55
                and 0 < q <= 1.35 and np.all(np.diff(step_time) >= 0)
                and np.all(np.diff(accumulated) >= -1e-5)
                and abs(q - integral) <= max(.018, .025 * q)
            )
            reasons = []
            if not pass_full:
                reasons.append("电压/容量/积分未通过")
            if not cv:
                reasons.append("未观察到充电末端CV")
            yield {
                "file": filename, "local_cycle": local_cycle, "step": step,
                "discharge_start": group[idx[0]][0].isoformat(sep=" "),
                "discharge_end": group[idx[-1]][0].isoformat(sep=" "),
                "start_v": float(voltage[0]), "end_v": float(voltage[-1]),
                "median_current_a": float(np.median(current)), "preceding_discharge_counter_ah": pre,
                "final_discharge_counter_ah": float(accumulated[-1]), "capacity_increment_ah": float(q),
                "integrated_current_ah": float(integral), "cv_observed": cv,
                "used": bool(pass_full and cv), "flag": "、".join(reasons),
            }


def load_calce(raw, output):
    audit, book_audit, traces = [], [], []
    for cell in CALCE_CELLS:
        segments = []
        with ZipFile(raw / f"{cell}.zip") as archive:
            workbook_names = [
                item.filename for item in archive.infolist()
                if item.filename.lower().endswith((".xlsx", ".xls", ".xlsm"))
                and not PurePosixPath(item.filename).name.startswith(("~$", "._"))
            ]
            for member in workbook_names:
                name = PurePosixPath(member).name
                start, rows = calce_workbook(archive.read(member), name)
                extracted = list(calce_segments(rows, name))
                book_audit.append({
                    "cell": cell, "file": name, "start": start.isoformat(sep=" "),
                    "end": rows[-1][0].isoformat(sep=" "), "sample_rows": len(rows),
                    "candidate_discharges": len(extracted), "pre_dedup_used": sum(row["used"] for row in extracted),
                })
                segments.extend(extracted)
        segments.sort(key=lambda row: (row["discharge_start"], row["discharge_end"], row["file"]))
        cycles, q, ids = [], [], []
        unique = {}
        for row in segments:
            key = (row["discharge_start"], row["discharge_end"])
            if key in unique:
                orig = unique[key]
                if not np.isclose(row["capacity_increment_ah"], orig["capacity_increment_ah"], atol=.002):
                    raise ValueError(f"{cell} 重叠导出但容量冲突：{row['file']} / {orig['file']}")
                audit.append({"cell": cell, "global_candidate_index": orig["global_candidate_index"],
                              **row, "used": False, "flag": "重复导出"})
                continue
            seq = len(unique) + 1
            record = {"cell": cell, "global_candidate_index": seq, **row}
            unique[key] = record
            audit.append(record)
            if row["used"]:
                cycles.append(seq)
                q.append(row["capacity_increment_ah"])
                ids.append(f"{row['file']}#cycle={row['local_cycle']},step={row['step']}")
        print(f"CALCE {cell}：{len(workbook_names)} 工作簿，{len(q)}/{len(unique)} 候选放电用于分析", flush=True)
        traces.append(Trace("CALCE", cell, np.array(cycles), np.array(q), ids))
    book_audit.sort(key=lambda row: (row["cell"], row["start"], row["file"]))
    write_csv(output / "CALCE_工作簿顺序.csv", book_audit)
    write_csv(output / "CALCE_逐循环审计.csv", audit)
    return traces


def load_mit(raw, output):
    raw_cells = {}
    for batch, expected in enumerate((46, 48, 46), 1):
        artifact = json.loads((raw / f"MIT_batch{batch}_summary.json").read_text("utf-8"))
        if len(artifact["cells"]) != expected:
            raise ValueError(f"MIT 原始批次 {batch} 通道数错误")
        raw_cells.update({c["raw_id"]: c for c in artifact["cells"]})
    continuations = {front: rear for rear, front in MIT_PAIRS.items()}
    decisions, result, exclusions = [], [], []
    for raw_id, record in raw_cells.items():
        adopted = raw_id not in MIT_EXCLUDED and raw_id not in MIT_PAIRS
        suffix = continuations.get(raw_id)
        cycle = np.array(record["cycle"], dtype=int)
        q = np.array(record["q_discharge"], dtype=float)
        ids = [f"{raw_id}#{i}" for i in cycle]
        raw_life = record["source_cycle_life"]
        eol = int(raw_life) if raw_life is not None and raw_life > 0 else None
        jump, before, after = None, None, None
        if suffix:
            continuation = raw_cells[suffix]
            second_cycle = np.array(continuation["cycle"], dtype=int)
            q2 = np.array(continuation["q_discharge"], dtype=float)
            if second_cycle[0] != 1 or cycle[0] != 1 or np.any(np.diff(second_cycle) != 1):
                raise ValueError(f"MIT {raw_id}/{suffix} 的续测编号异常")
            before, after = float(q[-1]), float(q2[0])
            jump = after - before
            cycle = np.r_[cycle, cycle[-1] + second_cycle]
            q = np.r_[q, q2]
            ids.extend(f"{suffix}#{i}" for i in second_cycle)
            eol += len(second_cycle)
        if adopted and eol is None:
            raise ValueError(f"MIT {raw_id} 缺少作者定义的寿命")
        # Measure invalid counters as missing without compressing the cycle axis.
        plausible_max_ah = 1.25 * RULES["MIT"][0]
        valid = np.isfinite(q) & (q > 0) & (q <= plausible_max_ah)
        decisions.append({
            "raw_cell": raw_id, "final_cell": MIT_PAIRS.get(raw_id, raw_id) if raw_id not in MIT_EXCLUDED else "",
            "action": MIT_EXCLUDED.get(raw_id, "续接至主通道" if raw_id in MIT_PAIRS else "保留并接续" if suffix else "保留"),
            "appended_cell": suffix, "n_raw": len(record["cycle"]),
            "removed_invalid_from_series": int((~valid).sum()) if adopted else None,
            "n_final": int(valid.sum()) if adopted else None,
            "source_eol_original": raw_life, "eol_after_merge": eol if adopted else None,
            "seam_before_ah": before, "seam_after_ah": after, "seam_delta_ah": jump,
            "policy": record["policy"],
        })
        if adopted:
            exclusions.extend({
                "cell": raw_id, "cycle": int(cycle[i]), "source": ids[i],
                "published_q_ah": float(q[i]) if np.isfinite(q[i]) else None,
                "flag": "超过额定容量的125%" if q[i] > plausible_max_ah else "零值或缺测",
            } for i in np.flatnonzero(~valid))
            result.append(Trace("MIT", raw_id, cycle[valid], q[valid],
                                [i for i, keep in zip(ids, valid, strict=True) if keep], eol))
    if len(result) != 124:
        raise ValueError("MIT 最终电芯数应为 124")
    write_csv(output / "MIT_续测与排除.csv", decisions)
    if exclusions:
        write_csv(output / "MIT_容量质控点.csv", exclusions)
    return result


def load_oxford(raw):
    grouped = defaultdict(list)
    with (raw / "Oxford_Lemonergy_cycles.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            match = re.match(r"cyc(\d+)\s+1C:", row["label"])
            if match and row["discharge_ah"] and float(row["discharge_ah"]) > 0:
                grouped[row["cell"]].append((int(match.group(1)), float(row["discharge_ah"]), row["label"]))
    if sorted(grouped) != [f"Cell{i}" for i in range(1, 9)]:
        raise ValueError("Oxford 派生表应覆盖 8 只电芯")
    return [
        Trace("Oxford", cell, np.array(x), np.array(y), list(keys))
        for cell, values in sorted(grouped.items())
        for x, y, keys in [zip(*sorted(values), strict=True)]
    ]


def plot_data(catalog, figures):
    plt.rcParams.update({
        "font.family": ["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    })
    palette = ("#176D84", "#BB5D32", "#527B4D", "#7D5C93", "#007F73", "#CB8A37", "#375986", "#787878")
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.2), layout="constrained")
    for (dataset, traces), ax in zip(catalog.items(), axes.flat):
        nominal, ratio, step, _ = RULES[dataset]
        for index, series in enumerate(traces):
            group = int(series.cell[1]) - 1 if dataset == "MIT" else index
            label = series.cell
            if dataset == "MIT":
                label = f"第 {group + 1} 批" if index == 0 or series.cell[1] != traces[index-1].cell[1] else None
            grid = np.arange(series.cycle[0], series.cycle[-1] + step, step)
            capacity = np.full(len(grid), np.nan)
            capacity[(series.cycle - grid[0]) // step] = series.capacity
            ax.plot(grid, capacity, color=palette[group], label=label,
                    lw=.65 if dataset == "MIT" else 1.4, alpha=.3 if dataset == "MIT" else .93)
        ax.axhline(round(nominal * ratio, 6), color="#30373B", ls="--", lw=1.2,
                   label=f"EOL 容量阈值 {nominal * ratio:.3f} Ah")
        x_label = {
            "NASA": "放电记录序号", "CALCE": "按时间拼接的候选放电序号",
            "MIT": "续测校正后的循环数", "Oxford": "老化循环数（约每 100 次检查）",
        }[dataset]
        ax.set(title=f"{dataset}  ·  {len(traces)} 只电芯", xlabel=x_label, ylabel="放电容量（Ah）")
        ax.grid(axis="y", color="#DDE4E8", linewidth=.7)
        ax.legend(ncols=2, loc="best", fontsize=8, framealpha=.92)
    for ax in list(axes.flat)[len(catalog):]:
        ax.set_visible(False)
    fig.suptitle("四套公开电池数据的全观测期容量退化曲线", fontsize=17, color="#17374E")
    fig.savefig(figures / "四套数据全观测期退化曲线.png", dpi=230, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "原始数据")
    parser.add_argument("--datasets", nargs="+", choices=list(RULES), default=list(RULES))
    args = parser.parse_args()
    output = ROOT / "数据"
    figures = ROOT / "图"
    output.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)
    loaders = {"NASA": lambda: load_nasa(args.raw_dir), "CALCE": lambda: load_calce(args.raw_dir, output),
               "MIT": lambda: load_mit(args.raw_dir, output), "Oxford": lambda: load_oxford(args.raw_dir)}
    catalog = {}
    for dataset in args.datasets:
        traces = loaders[dataset]()
        catalog[dataset] = traces
        ref = RULES[dataset][0]
        write_csv(output / f"{dataset}_容量.csv", [
            {"dataset": dataset, "cell": trace.cell, "cycle": int(c), "capacity_ah": q,
             "soh_pct": q / ref * 100, "source": k}
            for trace in traces for c, q, k in
            zip(trace.cycle, trace.capacity, trace.source_id, strict=True)
        ])
        write_csv(output / f"{dataset}_逐电芯EOL.csv", [lifespan(t) for t in traces])
        print(dataset, "电芯", len(traces), "容量点", sum(len(t.cycle) for t in traces),
              "有EOL", sum(lifespan(t)["eol_cycle"] is not None for t in traces), flush=True)
    if set(catalog) == set(RULES):
        plot_data(catalog, figures)
        source_manifest = []
        for path in sorted(args.raw_dir.iterdir()):
            if path.suffix in (".zip", ".json", ".csv", ".md"):
                with path.open("rb") as stream:
                    digest = sha256()
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(block)
                source_manifest.append({"file": path.name, "bytes": path.stat().st_size, "sha256": digest.hexdigest()})
        write_csv(output / "来源文件清单.csv", source_manifest)


if __name__ == "__main__":
    main()
