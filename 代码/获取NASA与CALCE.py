"""从官方入口获取 NASA FY08Q4 和 CALCE CS2 的原始归档。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
import shutil
from zipfile import ZipFile, is_zipfile

from 读取MIT摘要 import RemoteMat, ROOT


NASA = "https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip"
CALCE = "https://web.calce.umd.edu/batteries/data"
CALCE_CELLS = ("CS2_35", "CS2_36", "CS2_37", "CS2_38")
NASA_CELLS = ("B0005", "B0006", "B0007", "B0018")


def nasa_archive(raw):
    output = raw / "NASA_FY08Q4.zip"
    if is_zipfile(output):
        return
    partial = output.with_suffix(".range-part")
    full = raw / "NASA_Battery_Data_Set.zip"
    stream = full if is_zipfile(full) else RemoteMat(NASA)
    try:
        with ZipFile(stream) as z:
            nested = [
                p for p in z.namelist()
                if p.lower().endswith(".zip") and "fy08q4" in p.lower()
            ]
            if len(nested) == 1:
                with z.open(nested[0]) as member, partial.open("wb") as destination:
                    shutil.copyfileobj(member, destination, length=512 * 1024)
            else:
                members = {
                    PurePosixPath(p).stem: p for p in z.namelist()
                    if PurePosixPath(p).name in {f"{cell}.mat" for cell in NASA_CELLS}
                }
                if set(members) != set(NASA_CELLS):
                    raise ValueError(f"未找到 FY08Q4 归档，官方目录摘要：{z.namelist()[:16]}")
                with ZipFile(partial, "w") as out:
                    for cell, path in members.items():
                        out.writestr(f"{cell}.mat", z.read(path))
    finally:
        if isinstance(stream, RemoteMat):
            stream.close()
    if not is_zipfile(partial):
        raise ValueError("NASA FY08Q4 归档结构无效")
    partial.replace(output)
    print(f"NASA FY08Q4：{output.stat().st_size:,} 字节", flush=True)


def calce_archive(raw, cell):
    output = raw / f"{cell}.zip"
    if is_zipfile(output):
        return
    partial = output.with_suffix(".range-part")
    with RemoteMat(f"{CALCE}/{cell}.zip") as stream, partial.open("wb") as file:
        shutil.copyfileobj(stream, file, length=stream.chunk_size)
    if not is_zipfile(partial):
        raise ValueError(f"{cell} 的下载归档结构无效")
    partial.replace(output)
    print(f"CALCE {cell}：{output.stat().st_size:,} 字节", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "原始数据")
    args = parser.parse_args()
    args.raw_dir.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        tasks = [pool.submit(nasa_archive, args.raw_dir)]
        tasks += [pool.submit(calce_archive, args.raw_dir, cell) for cell in CALCE_CELLS]
        for task in tasks:
            task.result()


if __name__ == "__main__":
    main()
