"""从 MATR 三批 MATLAB v7.3 归档读取每只电芯的原始循环摘要。"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import io
import json
from pathlib import Path
import re
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
import h5py
import requests


FILES = (
    ("2017-05-12", "5c86c0b5fa2ede00015ddf66"),
    ("2017-06-30", "5c86bf13fa2ede00015ddd82"),
    ("2018-04-12", "5c86bd64fa2ede00015ddbb2"),
)
RANGE_PATTERN = re.compile(r"bytes (\d+)-(\d+)/(\d+)")


class RemoteMat(io.RawIOBase):
    """以有限的 HTTP Range 请求读取 HDF5 的元数据与小型摘要数组。"""

    chunk_size = 512 * 1024
    request_limit = 1200

    def __init__(self, url):
        super().__init__()
        self.session = requests.Session()
        self.url = url
        self.position = 0
        self.requests = 0
        self.bytes_read = 0
        self.size = None
        self.read_chunk = lru_cache(maxsize=64)(self.fetch)
        try:
            self.read_chunk(0)
        except BaseException:
            self.close()
            raise

    def fetch(self, index):
        start = index * self.chunk_size
        stop = start + self.chunk_size - 1
        if self.size is not None:
            stop = min(stop, self.size - 1)
        for attempt in range(3):
            self.requests += 1
            if self.requests > self.request_limit:
                raise RuntimeError("摘要读取超过预期的 Range 请求数")
            try:
                with self.session.get(
                    self.url,
                    headers={"Range": f"bytes={start}-{stop}", "Accept-Encoding": "identity"},
                    timeout=(12, 35),
                    stream=True,
                ) as response:
                    span = RANGE_PATTERN.fullmatch(response.headers.get("Content-Range", ""))
                    if response.status_code != 206 or not span:
                        raise OSError(f"服务器未返回字节范围，HTTP {response.status_code}")
                    actual_start, actual_stop, size = map(int, span.groups())
                    if actual_start != start or actual_stop != min(stop, size - 1):
                        raise OSError(f"请求 [{start}, {stop}]，返回 [{actual_start}, {actual_stop}]")
                    if self.size is not None and self.size != size:
                        raise OSError("归档长度在读取期间发生变化")
                    data = response.content
                    if len(data) != actual_stop - actual_start + 1:
                        raise OSError("Range 响应长度不符")
                    self.url = response.url
                    self.size = size
                    self.bytes_read += len(data)
                    return data
            except (OSError, requests.RequestException):
                if attempt == 2:
                    raise
                time.sleep(0.4 * (attempt + 1))
        raise RuntimeError("无法读取归档")

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        origin = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = origin + offset
        return self.position

    def readinto(self, target):
        view = memoryview(target).cast("B")
        left = min(len(view), max(self.size - self.position, 0))
        written = 0
        while written < left:
            number, offset = divmod(self.position, self.chunk_size)
            chunk = self.read_chunk(number)
            count = min(left - written, len(chunk) - offset)
            view[written:written + count] = chunk[offset:offset + count]
            written += count
            self.position += count
        return written

    def close(self):
        if not self.closed:
            self.read_chunk.cache_clear()
            self.session.close()
        super().close()


def vector(dataset):
    return np.asarray(dataset).reshape(-1)


def text_field(batch, field, index):
    if field not in batch:
        return ""
    value = vector(batch.file[vector(batch[field])[index]])
    if value.dtype.kind not in "iu":
        return ""
    return "".join(chr(v) for v in value if 0 < v < 65536)


def read_batch(archive, number):
    batch = archive["batch"]
    records = []
    life_refs = vector(batch["cycle_life"])
    for i, ref in enumerate(vector(batch["summary"])):
        summary = archive[ref]
        cycle = vector(summary["cycle"])
        q_discharge = vector(summary["QDischarge"])
        if len(cycle) != len(q_discharge) or not len(cycle):
            raise ValueError(f"第 {number} 批第 {i} 只电芯缺少对应的容量或循环编号")
        source_life = float(vector(archive[life_refs[i]])[0])
        records.append({
            "raw_id": f"b{number}c{i}",
            "barcode": text_field(batch, "barcode", i),
            "policy": text_field(batch, "policy_readable", i),
            "source_cycle_life": source_life if np.isfinite(source_life) else None,
            "cycle": [float(c) if np.isfinite(c) else None for c in cycle],
            "q_discharge": [float(q) if np.isfinite(q) else None for q in q_discharge],
        })
    return records


def extract_one(item, local, remote, out):
    number, (date, file_id) = item
    path = out / f"MIT_batch{number}_summary.json"
    if path.is_file():
        print(f"MIT 批次 {number} 使用已提取摘要", flush=True)
        return
    name = f"{date}_batchdata_updated_struct_errorcorrect.mat"
    url = f"https://data.matr.io/1/api/v1/file/{file_id}/download"
    if (local / name).is_file():
        with h5py.File(local / name, "r") as archive:
            cells = read_batch(archive, number)
        size = (local / name).stat().st_size
        transferred = 0
    elif remote:
        with RemoteMat(url) as stream:
            with h5py.File(stream, "r") as archive:
                cells = read_batch(archive, number)
            size = stream.size
            transferred = stream.bytes_read
    else:
        raise FileNotFoundError(f"未找到 {name}。可指定 --remote 读取官方归档。")
    payload = {"batch": number, "archive": name, "url": url, "archive_bytes": size, "cells": cells}
    temporary = path.with_suffix(".part")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)
    print(f"MIT 批次 {number}：{len(cells)} 个原始通道，下载摘要所需字节 {transferred:,}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "原始数据")
    parser.add_argument("--remote", action="store_true", help="缺少本地 MAT 时从官方网址读取摘要")
    args = parser.parse_args()
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(
            lambda item: extract_one(item, args.raw_dir, args.remote, args.raw_dir),
            enumerate(FILES, 1),
        ))


if __name__ == "__main__":
    main()
