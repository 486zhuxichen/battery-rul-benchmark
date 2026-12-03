import numpy as np


def make_windows(capacities: np.ndarray, window: int):
    """每组 X 是连续 window 个过去值，y 是紧接着的一个值。"""
    if window < 1 or len(capacities) <= window:
        raise ValueError("窗口长度必须大于 0，且小于记录总数。")
    targets_at = np.arange(window, len(capacities))
    x = np.array([capacities[t-window:t] for t in targets_at])
    y = capacities[targets_at]
    return targets_at, x, y
