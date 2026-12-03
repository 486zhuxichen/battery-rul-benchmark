"""容量预测模型。复用入门项目的窗口和 LSTM 定义。"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from data_tools import make_windows
from model import LSTMForecaster

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (7, 19, 31, 42, 57)


class SmallTCN(nn.Module):
    """三层左填充膨胀卷积。末时刻特征只依赖历史窗口。"""

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Conv1d(1 if d == 1 else 8, 8, 3, dilation=d) for d in (1, 2, 4)
        )
        self.head = nn.Linear(8, 1)

    def forward(self, x):
        values = x.transpose(1, 2)
        for layer in self.layers:
            padding = layer.dilation[0] * (layer.kernel_size[0] - 1)
            values = F.relu(layer(F.pad(values, (padding, 0))))
        return self.head(values[:, :, -1])


def make_network(architecture):
    if architecture == "TCN":
        return SmallTCN()
    if architecture != "LSTM":
        raise ValueError(f"未知结构 {architecture}")
    return LSTMForecaster(1, 16, 1, 0.0, 1)


def fit_network(x_train, y_train, x_valid, y_valid, mean, scale,
                *, seed, delta, architecture="LSTM", epochs=120, patience=25, batch_size=16):
    """输入标准化一致。delta 只改变目标和对应的预测还原。"""
    torch.manual_seed(seed)
    if scale <= 0 or not np.isfinite(scale):
        raise ValueError("训练容量标准差必须是有效正数")

    def tensors(x, y):
        offset = x[:, -1] if delta else mean
        return (
            torch.from_numpy(((x - mean) / scale).astype(np.float32)[..., None]),
            torch.from_numpy(((y - offset) / scale).astype(np.float32)[:, None]),
        )

    train = TensorDataset(*tensors(x_train, y_train))
    valid_x, valid_y = tensors(x_valid, y_valid) if x_valid is not None else (None, None)
    loader = DataLoader(train, batch_size=batch_size, shuffle=False)
    model = make_network(architecture)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    loss_fn = nn.MSELoss()
    best_loss, best_weights, best_epoch = float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            loss = loss_fn(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if valid_x is None:
            continue
        model.eval()
        with torch.inference_mode():
            value = float(loss_fn(model(valid_x), valid_y).item())
        if value < best_loss - 1e-6:
            best_loss = value
            best_epoch = epoch
            best_weights = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= patience:
            break

    if valid_x is not None:
        if best_weights is None:
            raise RuntimeError("验证损失无有效记录")
        model.load_state_dict(best_weights)
    else:
        best_epoch = epoch
    model.eval()

    @torch.inference_mode()
    def predict(x):
        inputs = torch.from_numpy(((x - mean) / scale).astype(np.float32)[..., None])
        offset = x[:, -1] if delta else mean
        return model(inputs).numpy().reshape(-1) * scale + offset

    return predict, best_epoch, epoch


def ridge(x, y, alpha=0.01):
    """在输入尺度上做岭回归，截距不受惩罚。"""
    center = x.mean(axis=0)
    target = y.mean()
    design = x - center
    penalty = alpha * np.eye(design.shape[1])
    weight = np.linalg.solve(design.T @ design + penalty, design.T @ (y - target))
    return lambda z: (z - center) @ weight + target
