"""ECGFounder (Li et al., NEJM AI 2025): the pre-trained network, its pre-processing, and weight loading.

The network is a 1D convolutional ResNet with squeeze-and-excitation: 12 leads x 5000 samples (10 s at
500 Hz) in, 1024 features out. The authors' last layer gives 150 diagnoses; we replace it with our own
layer for the 17 findings (scripts/run_ecgfounder.py) and never change the rest.

Adapted from https://github.com/PKUDigitalHealth/ECGFounder (net1d.py, util.py), MIT License,
Copyright (c) 2025 PKUDigitalHealth. Layers that the released model does not use (batch norm, dropout)
are left out. Weights: huggingface.co/PKUDigitalHealth/ECGFounder, file 12_lead_ECGFounder.pth.
"""
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import median_filter
from scipy.signal import butter, filtfilt, iirnotch

WEIGHTS = Path(os.environ.get("ECGFOUNDER_WEIGHTS", "C:/data/ecgfounder/12_lead_ECGFounder.pth"))
WEIGHTS_SHA256 = "ee199f3781f4ae1f732973267f003da0a759ea12bddb0dd28a77faa60aca7997"
N_FEATURES = 1024
AF_OUTPUT = 5                     # "ATRIAL FIBRILLATION" in the authors' 150 outputs; used as a sanity check

FS = 500
_NOTCH = iirnotch(50, 30, FS)
_BAND = butter(N=4, Wn=[0.67, 40], btype="bandpass", fs=FS)


def preprocess(x: np.ndarray) -> np.ndarray:
    """(5000, 12) mV at 500 Hz -> (12, 5000) float32, exactly as the authors' dataset.py: 50 Hz notch,
    0.67-40 Hz band-pass, minus a 0.4 s running median (baseline), then one z-score over all leads."""
    x = np.nan_to_num(np.asarray(x, dtype=np.float64)).T
    x = filtfilt(*_BAND, filtfilt(*_NOTCH, x, axis=1), axis=1)
    # one lead at a time: same numbers as a single 2D call, 17 times faster
    x = x - np.stack([median_filter(lead, size=201, mode="constant", cval=0.0) for lead in x])
    return ((x - x.mean()) / (x.std() + 1e-8)).astype(np.float32)


class SameConv(nn.Module):
    def __init__(self, c_in, c_out, kernel, stride=1, groups=1):
        super().__init__()
        self.kernel, self.stride = kernel, stride
        self.conv = nn.Conv1d(c_in, c_out, kernel, stride, groups=groups)

    def forward(self, x):
        n = x.shape[-1]
        p = max(0, ((n + self.stride - 1) // self.stride - 1) * self.stride + self.kernel - n)
        return self.conv(F.pad(x, (p // 2, p - p // 2)))


class Block(nn.Module):
    """1x1 conv -> grouped conv -> 1x1 conv, channel re-weighting (squeeze-and-excitation), plus a shortcut."""

    def __init__(self, c_in, c_out, kernel, stride, groups, downsample, first):
        super().__init__()
        self.first, self.pool = first, stride if downsample else 0
        self.extra = c_out - c_in
        self.conv1 = SameConv(c_in, c_out, 1)
        self.conv2 = SameConv(c_out, c_out, kernel, stride if downsample else 1, groups)
        self.conv3 = SameConv(c_out, c_out, 1)
        self.se_fc1, self.se_fc2 = nn.Linear(c_out, c_out // 2), nn.Linear(c_out // 2, c_out)

    def forward(self, x):
        out = self.conv1(x if self.first else F.silu(x))
        out = self.conv3(F.silu(self.conv2(F.silu(out))))
        out = out * torch.sigmoid(self.se_fc2(F.silu(self.se_fc1(out.mean(-1)))))[..., None]
        if self.pool:
            p = self.pool - 1
            x = F.max_pool1d(F.pad(x, (p // 2, p - p // 2)), self.pool)
        if self.extra:
            x = F.pad(x, (0, 0, self.extra // 2, self.extra - self.extra // 2))
        return out + x


class Stage(nn.Module):
    def __init__(self, c_in, c_out, n_blocks, index):
        super().__init__()
        self.block_list = nn.ModuleList(
            Block(c_in if b == 0 else c_out, c_out, 16, 2, c_out // 16, b == 0, index == 0 and b == 0)
            for b in range(n_blocks))

    def forward(self, x):
        for block in self.block_list:
            x = block(x)
        return x


class ECGFounder(nn.Module):
    def __init__(self):
        super().__init__()
        self.first_conv = SameConv(12, 64, 16, 2)
        channels, blocks = (64, 160, 160, 400, 400, 1024, 1024), (2, 2, 2, 3, 3, 4, 4)
        self.stage_list = nn.ModuleList(
            Stage(64 if i == 0 else channels[i - 1], c, n, i) for i, (c, n) in enumerate(zip(channels, blocks)))
        self.dense = nn.Linear(N_FEATURES, 150)

    def forward(self, x):
        """(batch, 12, 5000) -> features (batch, 1024), the authors' 150 outputs (batch, 150)."""
        x = F.silu(self.first_conv(x))
        for stage in self.stage_list:
            x = stage(x)
        features = x.mean(-1)
        return features, self.dense(features)


def load_model(device: str = "cpu", path: Path = WEIGHTS) -> ECGFounder:
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Download 12_lead_ECGFounder.pth from "
                                "huggingface.co/PKUDigitalHealth/ECGFounder")
    with open(path, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != WEIGHTS_SHA256:
        raise ValueError(f"{path} is not the published weights file (its checksum is different)")
    # weights_only: load numbers, never run code from the file. It also holds a few plain NumPy numbers.
    numpy_number = [(np._core.multiarray.scalar, "numpy.core.multiarray.scalar"), np.dtype, type(np.dtype("float64"))]
    with torch.serialization.safe_globals(numpy_number):
        state = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    model = ECGFounder()
    result = model.load_state_dict(state, strict=False)
    unused = [k for k in result.unexpected_keys if ".bn" not in k and not k.startswith("first_bn")]
    if result.missing_keys or unused:           # never run with part of the network left at random values
        raise ValueError(f"weights do not fit the network: missing {result.missing_keys}, unused {unused}")
    return model.eval().requires_grad_(False).to(device)
