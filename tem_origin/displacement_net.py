"""Small displacement-and-uncertainty network (U-Net): definition and inputs.
The trained weights are in models/displacement_net.pt (override with env TRACE_DISPLACEMENT_MODEL)."""
from __future__ import annotations

import cv2
import numpy as np


_DIS = None


def dis_flow(I0, In, init=None):
    global _DIS
    if _DIS is None:
        _DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    return _DIS.calc(I0, In, None if init is None else init.copy())


def features(I0, In, flow):
    """Network input (C, H, W) float32."""
    H, W = I0.shape
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    warped = cv2.remap(In.astype(np.float32), gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_CUBIC,
                       borderMode=cv2.BORDER_REFLECT)
    a = I0.astype(np.float32); a = (a - a.mean()) / (a.std() + 1e-6)
    b = (warped - warped.mean()) / (warped.std() + 1e-6)
    f = flow - np.median(flow.reshape(-1, 2), 0)
    return np.stack([a, b, a - b, np.abs(a - b), f[..., 0], f[..., 1]]).astype(np.float32)


def build_model(c=24):
    import torch
    import torch.nn as nn

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GELU(), nn.Conv2d(o, o, 3, padding=1), nn.GELU())

    class Net(nn.Module):
        """3-level U-Net. Output: residual flow (2) and log-variance (2)."""

        def __init__(self):
            super().__init__()
            self.e1, self.e2, self.e3 = block(6, c), block(c, 2 * c), block(2 * c, 4 * c)
            self.d2, self.d1 = block(6 * c, 2 * c), block(3 * c, c)
            self.out = nn.Conv2d(c, 4, 1)
            self.pool = nn.AvgPool2d(2)
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

        def forward(self, x):
            a = self.e1(x); b = self.e2(self.pool(a)); z = self.e3(self.pool(b))
            y = self.d2(torch.cat([self.up(z), b], 1))
            y = self.d1(torch.cat([self.up(y), a], 1))
            o = self.out(y)
            return o[:, :2], o[:, 2:].clamp(-12, 4)

    return Net()
