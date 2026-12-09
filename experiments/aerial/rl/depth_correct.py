"""Log-depth correction on a frozen Town13 depth head.

The head stays frozen. A small network reads the decoder neck, the predicted
depth, and the image, and outputs a per-pixel log correction μ and a log
variance. Flight uses d·e^μ. It does not shrink by kσ. σ is only the
calibration term in the β-NLL.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

NECK_CH = 128
MAX_LOG = 1.5


class DepthCorrect(nn.Module):
    def __init__(self, neck_ch: int = NECK_CH, max_log: float = MAX_LOG):
        super().__init__()
        self.max_log = float(max_log)
        self.stem = nn.Sequential(
            nn.Conv2d(neck_ch + 4, 32, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.down = nn.Sequential(
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
        )
        self.up = nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1)
        self.out = nn.Conv2d(64, 2, 1)
        nn.init.zeros_(self.out.weight)
        # μ raw = 0, log-variance = log(0.04) so the std of log-depth starts at 0.2.
        self.out.bias.data.copy_(torch.tensor([0.0, -3.2]))
        self._neck = None
        self._hook = None

    def attach(self, model) -> None:
        """Remember the 128-channel map that enters the depth head's last conv."""

        def hook(_module, inputs, _output):
            self._neck = inputs[0].detach()

        if self._hook is not None:
            self._hook.remove()
        self._hook = model.decoder.scratch.output_conv2.register_forward_hook(hook)

    def forward(self, depth: torch.Tensor, neck: torch.Tensor, rgb: torch.Tensor):
        """``depth`` ``[B,H,W]`` meters, ``neck`` ``[B,128,h,w]``, ``rgb`` ``[B,H,W,3]``."""
        if depth.dim() != 3:
            raise ValueError(f"depth must be [B,H,W], got {tuple(depth.shape)}")
        if neck.shape[-2:] != depth.shape[-2:]:
            neck = F.interpolate(neck, size=depth.shape[-2:], mode="bilinear", align_corners=False)
        image = rgb
        if image.dim() == 3:
            image = image.unsqueeze(0)
        if image.shape[-1] == 3:
            image = image.permute(0, 3, 1, 2)
        image = image.float()
        if float(image.detach().max()) > 1.5:
            image = image / 255.0
        if image.shape[-2:] != depth.shape[-2:]:
            image = F.interpolate(image, size=depth.shape[-2:], mode="bilinear", align_corners=False)
        log_d = torch.log(depth.clamp(min=0.3)).unsqueeze(1)
        hidden = self.stem(torch.cat([neck, log_d, image], dim=1))
        low = self.down(hidden)
        up = self.up(low)
        if up.shape[-2:] != hidden.shape[-2:]:
            up = F.interpolate(up, size=hidden.shape[-2:], mode="bilinear", align_corners=False)
        raw = self.out(torch.cat([hidden, up], dim=1))
        mu = self.max_log * torch.tanh(raw[:, 0])
        log_var = raw[:, 1].clamp(-8.0, 4.0)
        return depth * torch.exp(mu), mu, log_var

    def correct_depth(self, depth: torch.Tensor, rgb: torch.Tensor) -> torch.Tensor:
        """Apply the neck captured by ``attach`` during the frozen forward."""
        neck = self._neck
        self._neck = None
        if neck is None:
            return depth
        single = depth.dim() == 2
        d = depth.unsqueeze(0) if single else depth
        if rgb is not None and rgb.dim() == 3:
            rgb = rgb.unsqueeze(0)
        corr, _, _ = self.forward(d, neck, rgb)
        return corr[0] if single else corr


def beta_nll(corrected: torch.Tensor, gt: torch.Tensor, log_var: torch.Tensor, beta: float = 0.5) -> torch.Tensor:
    """β-NLL on log depth. β=0 is plain NLL; β=1 stops σ from hiding hard pixels."""
    valid = torch.isfinite(gt) & (gt > 0.3) & (gt < 120.0) & torch.isfinite(corrected)
    if int(valid.sum()) < 16:
        return corrected.sum() * 0.0
    err2 = (torch.log(corrected.clamp(min=0.3)) - torch.log(gt.clamp(min=0.3))) ** 2
    nll = 0.5 * torch.exp(-log_var) * err2 + 0.5 * log_var
    weight = torch.exp(log_var).detach().clamp(min=1e-4).pow(float(beta))
    return (weight * nll)[valid].mean()
