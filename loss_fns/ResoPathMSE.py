"""Per-forecast masked mean squared error used by revised ResoPath."""

import torch
from torch import Tensor, nn

from utils.ExpConfigs import ExpConfigs


class Loss(nn.Module):
    def __init__(self, configs: ExpConfigs):
        super().__init__()
        self.eps = configs.mmsncde_missingness_eps

    def forward(
        self,
        pred: Tensor,
        true: Tensor,
        mask: Tensor | None = None,
        **kwargs,
    ) -> dict[str, Tensor]:
        observed = torch.ones_like(true, dtype=torch.bool) if mask is None else mask.bool()
        residual = torch.where(observed, pred - true, 0.0)
        squared_error = residual.square()
        count = observed.flatten(start_dim=1).sum(dim=1)
        sample_loss = squared_error.flatten(start_dim=1).sum(dim=1) / (count + self.eps)
        loss = sample_loss.sum() / (count > 0).sum().clamp_min(1)
        return {"loss": loss, "loss_reduction_none": squared_error}

