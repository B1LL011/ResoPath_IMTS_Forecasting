"""Multi-scale Neural Controlled Differential Equation (MS-NCDE).

The model first applies an undecimated (a-trous) wavelet transform and then
evolves one independent NCDE state per wavelet scale.  The scale states are
solved jointly (the scale axis is treated as a batch axis), but the vector
field and initial projection of every scale have independent parameters.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

import controldiffeq


SplineCoefficients = Tuple[Tensor, Tensor, Tensor, Tensor]


class AtrousWaveletTransform(nn.Module):
    """Undecimated a-trous transform for tensors shaped ``[B, C, T]``.

    At level ``j`` the low-pass filter is dilated by ``2**j``. Details are
    defined by ``D_j = A_{j-1} - A_j``; consequently the returned components
    reconstruct the input exactly by summation (up to floating-point error).

    The default ``[1/2, 1/2]`` filter is the stationary Haar low-pass filter.
    A custom normalized 1-D low-pass filter may be supplied.
    """

    def __init__(
        self,
        levels: int,
        lowpass_filter: Optional[Sequence[float]] = None,
        padding_mode: str = "replicate",
    ) -> None:
        super().__init__()
        if levels < 1:
            raise ValueError("levels must be at least 1.")
        kernel = torch.as_tensor(
            [0.5, 0.5] if lowpass_filter is None else lowpass_filter,
            dtype=torch.get_default_dtype(),
        )
        if kernel.ndim != 1 or kernel.numel() < 2:
            raise ValueError("lowpass_filter must be a 1-D sequence of length >= 2.")
        if not torch.isfinite(kernel).all() or kernel.sum().abs() < 1e-12:
            raise ValueError("lowpass_filter must be finite and have a nonzero sum.")
        self.levels = levels
        self.padding_mode = padding_mode
        self.register_buffer("kernel", kernel / kernel.sum())

    def _smooth(self, x: Tensor, dilation: int) -> Tensor:
        channels = x.size(1)
        effective_size = dilation * (self.kernel.numel() - 1) + 1
        total_padding = effective_size - 1
        left = total_padding // 2
        right = total_padding - left
        if self.padding_mode in {"reflect", "symmetric", "periodization"}:
            length = x.size(-1)
            indices = torch.arange(-left, length + right, device=x.device)
            if self.padding_mode == "periodization":
                indices = indices.remainder(length)
            elif self.padding_mode == "symmetric":
                indices = indices.remainder(2 * length)
                indices = torch.minimum(indices, 2 * length - 1 - indices)
            elif length > 1:
                period = 2 * (length - 1)
                indices = indices.remainder(period)
                indices = torch.minimum(indices, period - indices)
            else:
                indices = torch.zeros_like(indices)
            x = x.index_select(-1, indices)
        else:
            mode = "constant" if self.padding_mode == "zero" else self.padding_mode
            x = F.pad(x, (left, right), mode=mode)
        weight = self.kernel.to(dtype=x.dtype).view(1, 1, -1).expand(channels, 1, -1)
        return F.conv1d(x, weight, dilation=dilation, groups=channels)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3:
            raise ValueError("x must have shape [batch, channels, time].")
        approximation = x
        components = []
        for level in range(self.levels):
            coarse = self._smooth(approximation, dilation=2**level)
            components.append(approximation - coarse)
            approximation = coarse
        components.append(approximation)
        return torch.stack(components, dim=1)  # [B, J+1, C, T]


class CDEFunc(nn.Module):
    """One scale-specific map R^d_h -> R^(d_h x d_u)."""

    def __init__(self, input_channels: int, hidden_channels: int, width: int) -> None:
        super().__init__()
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.net = nn.Sequential(
            nn.Linear(hidden_channels, width),
            nn.ReLU(),
            nn.Linear(width, hidden_channels * input_channels),
            nn.Tanh(),
        )

    def forward(self, z: Tensor) -> Tensor:
        field = self.net(z)
        return field.view(*z.shape[:-1], self.hidden_channels, self.input_channels)


class BlockDiagonalCDEFunc(nn.Module):
    """Apply an independent vector field to each entry of the scale axis."""

    def __init__(self, funcs: Sequence[CDEFunc]) -> None:
        super().__init__()
        self.funcs = nn.ModuleList(funcs)

    def forward(self, z: Tensor) -> Tensor:
        # z: [B, scales, d_h]; output: [B, scales, d_h, d_u].
        if z.ndim < 3 or z.size(-2) != len(self.funcs):
            raise ValueError(
                f"Expected a scale axis of length {len(self.funcs)}, got {tuple(z.shape)}."
            )
        return torch.stack(
            [func(z[..., scale, :]) for scale, func in enumerate(self.funcs)],
            dim=-3,
        )


class ScaleFusion1x1(nn.Module):
    """Learnable 1x1 scale convolution: beta - sum_j alpha_j z_j."""

    def __init__(self, num_scales: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.full((num_scales,), 1.0 / num_scales))
        self.beta = nn.Parameter(torch.zeros(()))

    def forward(self, z: Tensor) -> Tensor:
        if z.ndim != 4 or z.size(1) != self.alpha.numel():
            raise ValueError("z must have shape [B, num_scales, d_h, time].")
        return self.beta - torch.einsum("s,bshl->bhl", self.alpha, z)


class MSNCDE(nn.Module):
    """Multi-scale NCDE for multivariate time series.

    Parameters
    ----------
    input_channels:
        Number of channels C (and control dimension d_u) in the input.
    hidden_channels:
        Hidden state dimension d_h at every scale.
    output_channels:
        Number of final forecast channels.
    levels:
        Number J of wavelet detail levels. There are J+1 NCDE trajectories.

    Notes
    -----
    ``forward(times, x)`` expects ``x`` in the paper's ``[B, C, T]`` layout.
    By default it returns ``[B, output_channels]`` from the final time. Pass
    ``return_sequence=True`` to return ``[B, output_channels, T]``. Pass
    ``return_hidden=True`` additionally to obtain the scale-specific hidden
    trajectories ``[B, J+1, d_h, T]``.
    """

    def __init__(
        self,
        input_channels: int,
        hidden_channels: int,
        output_channels: int,
        levels: int,
        vector_field_width: int = 128,
        readout_width: Optional[int] = None,
        lowpass_filter: Optional[Sequence[float]] = None,
        *,
        atol: float = 1e-2,
        rtol: float = 1e-2,
        adjoint: bool = True,
        solver: Optional[str] = None,
    ) -> None:
        super().__init__()
        if input_channels < 1 or hidden_channels < 1 or output_channels < 1:
            raise ValueError("input, hidden, and output channels must be positive.")
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.output_channels = output_channels
        self.levels = levels
        self.num_scales = levels + 1
        self.atol = atol
        self.rtol = rtol
        self.adjoint = adjoint
        self.solver = solver

        self.wavelet = AtrousWaveletTransform(levels, lowpass_filter)
        self.initial = nn.ModuleList(
            nn.Linear(input_channels, hidden_channels) for _ in range(self.num_scales)
        )
        self.func = BlockDiagonalCDEFunc(
            [
                CDEFunc(input_channels, hidden_channels, vector_field_width)
                for _ in range(self.num_scales)
            ]
        )
        self.scale_fusion = ScaleFusion1x1(self.num_scales)

        if readout_width is None:
            self.readout = nn.Linear(hidden_channels, output_channels)
        else:
            self.readout = nn.Sequential(
                nn.Linear(hidden_channels, readout_width),
                nn.ReLU(),
                nn.Linear(readout_width, output_channels),
            )

    def wavelet_coefficients(self, x: Tensor) -> Tensor:
        """Return ``[D1, ..., DJ, AJ]`` with shape ``[B, J+1, C, T]``."""
        return self.wavelet(x)

    @staticmethod
    def spline_coeffs(times: Tensor, controls: Tensor) -> SplineCoefficients:
        """Build spline coefficients for controls shaped ``[B, S, C, T]``."""
        return controldiffeq.natural_cubic_spline_coeffs(
            times, controls.movedim(-1, -2)
        )

    def forward(
        self,
        times: Tensor,
        x: Tensor,
        *,
        return_sequence: bool = False,
        return_hidden: bool = False,
    ):
        if times.ndim != 1 or times.numel() < 2:
            raise ValueError("times must be a 1-D tensor with at least two entries.")
        if x.ndim != 3 or x.shape[1] != self.input_channels:
            raise ValueError(
                f"x must have shape [B, {self.input_channels}, len(times)]."
            )
        if x.shape[-1] != times.numel():
            raise ValueError("The time dimension of x must equal len(times).")
        if not bool(torch.all(times[1:] > times[:-1])):
            raise ValueError("times must be strictly increasing.")

        controls = self.wavelet_coefficients(x)  # [B, S, C, T]
        coeffs = self.spline_coeffs(times, controls)
        spline = controldiffeq.NaturalCubicSpline(times, coeffs)
        x0 = spline.evaluate(times[0])  # [B, S, C]
        z0 = torch.stack(
            [projection(x0[:, scale]) for scale, projection in enumerate(self.initial)],
            dim=1,
        )  # [B, S, H]

        output_times = times if return_sequence else times[[0, -1]]
        solver_kwargs = {"atol": self.atol, "rtol": self.rtol}
        if self.solver is not None:
            solver_kwargs["method"] = self.solver
        trajectories = controldiffeq.cdeint(
            dX_dt=spline.derivative,
            z0=z0,
            func=self.func,
            t=output_times,
            adjoint=self.adjoint,
            **solver_kwargs,
        )  # [L, B, S, H]

        hidden_by_scale = trajectories.permute(1, 2, 3, 0)  # [B, S, H, L]
        fused = self.scale_fusion(hidden_by_scale)  # [B, H, L]
        prediction = self.readout(fused.transpose(1, 2)).transpose(1, 2)
        if not return_sequence:
            prediction = prediction[..., -1]
        if return_hidden:
            return prediction, hidden_by_scale
        return prediction


# Friendly aliases for codebases using either spelling.
MultiScaleNCDE = MSNCDE


__all__ = [
    "AtrousWaveletTransform",
    "CDEFunc",
    "BlockDiagonalCDEFunc",
    "ScaleFusion1x1",
    "MSNCDE",
    "MultiScaleNCDE",
]
