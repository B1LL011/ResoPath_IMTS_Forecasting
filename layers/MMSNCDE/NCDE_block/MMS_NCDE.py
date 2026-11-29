"""Missingness-modulated multi-scale Neural CDE.

This module extends the multi-scale NCDE without changing any existing class
or function. The wavelet control X and the missingness-aware trajectory M are
interpolated separately. At every solver evaluation, M(t) modulates each
scale-specific vector field through FiLM instead of being concatenated to X.

Expected missingness input is the output of
``MissingnessAwareInformation.from_batch`` or either of its tensor layouts:

* ``trajectory``: ``[batch, time, channels, 2]``
* ``flat_trajectory``: ``[batch, time, 2 * channels]``
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Optional, Tuple, Union

import torch
from torch import Tensor, nn
import torchdiffeq

import controldiffeq
from MSNCDE import AtrousWaveletTransform, ScaleFusion1x1


SplineCoefficients = Tuple[Tensor, Tensor, Tensor, Tensor]
MissingnessInput = Union[Tensor, Mapping[str, Tensor]]


class MissingnessLinearInterpolation:
    """Continuous piecewise-linear path on one time grid.

    Linear interpolation is used for MaDFs because it preserves endpoint
    values and avoids cubic overshoot of confidence values near 0 and 1.
    Values must be shaped ``[..., time, channels]``.
    """

    def __init__(self, times: Tensor, values: Tensor) -> None:
        if times.ndim != 1 or times.numel() < 2:
            raise ValueError("times must be 1-D with at least two entries.")
        if values.ndim < 2 or values.size(-2) != times.numel():
            raise ValueError("values must have shape [..., len(times), channels].")
        if not bool(torch.all(times[1:] > times[:-1])):
            raise ValueError("times must be strictly increasing.")
        self.times = times
        self.values = values

    def evaluate(self, t: Tensor) -> Tensor:
        """Evaluate the path at a scalar solver time."""
        if t.numel() != 1:
            raise ValueError("Interpolation expects a scalar solver time.")
        scalar_t = t.reshape(())
        clipped_t = scalar_t.clamp(min=self.times[0], max=self.times[-1])
        right = torch.searchsorted(self.times, clipped_t, right=False)
        right = right.clamp(min=1, max=self.times.numel() - 1)
        left = right - 1

        t_left = self.times[left]
        t_right = self.times[right]
        weight = (clipped_t - t_left) / (t_right - t_left)
        left_value = self.values[..., left, :]
        right_value = self.values[..., right, :]
        return torch.lerp(left_value, right_value, weight)


class MaDFEncoder(nn.Module):
    """Encode the shared MaDF value M(t) into a compact representation."""

    def __init__(
        self,
        missingness_channels: int,
        embedding_channels: int,
        hidden_channels: Optional[int] = None,
    ) -> None:
        super().__init__()
        if missingness_channels < 1 or embedding_channels < 1:
            raise ValueError("missingness and embedding channels must be positive.")
        width = embedding_channels if hidden_channels is None else hidden_channels
        if width < 1:
            raise ValueError("hidden_channels must be positive.")
        self.net = nn.Sequential(
            nn.Linear(missingness_channels, width),
            nn.SiLU(),
            nn.Linear(width, embedding_channels),
        )

    def forward(self, missingness: Tensor) -> Tensor:
        return self.net(missingness)


class BoundedFiLMGenerator(nn.Module):
    """Generate bounded FiLM scale and shift parameters.

    The final heads start at zero, so the initial modulation is exactly the
    identity: ``scale = 1`` and ``shift = 0``. Training then learns bounded
    departures from this stable initialization.
    """

    def __init__(
        self,
        embedding_channels: int,
        feature_channels: int,
        hidden_channels: Optional[int] = None,
        *,
        alpha_gamma: float = 1.0,
        alpha_beta: float = 1.0,
    ) -> None:
        super().__init__()
        width = embedding_channels if hidden_channels is None else hidden_channels
        if embedding_channels < 1 or feature_channels < 1 or width < 1:
            raise ValueError("FiLM channel dimensions must be positive.")
        if alpha_gamma < 0 or alpha_beta < 0:
            raise ValueError("alpha_gamma and alpha_beta must be nonnegative.")

        self.alpha_gamma = float(alpha_gamma)
        self.alpha_beta = float(alpha_beta)
        self.normalization = nn.LayerNorm(embedding_channels)
        self.hidden = nn.Linear(embedding_channels, width)
        self.gamma_head = nn.Linear(width, feature_channels)
        self.beta_head = nn.Linear(width, feature_channels)
        nn.init.zeros_(self.gamma_head.weight)
        nn.init.zeros_(self.gamma_head.bias)
        nn.init.zeros_(self.beta_head.weight)
        nn.init.zeros_(self.beta_head.bias)

    def forward(self, embedding: Tensor) -> Tuple[Tensor, Tensor]:
        activation = torch.nn.functional.silu(
            self.hidden(self.normalization(embedding))
        )
        gamma = self.gamma_head(activation)
        beta = self.beta_head(activation)
        scale = 1.0 + self.alpha_gamma * torch.tanh(gamma)
        shift = self.alpha_beta * torch.tanh(beta)
        return scale, shift


class MissingnessAwareScaleCDEFunc(nn.Module):
    """One scale-specific vector field conditioned by an external MaDF path.

    ``z`` and the current wavelet control are projected separately and added.
    This retains the required state dependence of a Neural CDE without
    concatenating missingness to the control.
    """

    def __init__(
        self,
        input_channels: int,
        hidden_channels: int,
        missingness_channels: int,
        width: int,
        missingness_embedding_channels: int,
        missingness_encoder_width: Optional[int] = None,
        film_width: Optional[int] = None,
        *,
        alpha_gamma: float = 1.0,
        alpha_beta: float = 1.0,
    ) -> None:
        super().__init__()
        if min(input_channels, hidden_channels, width) < 1:
            raise ValueError("input, hidden, and width dimensions must be positive.")
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.missingness_channels = missingness_channels

        self.state_projection = nn.Linear(hidden_channels, width)
        self.control_projection = nn.Linear(input_channels, width, bias=False)
        self.missingness_encoder = MaDFEncoder(
            missingness_channels,
            missingness_embedding_channels,
            missingness_encoder_width,
        )
        self.film = BoundedFiLMGenerator(
            missingness_embedding_channels,
            width,
            film_width,
            alpha_gamma=alpha_gamma,
            alpha_beta=alpha_beta,
        )
        self.output = nn.Linear(width, hidden_channels * input_channels)

    def forward(
        self,
        z: Tensor,
        control_value: Tensor,
        missingness_value: Tensor,
    ) -> Tensor:
        if z.size(-1) != self.hidden_channels:
            raise ValueError("z has the wrong hidden-channel dimension.")
        if control_value.size(-1) != self.input_channels:
            raise ValueError("control_value has the wrong channel dimension.")
        if missingness_value.size(-1) != self.missingness_channels:
            raise ValueError("missingness_value has the wrong channel dimension.")

        hidden = torch.nn.functional.silu(
            self.state_projection(z) + self.control_projection(control_value)
        )
        embedding = self.missingness_encoder(missingness_value)
        scale, shift = self.film(embedding)
        conditioned = scale * hidden + shift
        field = torch.tanh(self.output(conditioned))
        return field.view(
            *z.shape[:-1], self.hidden_channels, self.input_channels
        )


class MissingnessAwareBlockCDEFunc(nn.Module):
    """Apply independent MaDF-conditioned vector fields across scales."""

    def __init__(self, funcs: Sequence[MissingnessAwareScaleCDEFunc]) -> None:
        super().__init__()
        if len(funcs) < 1:
            raise ValueError("At least one scale-specific function is required.")
        self.funcs = nn.ModuleList(funcs)

    def forward(
        self,
        z: Tensor,
        control_value: Tensor,
        missingness_value: Tensor,
    ) -> Tensor:
        if z.ndim != 3 or z.size(1) != len(self.funcs):
            raise ValueError(
                f"z must have shape [B, {len(self.funcs)}, hidden_channels]."
            )
        if control_value.ndim != 3 or control_value.size(1) != len(self.funcs):
            raise ValueError(
                f"control_value must have shape [B, {len(self.funcs)}, channels]."
            )
        if missingness_value.ndim != 2:
            raise ValueError("Shared missingness_value must have shape [B, channels].")
        return torch.stack(
            [
                func(z[:, scale], control_value[:, scale], missingness_value)
                for scale, func in enumerate(self.funcs)
            ],
            dim=1,
        )


class MissingnessConditionedVectorField(nn.Module):
    """Convert the conditioned CDE matrix field into an ODE derivative."""

    def __init__(
        self,
        control_path,
        missingness_path: MissingnessLinearInterpolation,
        func: MissingnessAwareBlockCDEFunc,
    ) -> None:
        super().__init__()
        self.control_path = control_path
        self.missingness_path = missingness_path
        self.func = func

    def forward(self, t: Tensor, z: Tensor) -> Tensor:
        control_value = self.control_path.evaluate(t)
        control_gradient = self.control_path.derivative(t)
        missingness_value = self.missingness_path.evaluate(t)
        matrix_field = self.func(z, control_value, missingness_value)
        return (matrix_field @ control_gradient.unsqueeze(-1)).squeeze(-1)


def missingness_conditioned_cdeint(
    control_path,
    missingness_path: MissingnessLinearInterpolation,
    z0: Tensor,
    func: MissingnessAwareBlockCDEFunc,
    t: Tensor,
    *,
    adjoint: bool = True,
    **kwargs,
) -> Tensor:
    """Integrate ``dZ = f(Z, X(t); M(t)) dX``.

    This is intentionally a new function. The project's existing ``cdeint``
    remains unchanged.
    """
    if not isinstance(func, nn.Module):
        raise ValueError("func must be an nn.Module.")
    if t.ndim != 1 or t.numel() < 2:
        raise ValueError("t must be 1-D with at least two entries.")

    t0 = t[0]
    control_value = control_path.evaluate(t0)
    control_gradient = control_path.derivative(t0)
    missingness_value = missingness_path.evaluate(t0)
    matrix_field = func(z0, control_value, missingness_value)

    if control_gradient.shape[:-1] != z0.shape[:-1]:
        raise ValueError("The control path and z0 have incompatible batch axes.")
    if matrix_field.shape[:-2] != z0.shape[:-1]:
        raise ValueError("The vector field and z0 have incompatible batch axes.")
    if matrix_field.size(-2) != z0.size(-1):
        raise ValueError("The vector field hidden dimension does not match z0.")
    if matrix_field.size(-1) != control_gradient.size(-1):
        raise ValueError("The vector field and control dimensions do not match.")
    if missingness_value.shape[0] != z0.shape[0]:
        raise ValueError("The missingness path and z0 have different batch sizes.")
    if adjoint and (
        control_value.requires_grad
        or control_gradient.requires_grad
        or missingness_value.requires_grad
    ):
        raise ValueError(
            "Adjoint integration cannot backpropagate into external path values. "
            "Use adjoint=False when gradients with respect to X or M are required."
        )

    odeint = torchdiffeq.odeint_adjoint if adjoint else torchdiffeq.odeint
    vector_field = MissingnessConditionedVectorField(
        control_path, missingness_path, func
    )
    return odeint(func=vector_field, y0=z0, t=t, **kwargs)


class MMSNCDE(nn.Module):
    """Missingness-modulated multi-scale NCDE.

    Parameters mirror ``MSNCDE``. By default, MaDF has two values per original
    channel, so ``missingness_channels`` defaults to ``2 * input_channels``.

    ``forward(times, x, missingness)`` expects ``x`` as ``[B, C, T]`` and
    accepts a MaDF dictionary, ``[B, T, C, 2]``, or ``[B, T, 2C]``.
    """

    def __init__(
        self,
        input_channels: int,
        hidden_channels: int,
        output_channels: int,
        levels: int,
        vector_field_width: int = 128,
        missingness_channels: Optional[int] = None,
        missingness_embedding_channels: int = 32,
        missingness_encoder_width: Optional[int] = None,
        film_width: Optional[int] = None,
        readout_width: Optional[int] = None,
        lowpass_filter: Optional[Sequence[float]] = None,
        *,
        alpha_gamma: float = 1.0,
        alpha_beta: float = 1.0,
        atol: float = 1e-2,
        rtol: float = 1e-2,
        adjoint: bool = True,
        solver: Optional[str] = None,
    ) -> None:
        super().__init__()
        if input_channels < 1 or hidden_channels < 1 or output_channels < 1:
            raise ValueError("input, hidden, and output channels must be positive.")
        if levels < 1:
            raise ValueError("levels must be at least 1.")
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.output_channels = output_channels
        self.levels = levels
        self.num_scales = levels + 1
        self.missingness_channels = (
            2 * input_channels
            if missingness_channels is None
            else missingness_channels
        )
        if self.missingness_channels < 1:
            raise ValueError("missingness_channels must be positive.")
        self.atol = atol
        self.rtol = rtol
        self.adjoint = adjoint
        self.solver = solver

        self.wavelet = AtrousWaveletTransform(levels, lowpass_filter)
        self.initial = nn.ModuleList(
            nn.Linear(input_channels, hidden_channels)
            for _ in range(self.num_scales)
        )
        self.func = MissingnessAwareBlockCDEFunc(
            [
                MissingnessAwareScaleCDEFunc(
                    input_channels=input_channels,
                    hidden_channels=hidden_channels,
                    missingness_channels=self.missingness_channels,
                    width=vector_field_width,
                    missingness_embedding_channels=missingness_embedding_channels,
                    missingness_encoder_width=missingness_encoder_width,
                    film_width=film_width,
                    alpha_gamma=alpha_gamma,
                    alpha_beta=alpha_beta,
                )
                for _ in range(self.num_scales)
            ]
        )
        self.scale_fusion = ScaleFusion1x1(self.num_scales)
        if readout_width is None:
            self.readout = nn.Linear(hidden_channels, output_channels)
        else:
            self.readout = nn.Sequential(
                nn.Linear(hidden_channels, readout_width),
                nn.SiLU(),
                nn.Linear(readout_width, output_channels),
            )

    def wavelet_coefficients(self, x: Tensor) -> Tensor:
        """Return ``[D1, ..., DJ, AJ]`` shaped ``[B, J+1, C, T]``."""
        return self.wavelet(x)

    @staticmethod
    def spline_coeffs(times: Tensor, controls: Tensor) -> SplineCoefficients:
        return controldiffeq.natural_cubic_spline_coeffs(
            times, controls.movedim(-1, -2)
        )

    def _prepare_missingness(
        self,
        missingness: MissingnessInput,
        *,
        batch_size: int,
        time_steps: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        if isinstance(missingness, Mapping):
            if "trajectory" in missingness:
                values = missingness["trajectory"]
            elif "flat_trajectory" in missingness:
                values = missingness["flat_trajectory"]
            else:
                raise KeyError(
                    "Missingness dictionary needs 'trajectory' or "
                    "'flat_trajectory'."
                )
        else:
            values = missingness
        if not isinstance(values, Tensor):
            raise TypeError("missingness values must be a torch.Tensor.")
        if values.ndim == 4:
            if values.size(-1) != 2:
                raise ValueError("4-D MaDF input must end with [tau_gap, confidence].")
            values = values.flatten(start_dim=-2)
        if values.ndim != 3:
            raise ValueError("MaDF must have shape [B, T, C, 2] or [B, T, 2C].")
        expected = (batch_size, time_steps, self.missingness_channels)
        if tuple(values.shape) != expected:
            raise ValueError(f"Expected MaDF shape {expected}, got {tuple(values.shape)}.")
        if not bool(torch.isfinite(values).all()):
            raise ValueError("MaDF contains NaN or infinite values.")
        return values.to(device=device, dtype=dtype)

    def forward(
        self,
        times: Tensor,
        x: Tensor,
        missingness: MissingnessInput,
        *,
        return_sequence: bool = False,
        return_hidden: bool = False,
    ):
        if times.ndim != 1 or times.numel() < 2:
            raise ValueError("times must be 1-D with at least two entries.")
        if x.ndim != 3 or x.size(1) != self.input_channels:
            raise ValueError(
                f"x must have shape [B, {self.input_channels}, len(times)]."
            )
        if x.size(-1) != times.numel():
            raise ValueError("The time dimension of x must equal len(times).")
        times = times.to(device=x.device, dtype=x.dtype)
        if not bool(torch.all(times[1:] > times[:-1])):
            raise ValueError("times must be strictly increasing.")

        madf_values = self._prepare_missingness(
            missingness,
            batch_size=x.size(0),
            time_steps=x.size(-1),
            device=x.device,
            dtype=x.dtype,
        )
        controls = self.wavelet_coefficients(x)
        coeffs = self.spline_coeffs(times, controls)
        control_path = controldiffeq.NaturalCubicSpline(times, coeffs)
        missingness_path = MissingnessLinearInterpolation(times, madf_values)

        x0 = control_path.evaluate(times[0])
        z0 = torch.stack(
            [projection(x0[:, scale]) for scale, projection in enumerate(self.initial)],
            dim=1,
        )
        output_times = times if return_sequence else times[[0, -1]]
        solver_kwargs = {"atol": self.atol, "rtol": self.rtol}
        if self.solver is not None:
            solver_kwargs["method"] = self.solver
        trajectories = missingness_conditioned_cdeint(
            control_path=control_path,
            missingness_path=missingness_path,
            z0=z0,
            func=self.func,
            t=output_times,
            adjoint=self.adjoint,
            **solver_kwargs,
        )

        hidden_by_scale = trajectories.permute(1, 2, 3, 0)
        fused = self.scale_fusion(hidden_by_scale)
        prediction = self.readout(fused.transpose(1, 2)).transpose(1, 2)
        if not return_sequence:
            prediction = prediction[..., -1]
        if return_hidden:
            return prediction, hidden_by_scale
        return prediction


MissingnessAwareMultiScaleNCDE = MMSNCDE


__all__ = [
    "MissingnessLinearInterpolation",
    "MaDFEncoder",
    "BoundedFiLMGenerator",
    "MissingnessAwareScaleCDEFunc",
    "MissingnessAwareBlockCDEFunc",
    "MissingnessConditionedVectorField",
    "missingness_conditioned_cdeint",
    "MMSNCDE",
    "MissingnessModulatedMultiScaleNCDE",
]
