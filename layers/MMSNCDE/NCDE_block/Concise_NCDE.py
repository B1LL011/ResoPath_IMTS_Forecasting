"""A compact Neural CDE block with natural-cubic-spline data handling."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import torch
from torch import Tensor, nn

import controldiffeq


SplineCoefficients = Tuple[Tensor, Tensor, Tensor, Tensor]


class NCDE(nn.Module):
    """Neural CDE for batched sequences on a shared time grid.

    Parameters
    ----------
    input_channels:
        Number of channels in ``x``. Include time as one channel when the
        observation rate carries information.
    hidden_channels:
        Width of the latent CDE state.
    output_channels:
        Number of prediction channels.
    vector_field_width:
        Width of the vector-field MLP.

    Notes
    -----
    ``times`` has shape ``[length]`` and ``x`` has shape
    ``[..., length, input_channels]``. Missing observations may be NaNs;
    ``controldiffeq`` handles them while constructing the spline.
    """

    def __init__(
        self,
        input_channels: int,
        hidden_channels: int,
        output_channels: int,
        vector_field_width: int = 128,
        *,
        atol: float = 1e-2,
        rtol: float = 1e-2,
        adjoint: bool = True,
        solver: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.atol = atol
        self.rtol = rtol
        self.adjoint = adjoint
        self.solver = solver

        self.initial = nn.Linear(input_channels, hidden_channels)
        self.vector_field_net = nn.Sequential(
            nn.Linear(hidden_channels, vector_field_width),
            nn.ReLU(),
            nn.Linear(vector_field_width, hidden_channels * input_channels),
            nn.Tanh(),
        )
        self.readout = nn.Linear(hidden_channels, output_channels)

    @staticmethod
    def spline_coeffs(times: Tensor, x: Tensor) -> SplineCoefficients:
        """Precompute spline coefficients; cache these for repeated training."""
        return controldiffeq.natural_cubic_spline_coeffs(times, x)

    def _vector_field(self, z: Tensor) -> Tensor:
        """Map latent states to ``hidden_channels x input_channels`` matrices."""
        field = self.vector_field_net(z)
        return field.view(*z.shape[:-1], self.hidden_channels, self.input_channels)

    def forward(
        self,
        times: Tensor,
        x: Optional[Tensor] = None,
        *,
        coeffs: Optional[Sequence[Tensor]] = None,
        return_sequence: bool = False,
    ) -> Tensor:
        """Interpolate the control, solve the CDE, and return predictions.

        Supply exactly one of ``x`` (raw observations) or ``coeffs``
        (cached output of :meth:`spline_coeffs`). By default only the final
        prediction is returned. Set ``return_sequence=True`` for a prediction
        at every time in ``times``.

        The one-argument call is reserved internally for ``controldiffeq``,
        which requires the vector field itself to be an ``nn.Module``.
        """
        if x is None and coeffs is None:
            return self._vector_field(times)
        if (x is None) == (coeffs is None):
            raise ValueError("Supply exactly one of x or coeffs.")
        if times.ndim != 1 or times.numel() < 2:
            raise ValueError("times must be a 1D tensor with at least two entries.")

        if coeffs is None:
            if x.ndim < 2 or x.shape[-2] != times.numel():
                raise ValueError("x must have shape [..., len(times), input_channels].")
            if x.shape[-1] != self.input_channels:
                raise ValueError(
                    f"Expected {self.input_channels} input channels, got {x.shape[-1]}."
                )
            coeffs = self.spline_coeffs(times, x)
        else:
            coeffs = tuple(coeffs)
            if len(coeffs) != 4:
                raise ValueError("Natural cubic spline coeffs must contain four tensors.")

        spline = controldiffeq.NaturalCubicSpline(times, coeffs)
        z0 = self.initial(spline.evaluate(times[0]))
        output_times = times if return_sequence else times[[0, -1]]

        solver_kwargs = {"atol": self.atol, "rtol": self.rtol}
        if self.solver is not None:
            solver_kwargs["method"] = self.solver

        z = controldiffeq.cdeint(
            dX_dt=spline.derivative,
            z0=z0,
            func=self,
            t=output_times,
            adjoint=self.adjoint,
            **solver_kwargs,
        )
        prediction = self.readout(z)
        return prediction if return_sequence else prediction[-1]

"""
Basic Use
=============================
from Concise_NCDE import NCDE

model = NCDE(
    input_channels=3,
    hidden_channels=16,
    output_channels=1
)

# Directly process raw observations:
prediction = model(times, x)

# Recommended during repeated training: compute coefficients once.
coeffs = model.spline_coeffs(times, x)
prediction = model(times, coeffs=coeffs)

# Produce an output at every time point:
prediction_sequence = model(
    times,
    coeffs=coeffs,
    return_sequence=True
)

"""