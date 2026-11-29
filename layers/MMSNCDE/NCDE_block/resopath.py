"""Historical controlled dynamics and continuous-time forecasting for ResoPath."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchdiffeq import odeint

from ..MissingnessAware.resopath import MissingnessPath, missingness_descriptors
from .MMS_NCDE import BoundedFiLMGenerator, MaDFEncoder


class FiLMField(nn.Module):
    """State features, bounded FiLM modulation, and an affine projection."""

    def __init__(
        self,
        hidden_channels: int,
        width: int,
        embedding_channels: int,
        film_width: int | None,
        output_channels: int,
        alpha_gamma: float,
        alpha_beta: float,
    ) -> None:
        super().__init__()
        self.features = nn.Linear(hidden_channels, width)
        self.film = BoundedFiLMGenerator(
            embedding_channels,
            width,
            film_width,
            alpha_gamma=alpha_gamma,
            alpha_beta=alpha_beta,
        )
        self.projection = nn.Linear(width, output_channels)

    def forward(self, state: Tensor, embedding: Tensor) -> Tensor:
        scale, shift = self.film(embedding)
        return self.projection(scale * F.silu(self.features(state)) + shift)


class ResoPathDynamics(nn.Module):
    """Integrate scale-specific historical CDEs and an age-augmented future ODE.

    The historical solver uses a shared parameter in [0, 1]. Each control
    includes physical time as its last coordinate. Its derivative must be
    with respect to the historical solver parameter.
    """

    def __init__(
        self,
        input_channels: int,
        hidden_channels: int,
        output_channels: int,
        num_scales: int,
        vector_field_width: int,
        missingness_embedding_channels: int,
        missingness_encoder_width: int | None = None,
        film_width: int | None = None,
        *,
        alpha_gamma: float = 1.0,
        alpha_beta: float = 1.0,
        atol: float = 1e-3,
        rtol: float = 1e-3,
        solver: str = "midpoint",
        adjoint: bool = False,
        future_field_width: int | None = None,
        future_step_size: float | None = None,
    ) -> None:
        super().__init__()
        if adjoint:
            raise ValueError("ResoPath uses direct differentiation of its learned control paths.")
        if solver not in {"midpoint", "rk4", "dopri5"}:
            raise ValueError(f"Unsupported ResoPath solver: {solver!r}.")
        if future_step_size is not None and not 0 < future_step_size < float("inf"):
            raise ValueError("ResoPath future_step_size must be finite and positive.")
        self.control_channels = input_channels + 1
        self.hidden_channels = hidden_channels
        self.atol = atol
        self.rtol = rtol
        self.solver = solver
        self.future_step_size = future_step_size

        self.missingness_encoder = MaDFEncoder(
            2 * input_channels,
            missingness_embedding_channels,
            missingness_encoder_width,
        )
        self.initial = nn.ModuleList(
            nn.Linear(self.control_channels, hidden_channels) for _ in range(num_scales)
        )
        self.historical_fields = nn.ModuleList(
            FiLMField(
                hidden_channels,
                vector_field_width,
                missingness_embedding_channels,
                film_width,
                hidden_channels * self.control_channels,
                alpha_gamma,
                alpha_beta,
            )
            for _ in range(num_scales)
        )
        self.terminal_fusion = nn.Linear(num_scales * hidden_channels, hidden_channels)
        self.future_field = FiLMField(
            hidden_channels,
            vector_field_width if future_field_width is None else future_field_width,
            missingness_embedding_channels,
            film_width,
            hidden_channels,
            alpha_gamma,
            alpha_beta,
        )
        self.readout = nn.Linear(hidden_channels, output_channels)

    def encode_history(
        self, control, missingness: MissingnessPath, history_grid: Tensor
    ) -> Tensor:
        """Return the affine fusion of all terminal branch states."""
        initial_control = control.evaluate(history_grid[0])
        state = torch.stack(
            [
                initialize(initial_control[:, scale])
                for scale, initialize in enumerate(self.initial)
            ],
            dim=1,
        )

        def rhs(t: Tensor, z: Tensor, *, left_limit: bool = False) -> Tensor:
            descriptor, recency = missingness.evaluate(t, left_limit=left_limit)
            embedding = self.missingness_encoder(descriptor)
            derivative = control.derivative(t)
            # Multiplying the driving increments is equivalent to multiplying
            # the value columns of the matrix field by the same recency gates.
            gated_derivative = torch.cat(
                (derivative[..., :-1] * recency.unsqueeze(1), derivative[..., -1:]),
                dim=-1,
            )
            branch_derivatives = []
            for scale, field in enumerate(self.historical_fields):
                matrix = field(z[:, scale], embedding).reshape(
                    -1, self.hidden_channels, self.control_channels
                )
                branch_derivatives.append(
                    (matrix @ gated_derivative[:, scale].unsqueeze(-1)).squeeze(-1)
                )
            return torch.stack(branch_derivatives, dim=1)

        reset_times = missingness.reset_times.to(history_grid)
        if self.solver == "dopri5":
            # A final step also uses the left limit at T. The future rollout
            # starts from the post-observation ages supplied by missingness.
            jumps = torch.cat((reset_times, history_grid[-1:]))
            state = odeint(
                rhs,
                state,
                history_grid[[0, -1]],
                method=self.solver,
                atol=self.atol,
                rtol=self.rtol,
                options={"jump_t": jumps},
            )[-1]
        else:
            grid = torch.cat((history_grid, reset_times)).unique(sorted=True)
            state = self._integrate_fixed_history(control, missingness, grid, state)
        return self.terminal_fusion(state.flatten(start_dim=1))

    def _integrate_fixed_history(
        self, control, missingness: MissingnessPath, grid: Tensor, state: Tensor
    ) -> Tensor:
        # Control derivatives and FiLM parameters depend on time only. Evaluate
        # them in batches before stepping the recurrent part of the field.
        steps = grid[1:] - grid[:-1]
        times = torch.cat((grid[:-1], grid[:-1] + steps / 2))
        descriptor, recency = missingness.evaluate_grid(times)
        phase_count = 2
        if self.solver == "rk4":
            end_descriptor, end_recency = missingness.evaluate_grid(
                grid[1:], left_limit=True
            )
            times = torch.cat((times, grid[1:]))
            descriptor = torch.cat((descriptor, end_descriptor))
            recency = torch.cat((recency, end_recency))
            phase_count = 3

        embedding = self.missingness_encoder(descriptor)
        scales, shifts = zip(*(field.film(embedding) for field in self.historical_fields))
        scale = torch.stack(scales, dim=1)
        shift = torch.stack(shifts, dim=1)
        derivative = control.derivative_grid(times)
        driving = torch.cat(
            (derivative[..., :-1] * recency.unsqueeze(-2), derivative[..., -1:]),
            dim=-1,
        ).transpose(1, 2).flatten(1, 2)
        # Unbind all stages at once so each packed tensor has a single
        # backward operation that gathers the gradients from its stages.
        stages = [
            tuple(zip(gamma.unbind(), beta.unbind(), increments.unbind()))
            for gamma, beta, increments in zip(
                scale.chunk(phase_count), shift.chunk(phase_count), driving.chunk(phase_count)
            )
        ]

        # Keep the original independent parameters and evaluate the branch
        # projections as batched matrix products.
        features = [field.features for field in self.historical_fields]
        projections = [field.projection for field in self.historical_fields]
        feature_weights = torch.stack([layer.weight.T for layer in features])
        feature_bias = torch.stack([layer.bias for layer in features]).unsqueeze(1)
        projection_weights = torch.stack([layer.weight.T for layer in projections])
        projection_bias = torch.stack([layer.bias for layer in projections]).unsqueeze(1)

        def rhs(z: Tensor, stage: tuple[Tensor, Tensor, Tensor]) -> Tensor:
            gamma, beta, increments = stage
            hidden = F.silu(torch.baddbmm(feature_bias, z, feature_weights))
            output = torch.baddbmm(
                projection_bias, torch.addcmul(beta, gamma, hidden), projection_weights
            )
            matrix = output.reshape(-1, self.hidden_channels, self.control_channels)
            return torch.bmm(matrix, increments.unsqueeze(-1)).reshape_as(z)

        state = state.transpose(0, 1)
        for index, (dt, start, middle) in enumerate(zip(steps.unbind(), *stages[:2])):
            first = rhs(state, start)
            second = rhs(state + dt * first / 2, middle)
            if self.solver == "midpoint":
                state = state + dt * second
            else:
                third = rhs(state + dt * second / 2, middle)
                fourth = rhs(state + dt * third, stages[2][index])
                state = state + dt * (first + 2 * second + 2 * third + fourth) / 6
        return state.transpose(0, 1)

    def decode_future(
        self,
        terminal: Tensor,
        missingness: MissingnessPath,
        history_grid: Tensor,
        history_duration: Tensor,
        query_offsets: Tensor,
        query_valid: Tensor,
    ) -> Tensor:
        """Read the latent rollout at nonnegative physical offsets from T."""
        offsets = query_offsets.to(terminal)
        query_valid = query_valid.to(device=terminal.device, dtype=torch.bool)
        if offsets.ndim != 2 or offsets.shape != query_valid.shape:
            raise ValueError("ResoPath query offsets and validity must have shape [B, K].")
        if offsets.size(0) != terminal.size(0):
            raise ValueError("ResoPath history and queries must have the same batch size.")
        if (query_valid & (~torch.isfinite(offsets) | (offsets < 0))).any():
            raise ValueError("Valid ResoPath query offsets must be finite and nonnegative.")

        offsets = torch.where(query_valid, offsets, 0.0)
        duration = history_duration.to(terminal)
        if self.future_step_size is None:
            # In the default parameterization one solver unit spans one
            # sample's history. The age derivative restores physical units.
            clock_rate = torch.where(duration > 0, duration, 1.0).unsqueeze(-1)
            step_size = 1.0 / (history_grid.numel() - 1)
        else:
            clock_rate = torch.ones_like(duration).unsqueeze(-1)
            step_size = self.future_step_size
        query_times = offsets / clock_rate

        age = missingness.terminal_age.to(terminal)
        widths = missingness.widths.to(terminal)
        seen = missingness.seen

        def rhs(t: Tensor, augmented: Tensor) -> Tensor:
            state = augmented[:, : self.hidden_channels]
            current_age = augmented[:, self.hidden_channels :]
            descriptor, _ = missingness_descriptors(
                current_age, seen, widths, missingness.eps
            )
            embedding = self.missingness_encoder(descriptor)
            drift = self.future_field(state, embedding) * clock_rate
            return torch.cat((drift, clock_rate.expand_as(current_age)), dim=-1)

        initial = torch.cat((terminal, age), dim=-1)
        if query_times.numel() == 0:
            latent = terminal.unsqueeze(1)[:, :0]
        elif self.solver == "dopri5":
            all_times, indices = torch.cat(
                (query_times.new_zeros(1), query_times.flatten())
            ).unique(sorted=True, return_inverse=True)
            if all_times.numel() == 1:
                trajectory = initial.unsqueeze(0)
            else:
                trajectory = odeint(
                    rhs,
                    initial,
                    all_times,
                    method=self.solver,
                    atol=self.atol,
                    rtol=self.rtol,
                )
            rows = torch.arange(offsets.size(0), device=terminal.device).unsqueeze(1)
            latent = trajectory[indices[1:].reshape_as(offsets), rows, : self.hidden_channels]
        else:
            last_query = query_times.max()
            num_steps = int(torch.ceil(last_query / step_size).item())
            if num_steps == 0:
                latent = terminal.unsqueeze(1).expand(-1, offsets.size(1), -1)
            else:
                # Keep fixed-step endpoints independent of the query set.
                # A query is evaluated within its surrounding solver step.
                grid = torch.arange(
                    num_steps + 1, device=terminal.device, dtype=query_times.dtype
                ) * step_size
                grid = torch.cat((grid[:-1], torch.maximum(grid[-1:], last_query)))
                trajectory = odeint(rhs, initial, grid, method=self.solver)
                right = torch.searchsorted(grid, query_times.contiguous()).clamp(min=1)
                left = right - 1
                weight = (query_times - grid[left]) / (grid[right] - grid[left])
                rows = torch.arange(offsets.size(0), device=terminal.device).unsqueeze(1)
                latent = torch.lerp(
                    trajectory[left, rows, : self.hidden_channels],
                    trajectory[right, rows, : self.hidden_channels],
                    weight.unsqueeze(-1),
                )
        return torch.where(query_valid.unsqueeze(-1), self.readout(latent), 0.0)

    def forward(
        self,
        control,
        missingness: MissingnessPath,
        history_grid: Tensor,
        query_offsets: Tensor,
        query_valid: Tensor,
    ) -> Tensor:
        terminal = self.encode_history(control, missingness, history_grid)
        history_duration = (
            control.evaluate(history_grid[-1])[:, 0, -1]
            - control.evaluate(history_grid[0])[:, 0, -1]
        ).detach()
        return self.decode_future(
            terminal,
            missingness,
            history_grid,
            history_duration,
            query_offsets,
            query_valid,
        )
