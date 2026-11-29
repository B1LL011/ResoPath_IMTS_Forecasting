"""PyOmniTS adapter for the missingness-modulated multi-scale NCDE."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from utils.ExpConfigs import ExpConfigs


# Register the legacy vendored package roots and module aliases used by MMSNCDE.
_MMSNCDE_ROOT = Path(__file__).resolve().parents[1] / "layers" / "MMSNCDE"
_WAVELET_VENDOR_ROOT = _MMSNCDE_ROOT / "pytorch_wavelets"
if str(_WAVELET_VENDOR_ROOT) not in sys.path:
    sys.path.insert(0, str(_WAVELET_VENDOR_ROOT))

# Only the 1-D DWT is needed. A small package shim avoids importing the
# vendored package's unrelated 2-D DTCWT modules, whose legacy pkg_resources
# dependency is unavailable in newer minimal Python environments.
if "pytorch_wavelets" not in sys.modules:
    _wavelet_package = ModuleType("pytorch_wavelets")
    _wavelet_package.__path__ = [str(_WAVELET_VENDOR_ROOT / "pytorch_wavelets")]
    sys.modules["pytorch_wavelets"] = _wavelet_package
    from pytorch_wavelets.dwt.transform1d import DWT1DForward, DWT1DInverse

    _wavelet_package.DWT1DForward = DWT1DForward
    _wavelet_package.DWT1DInverse = DWT1DInverse

from layers.MMSNCDE.NCDE_block import controldiffeq as _controldiffeq  # noqa: E402

sys.modules.setdefault("controldiffeq", _controldiffeq)

from layers.MMSNCDE.NCDE_block import MSNCDE as _msncde_module  # noqa: E402

sys.modules.setdefault("MSNCDE", _msncde_module)

from layers.MMSNCDE.MissingnessAware.Missingness_Aware import (  # noqa: E402
    MissingnessAwareInformation,
)
from layers.MMSNCDE.MissingnessAware.resopath import (  # noqa: E402
    MissingnessPath,
    collect_observed_gaps,
    estimate_gap_widths,
)
from layers.MMSNCDE.NCDE_block.MMS_NCDE import MMSNCDE  # noqa: E402
from layers.MMSNCDE.NCDE_block.resopath import ResoPathDynamics  # noqa: E402
from layers.MMSNCDE.wavelet_block.wavDecBlock import WaveDecomposer  # noqa: E402


def _differentiable_spline_coeffs(times: Tensor, controls: Tensor):
    """Natural-cubic coefficients without detaching the learned controls.

    This is algebraically equivalent to the no-missing-value branch of the
    vendored helper. It uses concatenation instead of assignment into a fresh
    tensor, preserving autograd from the CDE path to the wavelet front end.
    ``controls`` arrives as ``[B, scales, channels, time]``.
    """
    path = controls.movedim(-1, -2).transpose(-1, -2)
    length = path.size(-1)
    time_diffs = times[1:] - times[:-1]
    reciprocal = time_diffs.reciprocal()

    if length == 2:
        a = path[..., :1]
        b = (path[..., 1:] - path[..., :1]) * reciprocal
        two_c = torch.zeros_like(a)
        three_d = torch.zeros_like(a)
    else:
        reciprocal_squared = reciprocal.square()
        three_path_diffs = 3.0 * (path[..., 1:] - path[..., :-1])
        six_path_diffs = 2.0 * three_path_diffs
        scaled_diffs = three_path_diffs * reciprocal_squared

        diagonal = torch.cat(
            (
                2.0 * reciprocal[:1],
                2.0 * (reciprocal[:-1] + reciprocal[1:]),
                2.0 * reciprocal[-1:],
            )
        )
        rhs = torch.cat(
            (
                scaled_diffs[..., :1],
                scaled_diffs[..., :-1] + scaled_diffs[..., 1:],
                scaled_diffs[..., -1:],
            ),
            dim=-1,
        )
        knot_derivatives = _controldiffeq.misc.tridiagonal_solve(
            rhs,
            reciprocal,
            diagonal,
            reciprocal,
        )

        a = path[..., :-1]
        b = knot_derivatives[..., :-1]
        two_c = (
            six_path_diffs * reciprocal
            - 4.0 * knot_derivatives[..., :-1]
            - 2.0 * knot_derivatives[..., 1:]
        ) * reciprocal
        three_d = (
            -six_path_diffs * reciprocal
            + 3.0 * (knot_derivatives[..., :-1] + knot_derivatives[..., 1:])
        ) * reciprocal_squared

    return tuple(coefficient.transpose(-1, -2) for coefficient in (a, b, two_c, three_d))


def _resample_observations(
    values: Tensor, times: Tensor, observed: Tensor, queries: Tensor
) -> Tensor:
    """Interpolate observed values channelwise with constant endpoint extension."""
    marked_times = times.unsqueeze(1).expand(-1, values.size(-1), -1)
    marked_times = marked_times.masked_fill(~observed.transpose(1, 2), torch.inf)
    knots, order = marked_times.sort(dim=-1, stable=True)
    samples = values.masked_fill(~observed, 0.0).transpose(1, 2).gather(-1, order)

    queries = queries.unsqueeze(1).expand(-1, values.size(-1), -1).contiguous()
    insertion = torch.searchsorted(knots, queries, right=True)
    last = (knots.isfinite().sum(dim=-1, keepdim=True) - 1).clamp_min(0)
    right = torch.minimum(insertion, last)
    # Use the last valid value at a repeated timestamp on both sides.
    right_time = knots.gather(-1, right)
    right = torch.minimum(torch.searchsorted(knots, right_time, right=True) - 1, last)
    left = torch.minimum((insertion - 1).clamp_min(0), last)
    left = torch.where(insertion == 0, right, left)

    left_time = knots.gather(-1, left)
    nonempty = left_time.isfinite()
    left_time = torch.where(nonempty, left_time, queries)
    right_time = torch.where(nonempty, right_time, queries)
    width = right_time - left_time
    distance = torch.where(width > 0, width, 1.0)
    fraction = ((queries - left_time) / distance).clamp(0.0, 1.0)
    return torch.lerp(samples.gather(-1, left), samples.gather(-1, right), fraction)


class _TimeAugmentedControl:
    """Evaluate physical time and the natural cubic value paths on a shared solver axis."""

    def __init__(self, grid: Tensor, bands: Tensor, start: Tensor, duration: Tensor):
        self.spline = _controldiffeq.NaturalCubicSpline(
            grid, _differentiable_spline_coeffs(grid, bands)
        )
        self.start = start
        self.duration = duration

    @staticmethod
    def _append_time(values: Tensor, time: Tensor) -> Tensor:
        return torch.cat((values, time[:, None, None].expand(-1, values.size(1), 1)), dim=-1)

    def evaluate(self, t: Tensor) -> Tensor:
        return self._append_time(self.spline.evaluate(t), self.start + t * self.duration)

    def derivative(self, t: Tensor) -> Tensor:
        return self._append_time(self.spline.derivative(t), self.duration)

    def derivative_grid(self, t: Tensor) -> Tensor:
        derivatives = self.spline.derivative_grid(t).movedim(-2, 0)
        time_derivative = self.duration[None, :, None, None].expand(
            t.numel(), -1, derivatives.size(2), 1
        )
        return torch.cat((derivatives, time_derivative), dim=-1)


def _scalar_times(mark: Tensor | None, values: Tensor) -> Tensor | None:
    if mark is not None and mark.shape == (*values.shape[:2], 1):
        return mark[..., 0].to(values)
    if mark is not None and mark.shape == values.shape[:2]:
        return mark.to(values)
    return None


class Model(nn.Module):
    """Forecasting/imputation adapter matching the PyOmniTS model API.

    The legacy path supports old checkpoints and imputation:
    ``x/x_mask/x_mark`` -> MaDF construction -> causal decay filling ->
    learnable wavelet denoising -> MMSNCDE -> temporal projection -> prediction.

    PyOmniTS supplies values in ``[B, T, C]`` layout. The MMSNCDE core uses
    ``[B, C, T]`` and is converted internally.
    """

    _SUPPORTED_TASKS = {
        "long_term_forecast",
        "short_term_forecast",
        "imputation",
    }

    def __init__(self, configs: ExpConfigs):
        super().__init__()
        self.configs = configs
        if configs.task_name not in self._SUPPORTED_TASKS:
            raise NotImplementedError(
                "MMSNCDE currently supports forecasting and imputation; "
                f"received task_name={configs.task_name!r}."
            )

        self.input_channels = configs.enc_in
        self.output_channels = configs.c_out
        self.input_length = configs.seq_len_max_irr or configs.seq_len
        self.output_length = configs.pred_len_max_irr or configs.pred_len
        if self.input_length is None or self.input_length < 2:
            raise ValueError("MMSNCDE needs an input sequence of at least two steps.")
        if self.output_length is None or self.output_length < 1:
            raise ValueError("MMSNCDE needs a positive output sequence length.")

        self.uses_revised_resopath = (
            configs.mmsncde_architecture == "revised" and configs.task_name != "imputation"
        )
        if self.uses_revised_resopath:
            self._init_revised(configs)
            return

        self.missingness_builder = MissingnessAwareInformation(
            eps=configs.mmsncde_missingness_eps,
            fallback_gap_width=configs.mmsncde_fallback_gap_width,
        )
        self.fcwd = WaveDecomposer(
            input_shape=(self.input_channels, self.input_length),
            wavelet=configs.mmsncde_wavelet,
            mode=configs.mmsncde_wavelet_mode,
            J=configs.mmsncde_denoising_levels,
            init_threshold=configs.mmsncde_init_threshold,
            hidden_channels=configs.mmsncde_denoising_channels,
            conditioning_strength=configs.mmsncde_conditioning_strength,
        )
        self.core_MMSNCDE = MMSNCDE(
            input_channels=self.input_channels,
            hidden_channels=configs.mmsncde_hidden_channels,
            output_channels=self.output_channels,
            levels=configs.mmsncde_levels,
            vector_field_width=configs.mmsncde_vector_field_width,
            missingness_channels=2 * self.input_channels,
            missingness_embedding_channels=(
                configs.mmsncde_missingness_embedding_channels
            ),
            missingness_encoder_width=configs.mmsncde_missingness_encoder_width,
            film_width=configs.mmsncde_film_width,
            readout_width=configs.mmsncde_readout_width,
            alpha_gamma=configs.mmsncde_alpha_gamma,
            alpha_beta=configs.mmsncde_alpha_beta,
            atol=configs.mmsncde_atol,
            rtol=configs.mmsncde_rtol,
            adjoint=bool(configs.mmsncde_adjoint),
            solver=configs.mmsncde_solver,
        )
        self.core_MMSNCDE.spline_coeffs = _differentiable_spline_coeffs

        # The CDE returns one feature vector at every input position. A shared
        # temporal head maps those representations to the requested horizon.
        self.output_dropout = nn.Dropout(configs.dropout)
        self.temporal_projection = nn.Linear(
            self.input_length,
            self.output_length,
        )

    def _init_revised(self, configs: ExpConfigs) -> None:
        grid_size = configs.mmsncde_grid_size or self.input_length
        if grid_size < 2:
            raise ValueError("The ResoPath grid needs at least two knots.")
        if configs.mmsncde_wavelet != "haar":
            raise ValueError("Revised ResoPath uses the Haar wavelet.")
        if not 0 < configs.mmsncde_gap_width_min <= configs.mmsncde_gap_width_max:
            raise ValueError("ResoPath gap width bounds must be ordered and positive.")

        self.register_buffer("history_grid", torch.linspace(0.0, 1.0, grid_size), persistent=False)
        initial_gap = min(
            max(configs.mmsncde_fallback_gap_width, configs.mmsncde_gap_width_min),
            configs.mmsncde_gap_width_max,
        )
        self.register_buffer("gap_widths", torch.full((self.input_channels,), initial_gap))
        self.fcwd = WaveDecomposer(
            input_shape=(self.input_channels, grid_size),
            J=configs.mmsncde_levels,
            init_threshold=configs.mmsncde_init_threshold,
            hidden_channels=configs.mmsncde_denoising_channels,
            conditioning_strength=configs.mmsncde_conditioning_strength,
            undecimated_transform=_msncde_module.AtrousWaveletTransform(
                configs.mmsncde_levels, padding_mode=configs.mmsncde_wavelet_mode
            ),
        )
        self.dynamics = ResoPathDynamics(
            input_channels=self.input_channels,
            output_channels=self.output_channels,
            hidden_channels=configs.mmsncde_hidden_channels,
            num_scales=configs.mmsncde_levels + 1,
            vector_field_width=configs.mmsncde_vector_field_width,
            missingness_embedding_channels=configs.mmsncde_missingness_embedding_channels,
            missingness_encoder_width=configs.mmsncde_missingness_encoder_width,
            film_width=configs.mmsncde_film_width,
            future_field_width=configs.mmsncde_readout_width,
            alpha_gamma=configs.mmsncde_alpha_gamma,
            alpha_beta=configs.mmsncde_alpha_beta,
            atol=configs.mmsncde_atol,
            rtol=configs.mmsncde_rtol,
            solver=configs.mmsncde_solver,
            adjoint=bool(configs.mmsncde_adjoint),
        )

    @torch.no_grad()
    def fit_missingness_timescales(self, train_data) -> None:
        """Fit pooled, within-history per-channel gaps without using augmented batches."""
        channel_gaps = [[] for _ in range(self.input_channels)]
        for batch in DataLoader(train_data, batch_size=64, collate_fn=list):
            batch_times = []
            batch_observed = []
            for sample in batch:
                values = torch.as_tensor(sample["x"])
                mark = sample.get("x_mark")
                if mark is not None:
                    mark = torch.as_tensor(mark).unsqueeze(0)
                times = _scalar_times(mark, values.unsqueeze(0))
                if times is None:
                    times = torch.linspace(0.0, 1.0, values.size(0), dtype=values.dtype)
                else:
                    times = times.squeeze(0)
                observed = values.isfinite()
                if "x_mask" in sample:
                    observed = observed & torch.as_tensor(sample["x_mask"]).bool()
                batch_times.append(times)
                batch_observed.append(observed)
            pooled = collect_observed_gaps(
                pad_sequence(batch_times, batch_first=True, padding_value=torch.nan),
                pad_sequence(batch_observed, batch_first=True),
            )
            for accumulated, gaps in zip(channel_gaps, pooled):
                accumulated.append(gaps)
        widths = estimate_gap_widths(
            [torch.cat(chunks) if chunks else torch.empty(0) for chunks in channel_gaps],
            fallback=self.configs.mmsncde_fallback_gap_width,
            minimum=self.configs.mmsncde_gap_width_min,
            maximum=self.configs.mmsncde_gap_width_max,
        )
        self.gap_widths.copy_(widths)

    def _forward_revised(
        self,
        x: Tensor,
        x_mark: Tensor | None,
        x_mask: Tensor | None,
        y_mark: Tensor | None,
        x_time_valid: Tensor | None,
        y_time_valid: Tensor | None,
        history_start: Tensor | None,
        history_end: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        if x.ndim != 3 or x.size(-1) != self.input_channels or x.size(1) == 0:
            raise ValueError("ResoPath expects nonempty [batch, history, channels] input.")
        if x_mask is not None and x_mask.shape != x.shape:
            raise ValueError("The history observation mask must match x.")

        times = _scalar_times(x_mark, x)
        has_query_time_coordinate = times is not None or x_mark is None or history_end is not None
        if times is None:
            grid = torch.linspace(0.0, 1.0, x.size(1), device=x.device, dtype=x.dtype)
            origin = x.new_zeros((x.size(0), 1))
            if history_start is not None:
                origin = history_start.to(x).reshape(-1, 1).expand_as(origin)
            extent = origin + 1.0
            if history_end is not None:
                extent = history_end.to(x).reshape(-1, 1).expand_as(origin)
            times = torch.lerp(origin, extent, grid)
        valid_history = times.isfinite()
        if x_time_valid is not None:
            valid_history = valid_history & x_time_valid.to(device=x.device, dtype=torch.bool)
        observed = x.isfinite() & valid_history.unsqueeze(-1)
        if x_mask is not None:
            observed = observed & x_mask.to(device=x.device, dtype=torch.bool)

        if history_start is None:
            first = times.masked_fill(~valid_history, torch.inf).amin(dim=1)
            start = torch.where(first.isfinite(), first, 0.0)
        else:
            start = history_start.to(x).reshape(-1).expand(x.size(0))
        if history_end is None:
            last = times.masked_fill(~valid_history, -torch.inf).amax(dim=1)
            end = torch.where(last > start, last, start + 1.0 / max(x.size(1) - 1, 1))
        else:
            end = history_end.to(x).reshape(-1).expand(x.size(0))
        duration = end - start
        in_window = (times >= start.unsqueeze(-1)) & (times <= end.unsqueeze(-1))
        observed = observed & in_window.unsqueeze(-1)

        query_times = None
        if y_mark is not None and has_query_time_coordinate:
            if y_mark.ndim == 2 and y_mark.size(0) == x.size(0):
                query_times = y_mark.to(x)
            elif y_mark.ndim == 3 and y_mark.size(0) == x.size(0) and y_mark.size(-1) == 1:
                query_times = y_mark[..., 0].to(x)
        if query_times is None:
            steps = torch.arange(1, self.output_length + 1, dtype=x.dtype, device=x.device)
            offsets = duration[:, None] * steps / max(x.size(1) - 1, 1)
        else:
            offsets = query_times - end.unsqueeze(-1)
        valid_queries = offsets.isfinite()
        if y_time_valid is not None:
            valid_queries = valid_queries & y_time_valid.to(device=x.device, dtype=torch.bool)

        missingness = MissingnessPath(
            times, observed, start, end, self.gap_widths.to(x), self.configs.mmsncde_missingness_eps
        )
        grid = self.history_grid.to(x)
        sample_times = start.unsqueeze(-1) + duration.unsqueeze(-1) * grid
        bands = self.fcwd(_resample_observations(x, times, observed, sample_times))
        control = _TimeAugmentedControl(grid, bands, start, duration)
        prediction = self.dynamics(control, missingness, grid, offsets, valid_queries)
        return prediction, valid_queries

    def forward(
        self,
        x: Tensor,
        x_mark: Tensor | None = None,
        x_mask: Tensor | None = None,
        y: Tensor | None = None,
        y_mark: Tensor | None = None,
        y_mask: Tensor | None = None,
        exp_stage: str = "train",
        x_time_valid: Tensor | None = None,
        y_time_valid: Tensor | None = None,
        history_start: Tensor | None = None,
        history_end: Tensor | None = None,
        **kwargs,
    ) -> dict[str, Tensor]:
        if self.uses_revised_resopath:
            prediction, valid_queries = self._forward_revised(
                x, x_mark, x_mask, y_mark, x_time_valid, y_time_valid,
                history_start, history_end,
            )
            outputs = {"pred": prediction}
            if y is not None:
                length = prediction.size(1)
                feature_slice = slice(-1, None) if self.configs.features == "MS" else slice(None)
                true = y[:, -length:, feature_slice]
                if true.shape != prediction.shape:
                    raise ValueError(
                        f"ResoPath prediction and target shapes differ: {prediction.shape} and {true.shape}."
                    )
                outputs["true"] = true
                if y_mask is None:
                    mask = true.isfinite().to(dtype=true.dtype)
                else:
                    mask = y_mask[:, -length:, feature_slice]
                outputs["mask"] = mask.masked_fill(~valid_queries.unsqueeze(-1), 0)
            return outputs

        del y_mark, exp_stage, kwargs
        self._validate_input(x)

        if x_mask is None:
            x_mask = torch.isfinite(x).to(dtype=x.dtype)
        else:
            if x_mask.shape != x.shape:
                raise ValueError(
                    f"x_mask must match x shape {tuple(x.shape)}, "
                    f"got {tuple(x_mask.shape)}."
                )
            x_mask = x_mask.to(device=x.device, dtype=x.dtype)

        integration_times = torch.linspace(
            0.0,
            1.0,
            x.size(1),
            device=x.device,
            dtype=x.dtype,
        )
        observation_times = self._observation_times(
            x=x,
            x_mark=x_mark,
            integration_times=integration_times,
        )
        x, x_mask, observation_times, input_order = (
            self._sort_inputs_by_observation_time(
                x=x,
                x_mask=x_mask,
                observation_times=observation_times,
            )
        )
        valid_time_mask = x_mask.bool().any(dim=-1)
        missingness = self.missingness_builder(
            x_mark=observation_times.unsqueeze(-1),
            x_mask=x_mask,
            valid_time_mask=valid_time_mask,
        )

        filled_values = self._causal_exponential_decay_fill(
            values=x,
            observation_mask=x_mask,
            times=observation_times,
        )
        # The vendored inverse-DWT backward only computes high-pass gradients
        # when its low-pass input also needs a gradient. Raw dataset tensors do
        # not normally require one, so opt the filled control into autograd
        # during training to keep the learned thresholds trainable.
        if torch.is_grad_enabled() and not filled_values.requires_grad:
            filled_values.requires_grad_(True)
        controls = self.fcwd(filled_values.transpose(1, 2))

        # Requesting the full path is important for fixed-grid solvers such as
        # RK4: every observation interval then becomes an integration step.
        encoded_sequence = self.core_MMSNCDE(
            times=integration_times,
            x=controls,
            missingness=missingness,
            return_sequence=True,
        )
        prediction = self.temporal_projection(
            self.output_dropout(encoded_sequence)
        ).transpose(1, 2)

        outputs = {"pred": prediction}
        if y is not None:
            if (
                self.configs.task_name == "imputation"
                and y.shape[:2] == input_order.shape
            ):
                target_order = input_order.unsqueeze(-1).expand(
                    -1, -1, y.size(-1)
                )
                y = torch.gather(y, dim=1, index=target_order)
                if y_mask is not None:
                    y_mask = torch.gather(y_mask, dim=1, index=target_order)
            feature_slice = (
                slice(-1, None)
                if self.configs.features == "MS"
                else slice(None)
            )
            true = y[:, -self.output_length :, feature_slice]
            if true.shape != prediction.shape:
                raise ValueError(
                    "MMSNCDE prediction/target shapes differ: "
                    f"pred={tuple(prediction.shape)}, true={tuple(true.shape)}. "
                    "Check c_out, pred_len, and the irregular-length dataset settings."
                )
            outputs["true"] = true
            if y_mask is not None:
                outputs["mask"] = y_mask[:, -self.output_length :, feature_slice]
        return outputs

    def _validate_input(self, x: Tensor) -> None:
        if x.ndim != 3:
            raise ValueError("x must have PyOmniTS shape [B, T, C].")
        expected = (self.input_length, self.input_channels)
        if tuple(x.shape[1:]) != expected:
            raise ValueError(
                f"Expected x non-batch shape {expected}, got {tuple(x.shape[1:])}."
            )
        if not x.is_floating_point():
            raise TypeError("x must be a floating-point tensor.")

    @staticmethod
    def _observation_times(
        x: Tensor,
        x_mark: Tensor | None,
        integration_times: Tensor,
    ) -> Tensor:
        """Choose scalar timestamps for missingness gap calculations."""
        if (
            x_mark is not None
            and x_mark.ndim == 3
            and x_mark.shape[:2] == x.shape[:2]
            and x_mark.size(-1) == 1
        ):
            return x_mark[..., 0].to(device=x.device, dtype=x.dtype)
        return integration_times.unsqueeze(0).expand(x.size(0), -1)

    @staticmethod
    def _sort_inputs_by_observation_time(
        x: Tensor,
        x_mask: Tensor,
        observation_times: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Put each sample in chronological order without breaking alignment.

        Some irregular PyOmniTS datasets, notably HumanActivity, retain the
        order of sensor rows in the raw file even when their timestamps move
        backwards. The missingness trajectory and causal fill both require
        chronological input. A stable sort also preserves the source order of
        simultaneous observations and keeps padded/empty rows deterministic.
        """
        if observation_times.shape != x.shape[:2]:
            raise ValueError(
                "observation_times must match the batch/time dimensions of x; "
                f"received {tuple(observation_times.shape)} and {tuple(x.shape)}."
            )

        valid_rows = x_mask.bool().any(dim=-1)
        invalid_valid_times = valid_rows & ~torch.isfinite(observation_times)
        if invalid_valid_times.any():
            sample_index = torch.nonzero(
                invalid_valid_times.any(dim=1), as_tuple=False
            )[0, 0].item()
            raise ValueError(
                "Every observed input row needs a finite x_mark timestamp; "
                f"sample {sample_index} contains a non-finite valid timestamp."
            )

        # Non-finite timestamps can occur only in unused padding at this point;
        # place them last. All three tensors use the same permutation so values,
        # masks, and timestamps continue to describe the same observations.
        finite_times = torch.isfinite(observation_times)
        sort_keys = torch.where(
            finite_times,
            observation_times,
            torch.full_like(observation_times, float("inf")),
        )
        order = torch.argsort(sort_keys, dim=1, stable=True)
        channel_order = order.unsqueeze(-1).expand(-1, -1, x.size(-1))

        sorted_x = torch.gather(x, dim=1, index=channel_order)
        sorted_mask = torch.gather(x_mask, dim=1, index=channel_order)
        sorted_times = torch.gather(observation_times, dim=1, index=order)
        sorted_finite = torch.isfinite(sorted_times)
        last_finite = torch.where(
            sorted_finite,
            sorted_times,
            torch.full_like(sorted_times, float("-inf")),
        ).amax(dim=1, keepdim=True)
        last_finite = torch.where(
            torch.isfinite(last_finite),
            last_finite,
            torch.zeros_like(last_finite),
        )
        sorted_times = torch.where(sorted_finite, sorted_times, last_finite)
        return sorted_x, sorted_mask, sorted_times, order

    @staticmethod
    def _causal_exponential_decay_fill(
        values: Tensor,
        observation_mask: Tensor,
        times: Tensor,
        eps: float = 1e-8,
    ) -> Tensor:
        """Fill missing values using only information available so far."""
        batch_size, time_steps, channels = values.shape
        finite = torch.isfinite(values)
        observed_mask = observation_mask.bool() & finite
        clean_values = torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        times = times.to(device=values.device, dtype=values.dtype)

        positive_steps = (times[:, 1:] - times[:, :-1]).clamp_min(0.0)
        positive_steps = positive_steps[positive_steps > 0]
        default_width = (
            positive_steps.median()
            if positive_steps.numel()
            else values.new_tensor(1.0)
        )

        decay_widths = []
        for channel in range(channels):
            channel_gaps = []
            for batch_index in range(batch_size):
                indices = torch.nonzero(
                    observed_mask[batch_index, :, channel], as_tuple=False
                ).squeeze(-1)
                if indices.numel() >= 2:
                    gaps = times[batch_index, indices[1:]] - times[batch_index, indices[:-1]]
                    gaps = gaps[gaps > 0]
                    if gaps.numel():
                        channel_gaps.append(gaps)
            width = torch.cat(channel_gaps).median() if channel_gaps else default_width
            decay_widths.append(width.clamp_min(eps))
        decay_width = torch.stack(decay_widths).view(1, channels)

        last_value = values.new_zeros(batch_size, channels)
        elapsed_time = values.new_zeros(batch_size, channels)
        running_sum = values.new_zeros(batch_size, channels)
        running_count = values.new_zeros(batch_size, channels)
        filled_steps = []

        for step in range(time_steps):
            observed = observed_mask[:, step]
            current = clean_values[:, step]
            if step:
                delta_t = (times[:, step] - times[:, step - 1]).clamp_min(0.0)
                elapsed_time = elapsed_time + delta_t.unsqueeze(-1)

            prior = running_sum / running_count.clamp_min(1.0)
            last_value = torch.where(observed, current, last_value)
            elapsed_time = torch.where(observed, torch.zeros_like(elapsed_time), elapsed_time)
            freshness = torch.exp(-elapsed_time / decay_width)
            filled = torch.where(
                observed,
                current,
                freshness * last_value + (1.0 - freshness) * prior,
            )
            filled_steps.append(filled)

            running_sum = running_sum + current * observed.to(values.dtype)
            running_count = running_count + observed.to(values.dtype)

        return torch.stack(filled_steps, dim=1)
