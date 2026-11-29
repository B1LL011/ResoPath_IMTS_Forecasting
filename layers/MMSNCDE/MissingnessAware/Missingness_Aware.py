"""Parameter-free missingness trajectories for PyOmniTS IMTS batches.

PyOmniTS collate functions expose irregular input batches as::

    x_mark: [batch, length, 1]  normalized timestamps
    x_mask: [batch, length, channels]  1 observed, 0 missing/padded

This module constructs, independently for every sample and channel,

    delta_c(t)   = t - time of the latest observation of channel c
    tau_gap_c(t) = log(1 + delta_c(t))
    q_c(t)       = exp(-delta_c(t) / (h_c + eps))

where h_c is estimated from positive consecutive observation gaps with the
Freedman-Diaconis rule.  The computation has no learnable parameters and is
intended to run before the first learned model block.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor, nn

__all__ = ["MissingnessAwareInformation"]


class MissingnessAwareInformation(nn.Module):
    """Construct missingness-aware trajectories from a PyOmniTS IMTS batch.

    Parameters
    ----------
    eps:
        Numerical lower bound used for widths and divisions.
    fallback_gap_width:
        Width used only when neither channel observations nor valid sample
        timestamps contain a positive gap.
    min_gap_width, max_gap_width:
        Optional bounds applied after estimating the gap width.

    Notes
    -----
    By default, ``h_c`` is estimated per sample and channel.  For stable
    train/validation/test behavior, a training-set estimate can instead be
    supplied with :meth:`set_gap_width` or the ``gap_width`` forward argument.
    """

    def __init__(
        self,
        eps: float = 1e-6,
        fallback_gap_width: float = 1.0,
        min_gap_width: float | None = None,
        max_gap_width: float | None = None,
    ) -> None:
        super().__init__()

        if eps <= 0:
            raise ValueError("eps must be positive.")
        if fallback_gap_width <= 0:
            raise ValueError("fallback_gap_width must be positive.")
        if min_gap_width is not None and min_gap_width <= 0:
            raise ValueError("min_gap_width must be positive when provided.")
        if max_gap_width is not None and max_gap_width <= 0:
            raise ValueError("max_gap_width must be positive when provided.")
        if (
            min_gap_width is not None
            and max_gap_width is not None
            and min_gap_width > max_gap_width
        ):
            raise ValueError("min_gap_width cannot exceed max_gap_width.")

        self.eps = float(eps)
        self.fallback_gap_width = float(fallback_gap_width)
        self.min_gap_width = min_gap_width
        self.max_gap_width = max_gap_width

        # None means that widths will be estimated from each incoming batch.
        self.register_buffer("fixed_gap_width", None, persistent=True)

    def set_gap_width(self, gap_width: Tensor | float) -> None:
        """Store a fixed scalar or per-channel width estimated on training data."""
        width = torch.as_tensor(gap_width).detach().flatten()
        if width.numel() == 0:
            raise ValueError("gap_width cannot be empty.")
        if not torch.isfinite(width).all() or (width <= 0).any():
            raise ValueError("Every gap width must be finite and positive.")
        self.fixed_gap_width = width

    def clear_gap_width(self) -> None:
        """Return to per-sample, per-channel width estimation."""
        self.fixed_gap_width = None

    @staticmethod
    def _extract_times(x_mark: Tensor) -> Tensor:
        if x_mark.ndim == 2:
            return x_mark
        if x_mark.ndim == 3 and x_mark.shape[-1] == 1:
            return x_mark[..., 0]
        raise ValueError(
            "x_mark must have PyOmniTS shape [B, L, 1] or [B, L]; "
            f"received {tuple(x_mark.shape)}."
        )

    def _validate_inputs(
        self,
        x_mark: Tensor,
        x_mask: Tensor,
        valid_time_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if not isinstance(x_mark, Tensor) or not isinstance(x_mask, Tensor):
            raise TypeError("x_mark and x_mask must be torch tensors.")
        if x_mask.ndim != 3:
            raise ValueError(
                "x_mask must have PyOmniTS shape [B, L, C]; "
                f"received {tuple(x_mask.shape)}."
            )

        times = self._extract_times(x_mark)
        if times.shape != x_mask.shape[:2]:
            raise ValueError(
                "x_mark and x_mask batch/time dimensions must agree; "
                f"received {tuple(times.shape)} and {tuple(x_mask.shape)}."
            )

        if times.device != x_mask.device:
            raise ValueError("x_mark and x_mask must be on the same device.")

        dtype = (
            times.dtype
            if times.is_floating_point() and times.dtype in (torch.float32, torch.float64)
            else torch.float32
        )
        times = times.to(dtype=dtype)
        observed = torch.nan_to_num(x_mask.to(dtype=dtype), nan=0.0) > 0

        if valid_time_mask is None:
            # PyOmniTS does not expose sequence lengths. Its collate functions
            # pad x_mask with zero, so this is the conservative row-valid rule.
            valid = observed.any(dim=-1)
        else:
            if valid_time_mask.ndim == 3 and valid_time_mask.shape[-1] == 1:
                valid_time_mask = valid_time_mask[..., 0]
            if valid_time_mask.shape != times.shape:
                raise ValueError(
                    "valid_time_mask must have shape [B, L] or [B, L, 1]."
                )
            valid = valid_time_mask.to(device=times.device, dtype=torch.bool)

        valid = valid & torch.isfinite(times)
        observed = observed & valid.unsqueeze(-1)

        # Invalid rows may contain PyOmniTS's synthetic padding timestamps.
        # Only the subsequence of valid timestamps must be monotone.
        for batch_index in range(times.shape[0]):
            valid_times = times[batch_index, valid[batch_index]]
            if valid_times.numel() > 1:
                differences = valid_times[1:] - valid_times[:-1]
                if (differences < -self.eps).any():
                    raise ValueError(
                        "Valid x_mark timestamps must be nondecreasing; "
                        f"sample {batch_index} is not sorted."
                    )

        return times, observed, valid

    @staticmethod
    def _positive_differences(values: Tensor, eps: float) -> Tensor:
        if values.numel() < 2:
            return values.new_empty(0)
        differences = values[1:] - values[:-1]
        return differences[differences > eps]

    def _bound_width(self, width: Tensor) -> Tensor:
        lower = self.min_gap_width or self.eps
        width = width.clamp_min(lower)
        if self.max_gap_width is not None:
            width = width.clamp_max(self.max_gap_width)
        return width

    def _estimate_gap_width(
        self,
        times: Tensor,
        observed: Tensor,
        valid: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Estimate per-sample/channel FD widths with robust fallbacks."""
        batch_size, _, channels = observed.shape
        widths = times.new_empty(batch_size, channels)
        gap_counts = torch.zeros(
            batch_size,
            channels,
            device=times.device,
            dtype=torch.long,
        )
        used_fallback = torch.zeros(
            batch_size,
            channels,
            device=times.device,
            dtype=torch.bool,
        )

        sample_fallbacks: list[Tensor | None] = []
        all_valid_gaps: list[Tensor] = []
        for batch_index in range(batch_size):
            sample_times = times[batch_index, valid[batch_index]]
            sample_gaps = self._positive_differences(sample_times, self.eps)
            if sample_gaps.numel() > 0:
                sample_fallbacks.append(sample_gaps.median())
                all_valid_gaps.append(sample_gaps)
            else:
                sample_fallbacks.append(None)

        if all_valid_gaps:
            global_fallback = torch.cat(all_valid_gaps).median()
        else:
            global_fallback = times.new_tensor(self.fallback_gap_width)

        for batch_index in range(batch_size):
            sample_fallback = sample_fallbacks[batch_index]
            if sample_fallback is None:
                sample_fallback = global_fallback

            for channel in range(channels):
                observation_times = times[
                    batch_index,
                    observed[batch_index, :, channel],
                ]
                gaps = self._positive_differences(observation_times, self.eps)
                gap_counts[batch_index, channel] = gaps.numel()

                if gaps.numel() == 0:
                    width = sample_fallback
                    used_fallback[batch_index, channel] = True
                else:
                    quantile_values = gaps.float()
                    q1 = torch.quantile(quantile_values, 0.25)
                    q3 = torch.quantile(quantile_values, 0.75)
                    iqr = q3 - q1
                    fd_width = 2.0 * iqr / gaps.numel() ** (1.0 / 3.0)

                    if not torch.isfinite(fd_width) or fd_width <= self.eps:
                        # Constant/small gap samples have zero IQR. Their median
                        # is a meaningful positive observation timescale.
                        width = gaps.median()
                        used_fallback[batch_index, channel] = True
                    else:
                        width = fd_width.to(dtype=times.dtype)

                widths[batch_index, channel] = width

        return self._bound_width(widths), gap_counts, used_fallback

    def _broadcast_gap_width(
        self,
        gap_width: Tensor | float,
        batch_size: int,
        channels: int,
        reference: Tensor,
    ) -> Tensor:
        width = torch.as_tensor(
            gap_width,
            device=reference.device,
            dtype=reference.dtype,
        )

        if width.numel() == 1:
            width = width.reshape(1, 1).expand(batch_size, channels)
        elif width.ndim == 1 and width.shape[0] == channels:
            width = width.unsqueeze(0).expand(batch_size, channels)
        elif width.shape == (batch_size, channels):
            pass
        else:
            raise ValueError(
                "gap_width must be scalar, [C], or [B, C]; "
                f"received {tuple(width.shape)} for B={batch_size}, C={channels}."
            )

        if not torch.isfinite(width).all() or (width <= 0).any():
            raise ValueError("Every gap width must be finite and positive.")
        return self._bound_width(width)

    @torch.no_grad()
    def forward(
        self,
        x_mark: Tensor,
        x_mask: Tensor,
        valid_time_mask: Tensor | None = None,
        gap_width: Tensor | float | None = None,
    ) -> dict[str, Tensor]:
        """Build missingness trajectories.

        Returns
        -------
        A dictionary containing:

        ``trajectory``:
            ``[B, L, C, 2]`` with the last axis ordered as
            ``[tau_gap, confidence]``.
        ``flat_trajectory``:
            ``[B, L, 2*C]`` with channel-wise interleaving
            ``[tau_0, q_0, tau_1, q_1, ...]``.
        ``time_gap``, ``tau_gap``, ``confidence``:
            Individual ``[B, L, C]`` components.
        ``gap_width``:
            Widths ``[B, C]`` used by the confidence calculation.
        ``valid_time_mask``:
            Conservative PyOmniTS row-valid mask ``[B, L]``.
        """
        times, observed, valid = self._validate_inputs(
            x_mark,
            x_mask,
            valid_time_mask,
        )
        batch_size, length, channels = observed.shape

        selected_width = gap_width
        if selected_width is None and self.fixed_gap_width is not None:
            selected_width = self.fixed_gap_width

        if selected_width is None:
            widths, gap_counts, used_fallback = self._estimate_gap_width(
                times,
                observed,
                valid,
            )
        else:
            widths = self._broadcast_gap_width(
                selected_width,
                batch_size,
                channels,
                times,
            )
            gap_counts = torch.zeros(
                batch_size,
                channels,
                device=times.device,
                dtype=torch.long,
            )
            used_fallback = torch.zeros_like(gap_counts, dtype=torch.bool)

        time_grid = times.unsqueeze(-1).expand(batch_size, length, channels)
        minus_infinity = torch.full_like(time_grid, float("-inf"))
        observed_times = torch.where(observed, time_grid, minus_infinity)
        last_observation_time = observed_times.cummax(dim=1).values
        has_observation = torch.isfinite(last_observation_time)

        infinity = torch.full_like(times, float("inf"))
        first_valid_time = torch.where(valid, times, infinity).amin(dim=1)
        first_valid_time = torch.where(
            torch.isfinite(first_valid_time),
            first_valid_time,
            torch.zeros_like(first_valid_time),
        )

        # Before a channel's first observation, delta is measured from the
        # sample's first valid event and confidence is explicitly zero.
        leading_gap = (times - first_valid_time.unsqueeze(1)).clamp_min(0.0)
        delta = torch.where(
            has_observation,
            (time_grid - last_observation_time).clamp_min(0.0),
            leading_gap.unsqueeze(-1).expand_as(time_grid),
        )

        valid_expanded = valid.unsqueeze(-1)
        delta = torch.where(valid_expanded, delta, torch.zeros_like(delta))
        tau_gap = torch.log1p(delta)

        confidence = torch.exp(
            -delta / (widths.unsqueeze(1) + self.eps)
        )
        confidence = torch.where(
            valid_expanded & has_observation,
            confidence,
            torch.zeros_like(confidence),
        )

        safe_last_observation_time = torch.where(
            has_observation & valid_expanded,
            last_observation_time,
            torch.zeros_like(last_observation_time),
        )
        trajectory = torch.stack((tau_gap, confidence), dim=-1)

        return {
            "trajectory": trajectory,
            "flat_trajectory": trajectory.flatten(start_dim=-2),
            "time_gap": delta,
            "tau_gap": tau_gap,
            "confidence": confidence,
            "gap_width": widths,
            "gap_count": gap_counts,
            "used_fallback": used_fallback,
            "has_observation": has_observation & valid_expanded,
            "last_observation_time": safe_last_observation_time,
            "valid_time_mask": valid,
        }

    @torch.no_grad()
    def from_batch(
        self,
        batch: Mapping[str, Any],
        valid_time_mask: Tensor | None = None,
        gap_width: Tensor | float | None = None,
    ) -> dict[str, Tensor]:
        """Convenience wrapper for a dictionary returned by PyOmniTS."""
        missing_keys = {"x_mark", "x_mask"}.difference(batch)
        if missing_keys:
            names = ", ".join(sorted(missing_keys))
            raise KeyError(f"PyOmniTS batch is missing required keys: {names}.")
        return self(
            batch["x_mark"],
            batch["x_mask"],
            valid_time_mask=valid_time_mask,
            gap_width=gap_width,
        )
 