"""Calibrate and evaluate the revised ResoPath observation-history paths."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor


def _sorted_observation_times(times: Tensor, observed: Tensor) -> Tensor:
    """Return sorted times for each sample and channel, with inf padding."""
    if times.ndim == 3 and times.size(-1) == 1:
        times = times.squeeze(-1)
    if observed.ndim != 3 or times.shape != observed.shape[:2]:
        raise ValueError("Expected times [B, N] or [B, N, 1] and observed [B, N, D].")

    valid = (observed > 0) & torch.isfinite(times).unsqueeze(-1)
    channel_times = times.unsqueeze(-1).masked_fill(~valid, torch.inf).transpose(1, 2)
    return channel_times.sort().values


def collect_observed_gaps(times: Tensor, observed: Tensor) -> list[Tensor]:
    """Collect positive consecutive observation gaps inside training histories."""
    times = times.to(torch.float64 if times.dtype == torch.float64 else torch.float32)
    gaps = _sorted_observation_times(times, observed).diff(dim=-1)
    positive = (gaps > 0) & torch.isfinite(gaps)
    return [gaps[:, c][positive[:, c]] for c in range(gaps.size(1))]


def estimate_gap_widths(
    channel_gaps: Sequence[Tensor],
    *,
    fallback: float = 1.0,
    minimum: float = 1e-6,
    maximum: float = 1.0,
) -> Tensor:
    """Estimate one bounded Freedman–Diaconis width from pooled gaps per channel."""
    if not all(math.isfinite(value) and value > 0 for value in (fallback, minimum, maximum)):
        raise ValueError("Fallback and gap width bounds must be finite and positive.")
    if minimum > maximum:
        raise ValueError("The minimum gap width exceeds the maximum.")
    if not channel_gaps:
        raise ValueError("Expected a gap tensor for each channel.")

    widths = []
    for gaps in channel_gaps:
        gaps = gaps.to(torch.float64 if gaps.dtype == torch.float64 else torch.float32)
        if gaps.numel() == 0:
            widths.append(gaps.new_tensor(fallback))
            continue
        q1, median, q3 = torch.quantile(gaps, gaps.new_tensor([0.25, 0.5, 0.75]))
        iqr = q3 - q1
        fd_width = 2 * iqr / gaps.numel() ** (1 / 3)
        widths.append(torch.where(iqr > 0, fd_width, median))
    return torch.stack(widths).clamp(min=minimum, max=maximum)


def missingness_descriptors(
    age: Tensor, seen: Tensor, widths: Tensor, eps: float
) -> tuple[Tensor, Tensor]:
    """Evaluate the exact log-gap and recency descriptors at an observation age."""
    normalized_age = age / (widths + eps)
    recency = torch.exp(-normalized_age) * seen
    return torch.cat((torch.log1p(normalized_age), recency), dim=-1), recency


class MissingnessPath:
    """Channelwise piecewise-linear paths evaluated on a shared solver axis.

    Each sample's solver interval [0, 1] maps to its physical history window.
    Auxiliary knots are evaluated on demand from their physical-time spacing.
    The two sides of an observation use separate interpolation intervals.
    """

    def __init__(
        self,
        times: Tensor,
        observed: Tensor,
        start: Tensor,
        end: Tensor,
        timescales: Tensor,
        eps: float,
    ) -> None:
        times = times.to(torch.float64 if times.dtype == torch.float64 else torch.float32)
        start = start.to(times)
        end = end.to(times)
        if start.shape != times.shape[:1] or end.shape != times.shape[:1]:
            raise ValueError("History window boundaries must have shape [B].")
        self.widths = timescales.to(times)
        if self.widths.shape != observed.shape[-1:]:
            raise ValueError("Expected one observation timescale per channel.")
        self.eps = eps
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("The missingness epsilon must be finite and positive.")
        self._duration = (end - start).unsqueeze(-1)
        if not (torch.isfinite(self._duration) & (self._duration >= 0)).all():
            raise ValueError("History windows must be finite and have end >= start.")
        if not (torch.isfinite(self.widths) & (self.widths > 0)).all():
            raise ValueError("Every observation timescale must be finite and positive.")

        sorted_times = _sorted_observation_times(times, observed)
        padding = sorted_times.new_full((*sorted_times.shape[:2], 1), torch.inf)
        sorted_times = torch.cat((sorted_times, padding), dim=-1)
        window_start = start[:, None, None]
        window_end = end[:, None, None]
        in_window = (sorted_times >= window_start) & (sorted_times <= window_end)
        last_time = sorted_times.masked_fill(~in_window, -torch.inf).amax(dim=-1)
        self.seen = torch.isfinite(last_time)
        self.terminal_age = end[:, None] - torch.where(self.seen, last_time, start[:, None])

        duration = self._duration.unsqueeze(-1)
        safe_duration = torch.where(duration > 0, duration, 1)
        normalized = (sorted_times - window_start) / safe_duration
        self._observation_times = normalized.masked_fill(~in_window, torch.inf).sort().values
        interior = (normalized > 0) & (normalized < 1) & in_window
        self.reset_times = torch.unique(normalized[interior], sorted=True)

    def evaluate(self, t: Tensor, left_limit: bool = False) -> tuple[Tensor, Tensor]:
        """Return `[gap, recency]` and the value-column gates at scalar solver time."""
        t = torch.as_tensor(t, dtype=self.widths.dtype, device=self.widths.device)
        descriptors, recency = self.evaluate_grid(t.reshape(1), left_limit=left_limit)
        return descriptors[0], recency[0]

    def evaluate_grid(self, t: Tensor, left_limit: bool = False) -> tuple[Tensor, Tensor]:
        """Evaluate a time grid, returning descriptors [M, B, 2D] and gates [M, B, D]."""
        observations = self._observation_times
        t = t.to(observations)
        if t.ndim != 1:
            raise ValueError("Expected normalized solver times with shape [M].")
        query = t.expand(*observations.shape[:2], t.numel()).contiguous()
        index = torch.searchsorted(observations, query, right=not left_limit)
        previous = observations.gather(-1, (index - 1).clamp_min(0)).permute(2, 0, 1)
        next_time = observations.gather(-1, index).permute(2, 0, 1)
        seen = index.permute(2, 0, 1) > 0
        previous = torch.where(seen, previous, 0)
        # A search past all observations uses the window end, not the last reset.
        next_time = torch.where(torch.isfinite(next_time), next_time, 1)

        age = ((t[:, None, None] - previous) * self._duration).clamp_min(0)
        interval = (next_time - previous) * self._duration
        lower = (torch.floor(age / self.widths) * self.widths).minimum(interval)
        upper = (lower + self.widths).minimum(interval)
        cell_length = upper - lower
        fraction = ((age - lower) / torch.where(cell_length > 0, cell_length, 1)).clamp(0, 1)
        left, _ = missingness_descriptors(lower, seen, self.widths, self.eps)
        right, _ = missingness_descriptors(upper, seen, self.widths, self.eps)
        descriptors = torch.lerp(left, right, torch.cat((fraction, fraction), dim=-1))
        return descriptors, descriptors[..., self.widths.numel() :]
