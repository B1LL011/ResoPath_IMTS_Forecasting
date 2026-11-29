import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_wavelets import DWT1DForward, DWT1DInverse


class WaveDecomposer(nn.Module):
    """
    1D wavelet thresholding module.

    Input shape:
        (batch, channels, length)

    Each high-frequency coefficient has a separate base threshold.
    The threshold is dynamically adjusted using low-frequency context.
    An undecimated transform returns coarse and denoised detail bands.
    The legacy DWT and inverse DWT return a reconstructed signal.
    """

    def __init__(
        self,
        input_shape,
        wavelet="haar",
        mode="zero",
        J=1,
        init_threshold=0.1,
        hidden_channels=32,
        conditioning_strength=0.1,
        undecimated_transform=None,
    ):
        super().__init__()

        if len(input_shape) != 2:
            raise ValueError(">>> [] input_shape must be (channels, length).")
        if init_threshold <= 0:
            raise ValueError(">>> [] init_threshold must be positive.")

        self.channels, self.input_length = input_shape
        self.J = J
        self.conditioning_strength = conditioning_strength

        self.undecimated_transform = undecimated_transform
        if undecimated_transform is None:
            self.dwt = DWT1DForward(J=J, wave=wavelet, mode=mode)
            self.idwt = DWT1DInverse(wave=wavelet, mode=mode)
            with torch.no_grad():
                dummy = torch.zeros(1, self.channels, self.input_length)
                _, dummy_details = self.dwt(dummy)
            detail_lengths = [detail.size(-1) for detail in dummy_details]
        else:
            detail_lengths = [self.input_length] * J

        raw_initial = math.log(math.expm1(init_threshold))

        # Independent base threshold for every:
        # level, channel, and coefficient position.
        self.raw_base_thresholds = nn.ParameterList()

        # One threshold-prediction network per high-frequency level.
        self.threshold_predictors = nn.ModuleList()

        for coefficient_length in detail_lengths:
            base_threshold = nn.Parameter(
                torch.full(
                    (1, self.channels, coefficient_length),
                    raw_initial,
                )
            )
            self.raw_base_thresholds.append(base_threshold)

            predictor = nn.Sequential(
                nn.Conv1d(
                    2 * self.channels,
                    hidden_channels,
                    kernel_size=3,
                    padding=1,
                ),
                nn.GELU(),
                nn.Conv1d(
                    hidden_channels,
                    hidden_channels,
                    kernel_size=3,
                    padding=1,
                ),
                nn.GELU(),
                nn.Conv1d(
                    hidden_channels,
                    self.channels,
                    kernel_size=1,
                ),
            )

            # Start with zero dynamic correction. Initially, all
            # thresholds equal init_threshold.
            nn.init.zeros_(predictor[-1].weight)
            nn.init.zeros_(predictor[-1].bias)

            self.threshold_predictors.append(predictor)

    def predict_threshold(
        self,
        low_frequency,
        high_frequency,
        raw_base_threshold,
        predictor,
    ):
        # Resize the final low-frequency representation to match this
        # high-frequency level.
        low_context = F.interpolate(
            low_frequency.abs(),
            size=high_frequency.shape[-1],
            mode="linear",
            align_corners=False,
        )

        # Threshold learning considers both low- and high-frequency data.
        features = torch.cat(
            [high_frequency.abs(), low_context],
            dim=1,
        )

        threshold_correction = predictor(features)

        raw_base_threshold = raw_base_threshold.to(
            dtype=high_frequency.dtype
        )

        # Positive, sample-dependent threshold for every coefficient.
        threshold = F.softplus(
            raw_base_threshold
            + self.conditioning_strength * threshold_correction
        )

        return threshold

    @staticmethod
    def apply_soft_threshold(high_frequency, threshold):
        magnitude = high_frequency.abs()
        active = magnitude > threshold

        safe_magnitude = torch.where(
            active,
            magnitude,
            torch.ones_like(magnitude),
        )

        # Exact soft-thresholding gate:
        # gate = max(1 - threshold / |high_frequency|, 0)
        gate = 1.0 - threshold / safe_magnitude
        gate = gate.clamp(min=0.0, max=1.0)
        gate = torch.where(
            active,
            gate,
            torch.zeros_like(gate),
        )

        thresholded = high_frequency * gate

        return thresholded, gate

    def forward(self, x, return_details=False):
        if x.ndim != 3:
            raise ValueError(
                "Expected input shape (batch, channels, length)."
            )

        if x.shape[1:] != (self.channels, self.input_length):
            raise ValueError(
                "Expected non-batch input shape "
                f"{(self.channels, self.input_length)}, "
                f"but received {tuple(x.shape[1:])}."
            )

        if self.undecimated_transform is None:
            low_frequency, high_frequencies = self.dwt(x)
        else:
            bands = self.undecimated_transform(x)
            low_frequency = bands[:, -1]
            high_frequencies = bands[:, :-1].unbind(dim=1)

        thresholded_high_frequencies = []
        thresholds = []
        gates = []

        for high, raw_base, predictor in zip(
            high_frequencies,
            self.raw_base_thresholds,
            self.threshold_predictors,
        ):
            threshold = self.predict_threshold(
                low_frequency,
                high,
                raw_base,
                predictor,
            )

            high_thresholded, gate = self.apply_soft_threshold(
                high,
                threshold,
            )

            thresholds.append(threshold)
            gates.append(gate)
            thresholded_high_frequencies.append(high_thresholded)

        if self.undecimated_transform is None:
            output = self.idwt((low_frequency, thresholded_high_frequencies))
            output = output[..., :x.shape[-1]]
        else:
            output = torch.stack([low_frequency, *thresholded_high_frequencies], dim=1)

        if return_details:
            return {
                "output": output,
                "low_frequency": low_frequency,
                "high_frequencies": high_frequencies,
                "thresholded_high_frequencies":
                    thresholded_high_frequencies,
                "thresholds": thresholds,
                "gates": gates,
            }

        return output