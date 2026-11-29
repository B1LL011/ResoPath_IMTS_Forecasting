"""Train MMSNCDE on a synthetic irregular multivariate forecasting task.

The data generator emits PyOmniTS-style IMTS batches with ``x``, ``x_mark``,
and ``x_mask``. Missingness-aware trajectories are built before the model, and
the finite wavelet input is produced by causal forward filling.

Example:

    python train_mmsncde_imts.py --epochs 30 --device auto
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import random
import sys
from typing import Iterator

import torch
from torch import Tensor, nn


THIS_DIR = Path(__file__).resolve().parent
MISSINGNESS_DIR = THIS_DIR.parent / "MissingnessAware"
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if str(MISSINGNESS_DIR) not in sys.path:
    sys.path.insert(0, str(MISSINGNESS_DIR))

from Missingness_Aware import MissingnessAwareInformation
from MMS_NCDE import MMSNCDE


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 30
    steps_per_epoch: int = 20
    validation_steps: int = 5
    calibration_batches: int = 8
    batch_size: int = 32
    time_steps: int = 32
    channels: int = 8
    hidden_channels: int = 32
    levels: int = 3
    vector_field_width: int = 64
    missingness_embedding_channels: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    gradient_clip: float = 1.0
    forecast_horizon: float = 0.15
    seed: int = 2026
    adjoint: bool = False
    device: str = "auto"
    checkpoint: str = "mms_ncde_imts_best.pt"
    save_checkpoint: bool = True


class SyntheticIMTSGenerator:
    """Generate PyOmniTS-style batches for next-time forecasting.

    Each batch has a shared, strictly increasing irregular context grid, as
    required by the current batched spline implementation. Observation masks
    remain independent across samples and channels.
    """

    def __init__(
        self,
        batch_size: int,
        time_steps: int,
        channels: int,
        forecast_horizon: float,
        *,
        seed: int,
        device: torch.device,
    ) -> None:
        if min(batch_size, channels) < 1 or time_steps < 3:
            raise ValueError("batch_size/channels must be positive and time_steps >= 3.")
        if forecast_horizon <= 0:
            raise ValueError("forecast_horizon must be positive.")
        self.batch_size = batch_size
        self.time_steps = time_steps
        self.channels = channels
        self.forecast_horizon = forecast_horizon
        self.device = device
        self.generator = torch.Generator(device=device).manual_seed(seed)

    def _latent_signal(
        self,
        times: Tensor,
        offsets: Tensor,
        slopes: Tensor,
        amplitudes: Tensor,
        frequencies: Tensor,
        phases: Tensor,
    ) -> Tensor:
        time_grid = times.reshape(1, -1, 1)
        periodic = amplitudes * torch.sin(
            2.0 * math.pi * frequencies * time_grid + phases
        )
        secondary = 0.25 * torch.cos(
            math.pi * (frequencies + 0.5) * time_grid + 0.5 * phases
        )
        return offsets + slopes * time_grid + periodic + secondary

    def next_batch(self) -> tuple[dict[str, Tensor], Tensor]:
        increments = 0.02 + 0.18 * torch.rand(
            self.time_steps - 1,
            generator=self.generator,
            device=self.device,
        )
        times = torch.cat((increments.new_zeros(1), increments.cumsum(dim=0)))
        times = times / times[-1]

        parameter_shape = (self.batch_size, 1, self.channels)
        offsets = 0.5 * torch.randn(
            parameter_shape,
            generator=self.generator,
            device=self.device,
        )
        slopes = 0.8 * torch.rand(
            parameter_shape,
            generator=self.generator,
            device=self.device,
        ) - 0.4
        amplitudes = 0.7 + 0.6 * torch.rand(
            parameter_shape,
            generator=self.generator,
            device=self.device,
        )
        frequencies = 0.6 + 1.8 * torch.rand(
            parameter_shape,
            generator=self.generator,
            device=self.device,
        )
        phases = 2.0 * math.pi * torch.rand(
            parameter_shape,
            generator=self.generator,
            device=self.device,
        )

        complete = self._latent_signal(
            times,
            offsets,
            slopes,
            amplitudes,
            frequencies,
            phases,
        )
        complete = complete + 0.02 * torch.randn(
            complete.shape,
            generator=self.generator,
            device=self.device,
        )
        target_time = times[-1:] + self.forecast_horizon
        target = self._latent_signal(
            target_time,
            offsets,
            slopes,
            amplitudes,
            frequencies,
            phases,
        ).squeeze(1)

        missing_probabilities = torch.linspace(
            0.15,
            0.60,
            self.channels,
            device=self.device,
        ).reshape(1, 1, self.channels)
        mask = (
            torch.rand(
                complete.shape,
                generator=self.generator,
                device=self.device,
            )
            > missing_probabilities
        )
        mask[:, 0, :] = True
        observed = torch.where(mask, complete, torch.zeros_like(complete))

        batch = {
            "x": observed,
            "x_mark": times.reshape(1, -1, 1).expand(self.batch_size, -1, -1),
            "x_mask": mask.to(dtype=complete.dtype),
            "valid_time_mask": torch.ones(
                self.batch_size,
                self.time_steps,
                device=self.device,
                dtype=torch.bool,
            ),
            "target": target,
        }
        return batch, times

    def __iter__(self) -> Iterator[tuple[dict[str, Tensor], Tensor]]:
        while True:
            yield self.next_batch()


def causal_forward_fill(values: Tensor, mask: Tensor) -> Tensor:
    """Replace missing entries with each channel's latest observed value."""
    if values.ndim != 3 or values.shape != mask.shape:
        raise ValueError("values and mask must have shape [B, T, C].")
    observed = mask.to(dtype=torch.bool)
    last_value = torch.zeros_like(values[:, 0])
    output = []
    for step in range(values.size(1)):
        last_value = torch.where(observed[:, step], values[:, step], last_value)
        output.append(last_value)
    return torch.stack(output, dim=1)


@torch.no_grad()
def calibrate_gap_widths(
    madf_builder: MissingnessAwareInformation,
    generator: SyntheticIMTSGenerator,
    number_of_batches: int,
) -> Tensor:
    """Estimate one robust per-channel gap width from training batches."""
    if number_of_batches < 1:
        raise ValueError("number_of_batches must be positive.")
    widths = []
    for _ in range(number_of_batches):
        batch, _ = generator.next_batch()
        result = madf_builder.from_batch(
            batch,
            valid_time_mask=batch["valid_time_mask"],
        )
        widths.append(result["gap_width"])
    per_channel_width = torch.cat(widths, dim=0).median(dim=0).values
    madf_builder.set_gap_width(per_channel_width)
    return per_channel_width


def prepare_model_inputs(
    batch: dict[str, Tensor],
    madf_builder: MissingnessAwareInformation,
) -> tuple[Tensor, dict[str, Tensor], Tensor]:
    """Construct finite controls, external MaDFs, and forecasting targets."""
    madf = madf_builder.from_batch(
        batch,
        valid_time_mask=batch["valid_time_mask"],
    )
    filled = causal_forward_fill(batch["x"], batch["x_mask"])
    controls = filled.transpose(1, 2)
    return controls, madf, batch["target"]


def train_one_epoch(
    model: MMSNCDE,
    generator: SyntheticIMTSGenerator,
    madf_builder: MissingnessAwareInformation,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    steps: int,
    gradient_clip: float,
) -> float:
    model.train()
    total_loss = 0.0
    for _ in range(steps):
        batch, times = generator.next_batch()
        controls, madf, target = prepare_model_inputs(batch, madf_builder)

        optimizer.zero_grad(set_to_none=True)
        # Sequence output makes fixed-step RK4 advance over every data interval.
        prediction = model(
            times,
            controls,
            madf,
            return_sequence=True,
        )[..., -1]
        loss = criterion(prediction, target)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        optimizer.step()
        total_loss += loss.detach().item()
    return total_loss / steps


@torch.no_grad()
def evaluate(
    model: MMSNCDE,
    generator: SyntheticIMTSGenerator,
    madf_builder: MissingnessAwareInformation,
    criterion: nn.Module,
    steps: int,
) -> float:
    model.eval()
    total_loss = 0.0
    for _ in range(steps):
        batch, times = generator.next_batch()
        controls, madf, target = prepare_model_inputs(batch, madf_builder)
        prediction = model(
            times,
            controls,
            madf,
            return_sequence=True,
        )[..., -1]
        total_loss += criterion(prediction, target).item()
    return total_loss / steps


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    return device


def save_training_checkpoint(
    path: Path,
    model: MMSNCDE,
    optimizer: torch.optim.Optimizer,
    config: TrainingConfig,
    gap_width: Tensor,
    epoch: int,
    validation_loss: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "validation_loss": validation_loss,
            "gap_width": gap_width.detach().cpu(),
            "config": asdict(config),
        },
        path,
    )


def run_training(config: TrainingConfig) -> MMSNCDE:
    if min(
        config.epochs,
        config.steps_per_epoch,
        config.validation_steps,
        config.calibration_batches,
    ) < 1:
        raise ValueError("Epoch and batch-count settings must be positive.")
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = resolve_device(config.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)

    train_generator = SyntheticIMTSGenerator(
        config.batch_size,
        config.time_steps,
        config.channels,
        config.forecast_horizon,
        seed=config.seed + 1,
        device=device,
    )
    calibration_generator = SyntheticIMTSGenerator(
        config.batch_size,
        config.time_steps,
        config.channels,
        config.forecast_horizon,
        seed=config.seed + 2,
        device=device,
    )
    madf_builder = MissingnessAwareInformation(eps=1e-6).to(device)
    gap_width = calibrate_gap_widths(
        madf_builder,
        calibration_generator,
        config.calibration_batches,
    )

    model = MMSNCDE(
        input_channels=config.channels,
        hidden_channels=config.hidden_channels,
        output_channels=config.channels,
        levels=config.levels,
        vector_field_width=config.vector_field_width,
        missingness_embedding_channels=config.missingness_embedding_channels,
        adjoint=config.adjoint,
        solver="rk4",
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    criterion = nn.MSELoss()
    best_validation_loss = math.inf
    checkpoint_path = Path(config.checkpoint).expanduser().resolve()

    print(f"Device: {device}")
    print(f"Parameters: {sum(parameter.numel() for parameter in model.parameters()):,}")
    print(f"Fixed MaDF gap widths: {gap_width.detach().cpu().tolist()}")

    for epoch in range(1, config.epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_generator,
            madf_builder,
            optimizer,
            criterion,
            config.steps_per_epoch,
            config.gradient_clip,
        )
        # Resetting this generator gives a comparable validation set each epoch.
        validation_generator = SyntheticIMTSGenerator(
            config.batch_size,
            config.time_steps,
            config.channels,
            config.forecast_horizon,
            seed=config.seed + 10_000,
            device=device,
        )
        validation_loss = evaluate(
            model,
            validation_generator,
            madf_builder,
            criterion,
            config.validation_steps,
        )
        print(
            f"Epoch {epoch:03d}/{config.epochs:03d} | "
            f"train MSE {train_loss:.6f} | val MSE {validation_loss:.6f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            if config.save_checkpoint:
                save_training_checkpoint(
                    checkpoint_path,
                    model,
                    optimizer,
                    config,
                    gap_width,
                    epoch,
                    validation_loss,
                )

    if config.save_checkpoint:
        print(f"Best checkpoint: {checkpoint_path}")
    print(f"Best validation MSE: {best_validation_loss:.6f}")
    return model


def parse_args() -> TrainingConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--steps-per-epoch", type=int, default=20)
    parser.add_argument("--validation-steps", type=int, default=5)
    parser.add_argument("--calibration-batches", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--time-steps", type=int, default=32)
    parser.add_argument("--channels", type=int, default=8)
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--levels", type=int, default=3)
    parser.add_argument("--vector-field-width", type=int, default=64)
    parser.add_argument("--missingness-embedding-channels", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--forecast-horizon", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--checkpoint", type=str, default="mms_ncde_imts_best.pt")
    parser.add_argument("--adjoint", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--save-checkpoint",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    arguments = parser.parse_args()
    return TrainingConfig(
        epochs=arguments.epochs,
        steps_per_epoch=arguments.steps_per_epoch,
        validation_steps=arguments.validation_steps,
        calibration_batches=arguments.calibration_batches,
        batch_size=arguments.batch_size,
        time_steps=arguments.time_steps,
        channels=arguments.channels,
        hidden_channels=arguments.hidden_channels,
        levels=arguments.levels,
        vector_field_width=arguments.vector_field_width,
        missingness_embedding_channels=arguments.missingness_embedding_channels,
        learning_rate=arguments.learning_rate,
        weight_decay=arguments.weight_decay,
        gradient_clip=arguments.gradient_clip,
        forecast_horizon=arguments.forecast_horizon,
        seed=arguments.seed,
        adjoint=arguments.adjoint,
        device=arguments.device,
        checkpoint=arguments.checkpoint,
        save_checkpoint=arguments.save_checkpoint,
    )


if __name__ == "__main__":
    run_training(parse_args())
