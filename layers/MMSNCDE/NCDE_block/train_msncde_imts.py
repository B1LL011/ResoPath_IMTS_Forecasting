"""Train the baseline MSNCDE on the same synthetic IMTS forecasting task.

This script deliberately reuses ``SyntheticIMTSGenerator`` and
``causal_forward_fill`` from ``train_mmsncde_imts.py`` so that MSNCDE and
MMSNCDE see the same data distribution, missingness patterns, targets, and
train/validation split seeds.

Example:

    python train_msncde_imts.py --epochs 30 --device auto
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import random

import torch
from torch import Tensor, nn

from MSNCDE import MSNCDE
from train_mmsncde_imts import SyntheticIMTSGenerator, causal_forward_fill


@dataclass(frozen=True)
class MSNCDETrainingConfig:
    epochs: int = 30
    steps_per_epoch: int = 20
    validation_steps: int = 5
    batch_size: int = 32
    time_steps: int = 32
    channels: int = 8
    hidden_channels: int = 32
    levels: int = 3
    vector_field_width: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    gradient_clip: float = 1.0
    forecast_horizon: float = 0.15
    seed: int = 2026
    adjoint: bool = False
    device: str = "auto"
    checkpoint: str = "msncde_imts_best.pt"
    save_checkpoint: bool = True


def prepare_msncde_inputs(batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
    """Create finite ``[B, C, T]`` controls and future-value targets."""
    filled = causal_forward_fill(batch["x"], batch["x_mask"])
    return filled.transpose(1, 2), batch["target"]


def train_msncde_one_epoch(
    model: MSNCDE,
    generator: SyntheticIMTSGenerator,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    steps: int,
    gradient_clip: float,
) -> float:
    model.train()
    total_loss = 0.0
    for _ in range(steps):
        batch, times = generator.next_batch()
        controls, target = prepare_msncde_inputs(batch)

        optimizer.zero_grad(set_to_none=True)
        # Returning the sequence makes RK4 step across every irregular interval.
        prediction = model(
            times,
            controls,
            return_sequence=True,
        )[..., -1]
        loss = criterion(prediction, target)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        optimizer.step()
        total_loss += loss.detach().item()
    return total_loss / steps


@torch.no_grad()
def evaluate_msncde(
    model: MSNCDE,
    generator: SyntheticIMTSGenerator,
    criterion: nn.Module,
    steps: int,
) -> float:
    model.eval()
    total_loss = 0.0
    for _ in range(steps):
        batch, times = generator.next_batch()
        controls, target = prepare_msncde_inputs(batch)
        prediction = model(
            times,
            controls,
            return_sequence=True,
        )[..., -1]
        total_loss += criterion(prediction, target).item()
    return total_loss / steps


def resolve_msncde_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    return device


def save_msncde_checkpoint(
    path: Path,
    model: MSNCDE,
    optimizer: torch.optim.Optimizer,
    config: MSNCDETrainingConfig,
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
            "config": asdict(config),
        },
        path,
    )


def run_msncde_training(config: MSNCDETrainingConfig) -> MSNCDE:
    if min(config.epochs, config.steps_per_epoch, config.validation_steps) < 1:
        raise ValueError("Epoch and batch-count settings must be positive.")
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = resolve_msncde_device(config.device)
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
    model = MSNCDE(
        input_channels=config.channels,
        hidden_channels=config.hidden_channels,
        output_channels=config.channels,
        levels=config.levels,
        vector_field_width=config.vector_field_width,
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

    for epoch in range(1, config.epochs + 1):
        train_loss = train_msncde_one_epoch(
            model,
            train_generator,
            optimizer,
            criterion,
            config.steps_per_epoch,
            config.gradient_clip,
        )
        # The fixed seed gives the same validation set used by MMSNCDE training.
        validation_generator = SyntheticIMTSGenerator(
            config.batch_size,
            config.time_steps,
            config.channels,
            config.forecast_horizon,
            seed=config.seed + 10_000,
            device=device,
        )
        validation_loss = evaluate_msncde(
            model,
            validation_generator,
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
                save_msncde_checkpoint(
                    checkpoint_path,
                    model,
                    optimizer,
                    config,
                    epoch,
                    validation_loss,
                )

    if config.save_checkpoint:
        print(f"Best checkpoint: {checkpoint_path}")
    print(f"Best validation MSE: {best_validation_loss:.6f}")
    return model


def parse_msncde_args() -> MSNCDETrainingConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--steps-per-epoch", type=int, default=20)
    parser.add_argument("--validation-steps", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--time-steps", type=int, default=32)
    parser.add_argument("--channels", type=int, default=8)
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--levels", type=int, default=3)
    parser.add_argument("--vector-field-width", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--forecast-horizon", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--checkpoint", type=str, default="msncde_imts_best.pt")
    parser.add_argument("--adjoint", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--save-checkpoint",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    arguments = parser.parse_args()
    return MSNCDETrainingConfig(
        epochs=arguments.epochs,
        steps_per_epoch=arguments.steps_per_epoch,
        validation_steps=arguments.validation_steps,
        batch_size=arguments.batch_size,
        time_steps=arguments.time_steps,
        channels=arguments.channels,
        hidden_channels=arguments.hidden_channels,
        levels=arguments.levels,
        vector_field_width=arguments.vector_field_width,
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
    run_msncde_training(parse_msncde_args())
