"""
Minimal few-epochs training example for MSNCDE.

The example learns to distinguish low-frequency from high-frequency noisy
multivariate signals. It is intended as an end-to-end training smoke test,
not as a benchmark.
"""

import math

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from MSNCDE import MSNCDE


def make_dataset(
    num_samples: int,
    channels: int,
    length: int,
    *,
    seed: int,
):
    """Create signals with class-dependent temporal scales."""
    generator = torch.Generator().manual_seed(seed)
    times = torch.linspace(0.0, 1.0, length)
    labels = torch.randint(0, 2, (num_samples,), generator=generator)
    phase = 2.0 * math.pi * torch.rand(num_samples, channels, 1, generator=generator)
    amplitude = 0.7 + 0.6 * torch.rand(
        num_samples, channels, 1, generator=generator
    )

    # Class 0 has slow dynamics; class 1 has faster dynamics.
    frequency = torch.where(labels == 0, 1.0, 4.0).view(num_samples, 1, 1)
    signals = amplitude * torch.sin(
        2.0 * math.pi * frequency * times.view(1, 1, length) + phase
    )

    # Add a second class-dependent component plus observation noise.
    channel_scale = torch.linspace(0.6, 1.2, channels).view(1, channels, 1)
    signals = signals + 0.25 * channel_scale * torch.cos(
        math.pi * frequency * times.view(1, 1, length)
    )
    signals = signals + 0.08 * torch.randn(
        num_samples, channels, length, generator=generator
    )
    return times, signals, labels.float()


def accuracy_from_logits(logits, labels):
    predictions = (torch.sigmoid(logits) >= 0.5).to(labels.dtype)
    return (predictions == labels).float().mean().item()


def main():
    torch.manual_seed(1234)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    input_channels = 3
    sequence_length = 24
    batch_size = 16
    epochs = 25

    times, train_x, train_y = make_dataset(
        num_samples=96,
        channels=input_channels,
        length=sequence_length,
        seed=1,
    )
    _, test_x, test_y = make_dataset(
        num_samples=32,
        channels=input_channels,
        length=sequence_length,
        seed=2,
    )
    train_loader = DataLoader(
        TensorDataset(train_x, train_y),
        batch_size=batch_size,
        shuffle=True,
    )

    model = MSNCDE(
        input_channels=input_channels,
        hidden_channels=12,
        output_channels=1,
        levels=4,                 # D1, D2, and A2: three NCDE trajectories
        vector_field_width=32,
        readout_width=16,
        adjoint=True,
        solver="rk4",
        atol=1e-3,
        rtol=1e-3,
    ).to(device)
    times = times.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    criterion = nn.BCEWithLogitsLoss()

    print(f"Training on {device} for {epochs} epochs")
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        correct = 0
        example_count = 0

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(times, x_batch).squeeze(-1)
            loss = criterion(logits, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            batch_count = y_batch.numel()
            loss_sum += loss.item() * batch_count
            correct += (
                (torch.sigmoid(logits) >= 0.5) == y_batch.bool()
            ).sum().item()
            example_count += batch_count

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"loss={loss_sum / example_count:.4f} | "
            f"accuracy={correct / example_count:.3f}"
        )

    model.eval()
    with torch.no_grad():
        test_logits = model(times, test_x.to(device)).squeeze(-1)
        test_loss = criterion(test_logits, test_y.to(device)).item()
        test_accuracy = accuracy_from_logits(test_logits.cpu(), test_y)

    print(f"Test loss={test_loss:.4f} | test accuracy={test_accuracy:.3f}")
    print("Learned scale alpha:", model.scale_fusion.alpha.detach().cpu().tolist())
    print("Learned fusion beta:", model.scale_fusion.beta.detach().cpu().item())


if __name__ == "__main__":
    main()
