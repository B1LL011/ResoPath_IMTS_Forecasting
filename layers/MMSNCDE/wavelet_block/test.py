import torch

from wavDecBlock import WaveDecomposer

import matplotlib.pyplot as plt


def plot_wavelet_result(result, x, sample_idx=0, channel_idx=0):
    def as_numpy(tensor):
        return tensor.detach().float().cpu().numpy()

    original = as_numpy(x[sample_idx, channel_idx])
    reconstructed = as_numpy(
        result["output"][sample_idx, channel_idx]
    )

    # 1. Original and reconstructed time-domain signals
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(14, 6),
        sharex=True,
        constrained_layout=True,
    )

    axes[0].plot(original, color="black", linewidth=1)
    axes[0].set_title("Original input signal")
    axes[0].set_ylabel("Amplitude")
    axes[0].grid(alpha=0.25)

    axes[1].plot(
        original,
        color="gray",
        linewidth=1,
        alpha=0.5,
        label="Original",
    )
    axes[1].plot(
        reconstructed,
        color="tab:blue",
        linewidth=1,
        label="After thresholding and iDWT",
    )
    axes[1].set_title("Original versus reconstructed signal")
    axes[1].set_xlabel("Time index")
    axes[1].set_ylabel("Amplitude")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    plt.show()

    high_before = result["high_frequencies"]
    high_after = result["thresholded_high_frequencies"]
    thresholds = result["thresholds"]
    gates = result["gates"]

    number_of_levels = len(high_before)

    # 2. High-frequency coefficients at every decomposition level
    fig, axes = plt.subplots(
        number_of_levels,
        3,
        figsize=(16, 3.5 * number_of_levels),
        squeeze=False,
        constrained_layout=True,
    )

    for level in range(number_of_levels):
        before = as_numpy(
            high_before[level][sample_idx, channel_idx]
        )
        after = as_numpy(
            high_after[level][sample_idx, channel_idx]
        )
        threshold = as_numpy(
            thresholds[level][sample_idx, channel_idx]
        )
        gate = as_numpy(
            gates[level][sample_idx, channel_idx]
        )

        coefficient_index = range(len(before))

        # Use identical vertical ranges for a fair visual comparison.
        limit = max(abs(before).max(), abs(after).max(), 1e-6) * 1.1

        axes[level, 0].plot(
            coefficient_index,
            before,
            color="tab:red",
            linewidth=1,
            label="Before",
        )
        axes[level, 0].plot(
            coefficient_index,
            after,
            color="tab:blue",
            linewidth=1,
            label="After",
        )
        axes[level, 0].set_ylim(-limit, limit)
        axes[level, 0].set_title(
            f"Level {level + 1}: high-frequency coefficients"
        )
        axes[level, 0].set_ylabel("Coefficient value")
        axes[level, 0].legend()
        axes[level, 0].grid(alpha=0.25)

        axes[level, 1].plot(
            coefficient_index,
            abs(before),
            color="black",
            linewidth=1,
            label="Original magnitude",
        )
        axes[level, 1].plot(
            coefficient_index,
            threshold,
            color="tab:orange",
            linewidth=1,
            label="Learned threshold",
        )
        axes[level, 1].set_title(
            f"Level {level + 1}: magnitude and threshold"
        )
        axes[level, 1].set_ylabel("Magnitude")
        axes[level, 1].legend()
        axes[level, 1].grid(alpha=0.25)

        axes[level, 2].plot(
            coefficient_index,
            gate,
            color="tab:green",
            linewidth=1,
        )
        axes[level, 2].set_ylim(-0.05, 1.05)
        axes[level, 2].set_title(
            f"Level {level + 1}: thresholding gate"
        )
        axes[level, 2].set_ylabel("Gate value")
        axes[level, 2].grid(alpha=0.25)

        for column in range(3):
            axes[level, column].set_xlabel("Coefficient index")

    plt.show()
#===============================================================
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = WaveDecomposer(
    input_shape=(16, 1024),
    wavelet="haar",
    J=3,
    init_threshold=1.5,
    hidden_channels=32,
).to(device)

x = torch.randn(8, 16, 1024, device=device)
result = model(x, return_details=True)




plot_wavelet_result(
    result=result,
    x=x,
    sample_idx=0,
    channel_idx=0,
)

