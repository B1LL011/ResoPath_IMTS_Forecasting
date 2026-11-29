# ResoPath

**Continuous-time forecasting for irregular multivariate time series**

ResoPath takes irregular observations, their timestamps, and per-variable observation masks. It learns separate continuous paths for slow trends and fast changes, then forecasts at the future timestamps you request. The public model name is `ResoPath`.

[How it works](#how-it-works) · [Quick start](#quick-start) · [Checkpoint inference](#inference-from-a-checkpoint) · [Benchmarks](#benchmarks) · [Python inputs](#python-inputs)

## How it works

[![ResoPath architecture](assets/resopath-architecture.png)](assets/resopath-architecture.pdf)

## Quick start

Run the examples from the repository root in Bash. The example of USHCN workflow was tested with Python 3.12 and PyTorch 2.7.1 with CUDA 12.8.

### Install

Create an environment if you need one.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Install a PyTorch build compatible with your machine, then install the USHCN dependencies below. [PyTorch installation instructions](https://pytorch.org/get-started/locally/)

```bash
python -m pip install -r requirements.txt
```

The install includes `PyWavelets`, which Python imports as `pywt`. Install `wandb` for experiment tracking or `ptflops` for the optional FLOP profiler.

### Train on USHCN

```bash
bash scripts/ResoPath/USHCN.sh
```

The launcher trains with AdamW and averages masked MSE across forecast windows that have observed targets. It runs seeds 2027–2031 for up to 300 epochs each, with validation each epoch and early stopping after 10 epochs without improvement. It saves the best validation checkpoint and evaluates it on the test split. On the first run, the loader fetches the public USHCN benchmark CSV and caches it under `~/.tsdm/rawdata/USHCN_DeBrouwer2019/`.

<details>
<summary>Download USHCN when the raw GitHub host times out</summary>

This command uses the GitHub Contents API and checks the CSV before installing it in the dataset cache. [GitHub Contents API](https://docs.github.com/en/rest/repos/contents#get-repository-content)

```bash
cache="$HOME/.tsdm/rawdata/USHCN_DeBrouwer2019"
csv="$cache/small_chunked_sporadic.csv"
url='https://api.github.com/repos/edebrouwer/gru_ode_bayes/contents/gru_ode_bayes/datasets/Climate/small_chunked_sporadic.csv?ref=master'
sha='671eb8d121522e98891c84197742a6c9e9bb5015e42b328a93ebdf2cfd393ecf'

mkdir -p "$cache" &&
curl -fL --retry 3 --connect-timeout 15 --max-time 300 \
  -H 'Accept: application/vnd.github.raw+json' \
  -o "$csv.part" "$url" &&
printf '%s  %s\n' "$sha" "$csv.part" | sha256sum -c - &&
mv "$csv.part" "$csv"
```

</details>

### USHCN model arguments

Paste this argument array into your Bash session before running either command below. It uses the model dimensions and solver from the revised USHCN launcher.

```bash
ushcn_args=(
  --model_name ResoPath --model_id ResoPath_revised
  --dataset_name USHCN --dataset_id USHCN
  --task_name short_term_forecast --collate_fn collate_fn --features M
  --seq_len 150 --pred_len 3 --enc_in 5 --dec_in 5 --c_out 5
  --mmsncde_architecture revised --mmsncde_levels 3 --mmsncde_denoising_levels 3
  --mmsncde_hidden_channels 128 --mmsncde_vector_field_width 256
  --mmsncde_missingness_embedding_channels 64
  --mmsncde_missingness_encoder_width 128 --mmsncde_film_width 128
  --mmsncde_readout_width 128 --mmsncde_solver midpoint
  --batch_size 16 --num_workers 0 --itr 1
)
```

### One-epoch check

```bash
python main.py "${ushcn_args[@]}" --is_training 1 \
  --loss ResoPathMSE --learning_rate 0.001 --train_epochs 1 --patience 10
```

The checkpoint and run configuration are saved under `storage/results/USHCN/USHCN/ResoPath/ResoPath_revised/150_3/<run>/iter0/`.

### Inference from a checkpoint

Set `CKPT` to the directory containing `pytorch_model.bin`. The command loads the checkpoint and evaluates the USHCN test split.

```bash
CKPT="/path/to/iter0"
python main.py "${ushcn_args[@]}" --is_training 0 \
  --load_checkpoints_test 1 --checkpoints_test "$CKPT" --save_arrays 1
```

Results go to `$CKPT/eval_<timestamp>/`. The `metric.json` file reports observed-target MSE and MAE. The `output_pred.npy` file contains forecasts with shape `[samples, query_times, channels]`. Add `--use_gpu 0` to either direct command to use the CPU.

Use the training run's `configs.yaml` to match the dataset, model widths, wavelet depth, and grid size. Select `--mmsncde_architecture revised` for checkpoints from the continuous-rollout model and `--mmsncde_architecture legacy` for checkpoints from the original temporal-projection model. For a checkpoint saved before the public rename, point `CKPT` to its existing folder. The CLI also accepts `--model_name MMSNCDE` as an alias for `ResoPath`.

The `mmsncde_*` settings and the `layers/MMSNCDE/` package retain their names. Revised checkpoint loading checks all parameter keys and shapes, including the saved training-derived channel timescales.

## Configuration

The table describes the revised benchmark launcher. The explicit Python commands in this README set the same model dimensions and solver.


| Option                                     | Launcher value | Effect                                                                                                                                               |
| ------------------------------------------ | -------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--mmsncde_levels`                         | `3`            | Haar detail levels. The coarse band adds one NCDE branch.                                                                                            |
| `--mmsncde_hidden_channels`                | `128`          | Latent dimension of each historical branch and of the fused state.                                                                                   |
| `--mmsncde_vector_field_width`             | `256`          | Hidden width of each historical FiLM field.                                                                                                          |
| `--mmsncde_missingness_embedding_channels` | `64`           | Dimension of the shared gap and recency embedding.                                                                                                   |
| `--mmsncde_readout_width`                  | `128`          | Hidden width of the future drift in the revised model.                                                                                               |
| `--mmsncde_grid_size`                      | `0`            | Uses the configured input length. For irregular datasets this is the loader's padded history length. Set a grid size of at least two to override it. |
| `--mmsncde_solver`                         | `midpoint`     | Integration method. Other supported choices are`rk4` and adaptive `dopri5`.                                                                          |

The revised path uses direct differentiation through the solvers. `--mmsncde_denoising_levels` controls the separate denoising depth in the legacy model. In the revised model, all detail bands selected by `--mmsncde_levels` receive adaptive shrinkage.

## Python inputs

Use `from models.ResoPath import Model` to access the PyTorch adapter. For timestamp-driven forecasting, supply these tensors to an initialized model with loaded weights.


| Argument                       | Shape                   | Meaning                                                                      |
| ------------------------------ | ----------------------- | ---------------------------------------------------------------------------- |
| `x`                            | `[B, N, D]`             | Historical values for`D` channels.                                           |
| `x_mask`                       | `[B, N, D]`             | Boolean or binary observation mask. An observed zero has mask value 1.       |
| `x_mark`                       | `[B, N]` or `[B, N, 1]` | Historical timestamps.                                                       |
| `history_start`, `history_end` | `[B]` each              | Observation window boundaries in the same time coordinate as the timestamps. |
| `y_mark`                       | `[B, K]` or `[B, K, 1]` | Query timestamps at or after the end of the history window.                  |
| `x_time_valid`, `y_time_valid` | `[B, N]` and `[B, K]`   | Optional row masks for padded histories and queries.                         |

The revised model returns a dictionary containing `pred` with shape `[B, K, c_out]` in the supplied query order. For training or scoring, pass `y` and `y_mask` as the target values and per-channel target mask. The stock dataset collator supplies the timestamp boundaries and row masks during benchmark runs.

## Benchmarks


| Dataset        | Channels | Forecast setting                              | Launcher                                              |
| -------------- | -------: | --------------------------------------------- | ----------------------------------------------------- |
| USHCN          |        5 | 150 benchmark time units → next 3 timestamps | [USHCN.sh](scripts/ResoPath/USHCN.sh)                 |
| Human Activity |       12 | 3,000 ms → queries in the next 300 ms        | [HumanActivity.sh](scripts/ResoPath/HumanActivity.sh) |
| PhysioNet 2012 |       36 | 36 hours → next 3 timestamps                 | [P12.sh](scripts/ResoPath/P12.sh)                     |
| MIMIC-III      |       96 | 36 hours → next 3 timestamps                 | [MIMIC_III.sh](scripts/ResoPath/MIMIC_III.sh)         |
| MIMIC-IV       |      107 | 36 hours → next 3 timestamps                 | [MIMIC_IV.sh](scripts/ResoPath/MIMIC_IV.sh)           |

### Dataset preparation

- **USHCN** uses the public preprocessed CSV and the cache described in the quick start. Human Activity downloads its UCI recording, and PhysioNet 2012 downloads its three source archives.
- **MIMIC-III** reads `~/.tsdm/rawdata/MIMIC_III_DeBrouwer2019/complete_tensor.csv`. Prepare it from an authorized clinical export using the included preprocessing scripts. [MIMIC-III preprocessing](data/dependencies/MIMIC_III/preprocess/)
- **MIMIC-IV** reads `~/.tsdm/rawdata/MIMIC_IV_Bilos2021/full_dataset.csv`. The included preprocessing scripts expect the MIMIC-IV 3.0 directory layout. [MIMIC-IV preprocessing](data/dependencies/MIMIC_IV/preprocess/)

The retained ECL, ETTh1, ETTm1, ILI, Traffic, and Weather scripts run the legacy ResoPath architecture on regularly sampled data. The CSV paths below are relative to `storage/datasets/`.


| Dataset | Input file                     | Launcher                                  |
| ------- | ------------------------------ | ----------------------------------------- |
| ECL     | `electricity/electricity.csv`  | [ECL.sh](scripts/ResoPath/ECL.sh)         |
| ETTh1   | `ETT-small/ETTh1.csv`          | [ETTh1.sh](scripts/ResoPath/ETTh1.sh)     |
| ETTm1   | `ETT-small/ETTm1.csv`          | [ETTm1.sh](scripts/ResoPath/ETTm1.sh)     |
| ILI     | `illness/national_illness.csv` | [ILI.sh](scripts/ResoPath/ILI.sh)         |
| Traffic | `traffic/traffic.csv`          | [Traffic.sh](scripts/ResoPath/Traffic.sh) |
| Weather | `weather/weather.csv`          | [Weather.sh](scripts/ResoPath/Weather.sh) |

Set `RESOPATH_ARCHITECTURE=legacy` when launching an irregular benchmark with the original architecture. To evaluate existing legacy MIMIC weights, pass the checkpoint directory to the corresponding evaluation script. [MIMIC-III evaluation](scripts/ResoPath/MIMIC_III_test.sh) · [MIMIC-IV evaluation](scripts/ResoPath/MIMIC_IV_test.sh)


## Manuscript and acknowledgments

*ResoPath: Disentangling Multi-Scale Continuous Paths with Missingness-Aware NCDEs for Irregular Time Series Forecasting*

Submitted at ICLR 2027
