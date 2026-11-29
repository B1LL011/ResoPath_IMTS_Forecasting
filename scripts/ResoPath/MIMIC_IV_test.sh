#!/usr/bin/env bash
# Evaluate existing MMSNCDE weights; do not source the training launcher.
#
# Usage (activate your PyOmniTS environment first):
#   bash scripts/ResoPath/MIMIC_IV_test.sh "/path/to/run/iter0"
#   CHECKPOINT_PATH="/path/to/run/iter0" bash scripts/ResoPath/MIMIC_IV_test.sh
#   DRY_RUN=1 bash scripts/ResoPath/MIMIC_IV_test.sh "/path/to/run/iter0"
#
# A supported weight-file path is also accepted and converted to its directory.
# Extra PyOmniTS arguments may follow the checkpoint, e.g. --batch_size 8.
# Model settings must match the checkpoint's configs.yaml; YAML is NOT loaded
# automatically by PyOmniTS. Defaults below match MIMIC_IV.sh and _run.sh.
# Results are written by PyOmniTS to <checkpoint directory>/eval_<timestamp>/.
set -euo pipefail

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    printf '%s\n' \
        'Usage: bash MIMIC_IV_test.sh CHECKPOINT_PATH [PyOmniTS arguments...]' \
        'Or set CHECKPOINT_PATH in the environment.' \
        'Point to one iterN directory containing pytorch_model.bin or model.safetensors.' \
        'Optional environment: USE_MULTI_GPU=0, BATCH_SIZE=16, SEQ_LEN=2160, PRED_LEN=3,' \
        'DATASET_ROOT_PATH, N_VARIABLES, SAVE_ARRAYS=0, PYTHON_BIN=python, DRY_RUN=0.'
    exit 0
fi

# Set CHECKPOINT_PATH here if you prefer not to pass it at launch time.
CHECKPOINT_PATH=${CHECKPOINT_PATH:-}
if [[ $# -gt 0 && "$1" != --* ]]; then
    CHECKPOINT_PATH=$1
    shift
fi
if [[ -z "$CHECKPOINT_PATH" ]]; then
    printf '%s\n' 'Error: supply CHECKPOINT_PATH (the directory of existing weights).' >&2
    printf '%s\n' 'Example: bash scripts/ResoPath/MIMIC_IV_test.sh "/path/to/run/iter0"' >&2
    exit 2
fi

if [[ -f "$CHECKPOINT_PATH" ]]; then
    case "$(basename "$CHECKPOINT_PATH")" in
        pytorch_model.bin|model.safetensors|pytorch_model.bin.index.json|model.safetensors.index.json)
            CHECKPOINT_PATH=$(dirname "$CHECKPOINT_PATH")
            ;;
        *)
            printf '%s\n' 'Error: this PyOmniTS loader expects a checkpoint directory with standard weight filenames (e.g. pytorch_model.bin or model.safetensors).' >&2
            exit 2
            ;;
    esac
fi
if [[ ! -d "$CHECKPOINT_PATH" ]]; then
    printf 'Error: checkpoint directory does not exist: %s\n' "$CHECKPOINT_PATH" >&2
    exit 2
fi
# Resolve relative checkpoint paths against the caller's directory BEFORE cd.
checkpoint_dir=$(cd "$CHECKPOINT_PATH" && pwd)
if [[ ! -f "$checkpoint_dir/pytorch_model.bin" &&
      ! -f "$checkpoint_dir/model.safetensors" &&
      ! -f "$checkpoint_dir/pytorch_model.bin.index.json" &&
      ! -f "$checkpoint_dir/model.safetensors.index.json" ]]; then
    printf 'Error: no supported model checkpoint found in: %s\n' "$checkpoint_dir" >&2
    printf '%s\n' 'Use the iterN directory itself, not the parent run directory.' >&2
    exit 2
fi

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
project_root=$(cd "$script_dir/../.." && pwd)
cd "$project_root"
# Read the existing globals without modifying it; tolerate Windows CRLF files.
. <(sed 's/\r$//' "$script_dir/../globals.sh")
get_dataset_info MIMIC_IV ""
n_variables=${N_VARIABLES:-$n_variables}
if [[ ! "$n_variables" =~ ^[1-9][0-9]*$ ]]; then
    printf 'Error: N_VARIABLES must be a positive integer, got: %s\n' "$n_variables" >&2
    exit 2
fi

use_multi_gpu=${USE_MULTI_GPU:-0}
case "$use_multi_gpu" in
    0) launch_command=("${PYTHON_BIN:-python}") ;;
    1) launch_command=(accelerate launch) ;;
    *) printf '%s\n' 'Error: USE_MULTI_GPU must be 0 or 1.' >&2; exit 2 ;;
esac

command=(
    "${launch_command[@]}" main.py
    --model_name ResoPath
    --model_id ResoPath_legacy
    --mmsncde_architecture legacy
    --task_name short_term_forecast
    --use_multi_gpu "$use_multi_gpu"
    --dataset_root_path "${DATASET_ROOT_PATH:-$dataset_root_path}"
    --dataset_name MIMIC_IV
    --dataset_id MIMIC_IV
    --collate_fn collate_fn
    --features M
    --seq_len "${SEQ_LEN:-2160}"
    --label_len 0
    --pred_len "${PRED_LEN:-3}"
    --enc_in "$n_variables"
    --dec_in "$n_variables"
    --c_out "$n_variables"
    --loss MSE
    --mmsncde_levels 3
    --mmsncde_hidden_channels 128
    --mmsncde_vector_field_width 256
    --mmsncde_missingness_embedding_channels 64
    --mmsncde_missingness_encoder_width 128
    --mmsncde_film_width 128
    --mmsncde_readout_width 128
    --mmsncde_denoising_levels 2
    --mmsncde_denoising_channels 32
    --mmsncde_wavelet haar
    --mmsncde_wavelet_mode symmetric
    --mmsncde_solver midpoint
    --mmsncde_adjoint 0
    --mmsncde_atol 1e-3
    --mmsncde_rtol 1e-3
    --dropout 0.02
    --batch_size "${BATCH_SIZE:-16}"
    --save_arrays "${SAVE_ARRAYS:-0}"
    "$@"
    # Keep these last so overrides cannot accidentally start training or
    # evaluate random weights. An explicit checkpoint evaluates one iteration.
    --is_training 0
    --load_checkpoints_test 1
    --checkpoints_test "$checkpoint_dir"
    --itr 1
    --sweep 0
    --test_all 0
    --test_train_time 0
    --test_gpu_memory 0
)

printf 'Checkpoint: %s\n' "$checkpoint_dir"
printf 'Command: '
printf '%q ' "${command[@]}"
printf '\n'
if [[ "${DRY_RUN:-0}" == "1" ]]; then
    exit 0
fi
exec "${command[@]}"
