#!/usr/bin/env bash
set -euo pipefail

use_multi_gpu=${USE_MULTI_GPU:-0}
if [ "$use_multi_gpu" -eq 0 ]; then
    launch_command=(python)
else
    launch_command=(accelerate launch)
fi

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$script_dir/../globals.sh"

: "${DATASET_NAME:?DATASET_NAME must be set by the dataset script}"
: "${SEQ_LEN:?SEQ_LEN must be set by the dataset script}"
: "${PRED_LENS:?PRED_LENS must be set by the dataset script}"

DATASET_SUBSET_NAME=${DATASET_SUBSET_NAME:-}
DATASET_ID=${DATASET_ID:-$DATASET_NAME}
TASK_NAME=${TASK_NAME:-short_term_forecast}
COLLATE_FN=${COLLATE_FN:-}
DATASET_FILE_NAME=${DATASET_FILE_NAME:-}
FREQ=${FREQ:-}
BATCH_SIZE=${BATCH_SIZE:-32}
LABEL_LEN=${LABEL_LEN:-0}

if [ "$TASK_NAME" = short_term_forecast ]; then
    default_architecture=revised
else
    default_architecture=legacy
fi
architecture=${RESOPATH_ARCHITECTURE:-${MMSNCDE_ARCHITECTURE:-$default_architecture}}
if [ "$architecture" = revised ]; then
    model_id=ResoPath_revised
    denoising_levels=3
    loss=ResoPathMSE
else
    model_id=ResoPath_legacy
    denoising_levels=2
    loss=MSE
fi

get_dataset_info "$DATASET_NAME" "$DATASET_SUBSET_NAME"

for pred_len in $PRED_LENS; do
    command=(
        "${launch_command[@]}" main.py
        --is_training 1
        --model_name ResoPath
        --model_id "$model_id"
        --task_name "$TASK_NAME"
        --use_multi_gpu "$use_multi_gpu"
        --dataset_root_path "$dataset_root_path"
        --dataset_name "$DATASET_NAME"
        --dataset_id "$DATASET_ID"
        --features M
        --seq_len "$SEQ_LEN"
        --label_len "$LABEL_LEN"
        --pred_len "$pred_len"
        --enc_in "$n_variables"
        --dec_in "$n_variables"
        --c_out "$n_variables"
        --loss "$loss"
        --mmsncde_architecture "$architecture"
        --mmsncde_levels 3
        --mmsncde_hidden_channels 128
        --mmsncde_vector_field_width 256
        --mmsncde_missingness_embedding_channels 64
        --mmsncde_missingness_encoder_width 128
        --mmsncde_film_width 128
        --mmsncde_readout_width 128
        --mmsncde_denoising_levels "$denoising_levels"
        --mmsncde_denoising_channels 32
        --mmsncde_wavelet haar
        --mmsncde_wavelet_mode symmetric
        --mmsncde_solver midpoint
        --mmsncde_adjoint 0
        --mmsncde_atol 1e-3
        --mmsncde_rtol 1e-3
        --dropout 0.02
        --train_epochs 300
        --patience 10
        --val_interval 1
        --itr 5
        --batch_size "$BATCH_SIZE"
        --learning_rate 1e-3
    )

    if [ -n "$COLLATE_FN" ]; then
        command+=(--collate_fn "$COLLATE_FN")
    fi
    if [ -n "$DATASET_FILE_NAME" ]; then
        command+=(--dataset_file_name "$DATASET_FILE_NAME")
    fi
    if [ -n "$FREQ" ]; then
        command+=(--freq "$FREQ")
    fi

    "${command[@]}"
done
