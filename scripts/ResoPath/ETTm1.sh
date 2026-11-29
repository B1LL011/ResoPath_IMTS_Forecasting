#!/usr/bin/env bash
DATASET_NAME=ETTm1
TASK_NAME=long_term_forecast
FREQ=t
SEQ_LEN=96
LABEL_LEN=48
PRED_LENS="96 192 336 720"
BATCH_SIZE=32
. "$(dirname "${BASH_SOURCE[0]}")/_run.sh"
