#!/usr/bin/env bash
DATASET_NAME=Traffic
DATASET_FILE_NAME=traffic.csv
TASK_NAME=long_term_forecast
SEQ_LEN=96
LABEL_LEN=48
PRED_LENS="96 192 336 720"
BATCH_SIZE=8
. "$(dirname "${BASH_SOURCE[0]}")/_run.sh"
