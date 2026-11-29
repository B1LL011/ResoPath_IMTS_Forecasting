#!/usr/bin/env bash
DATASET_NAME=ILI
DATASET_FILE_NAME=national_illness.csv
TASK_NAME=long_term_forecast
SEQ_LEN=36
LABEL_LEN=18
PRED_LENS="12 24 36 48"
BATCH_SIZE=32
. "$(dirname "${BASH_SOURCE[0]}")/_run.sh"
