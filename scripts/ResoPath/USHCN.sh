#!/usr/bin/env bash
DATASET_NAME=USHCN
COLLATE_FN=collate_fn
TASK_NAME=short_term_forecast
SEQ_LEN=150
PRED_LENS="3"
BATCH_SIZE=16
. "$(dirname "${BASH_SOURCE[0]}")/_run.sh"
