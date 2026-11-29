#!/usr/bin/env bash
DATASET_NAME=P12
COLLATE_FN=collate_fn
TASK_NAME=short_term_forecast
SEQ_LEN=36
PRED_LENS="3"
BATCH_SIZE=32
. "$(dirname "${BASH_SOURCE[0]}")/_run.sh"
