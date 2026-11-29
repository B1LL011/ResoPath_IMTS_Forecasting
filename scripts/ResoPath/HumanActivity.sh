#!/usr/bin/env bash
DATASET_NAME=HumanActivity
COLLATE_FN=collate_fn
TASK_NAME=short_term_forecast
SEQ_LEN=3000
PRED_LENS="300"
BATCH_SIZE=16
. "$(dirname "${BASH_SOURCE[0]}")/_run.sh"
