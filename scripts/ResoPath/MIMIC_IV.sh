#!/usr/bin/env bash
DATASET_NAME=MIMIC_IV
COLLATE_FN=collate_fn
TASK_NAME=short_term_forecast
SEQ_LEN=2160
PRED_LENS="3"
BATCH_SIZE=32
. "$(dirname "${BASH_SOURCE[0]}")/_run.sh"
