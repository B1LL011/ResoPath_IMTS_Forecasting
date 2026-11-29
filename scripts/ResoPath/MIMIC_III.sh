#!/usr/bin/env bash
DATASET_NAME=MIMIC_III
COLLATE_FN=collate_fn
TASK_NAME=short_term_forecast
SEQ_LEN=72
PRED_LENS="3"
BATCH_SIZE=32
. "$(dirname "${BASH_SOURCE[0]}")/_run.sh"
