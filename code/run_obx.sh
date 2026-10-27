#!/bin/bash
# out-of-box curve with the box enlarged in log scale for the positive parameters
PY=${PY:-python}; cd "$(dirname "$0")"; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1; R=../results
OB="obx1.0 obx1.25 obx1.5 obx1.75 obx2.0"
$PY -u hot/campaign_rev.py hot $OB > $R/rev_hot_obx.log 2>&1 &
$PY -u hot/campaign_rev.py mlp_f $OB > $R/rev_mlp_f_obx.log 2>&1 &
$PY -u hot/campaign_rev.py lstm_f $OB > $R/rev_lstm_f_obx.log 2>&1 &
( for c in hot_nofilter gspid threshold sac mlp lstm ppo; do $PY -u hot/campaign_rev.py $c $OB > $R/rev_${c}_obx.log 2>&1; done ) &
wait; echo done > $R/rev_obx_done.txt
