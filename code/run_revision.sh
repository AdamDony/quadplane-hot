#!/bin/bash
# revision experiments, wave 1 (compiled certificate; identical decisions to the submitted version)
PY=${PY:-python}; cd "$(dirname "$0")"; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1; R=../results
OB="obx1.0 obx1.25 obx1.5 obx1.75 obx2.0"
$PY -u hot/campaign_rev.py hot $OB > $R/rev_hot_obx.log 2>&1 &
( for c in gspid threshold sac mlp lstm ppo; do $PY -u hot/campaign_rev.py $c $OB > $R/rev_${c}_obx.log 2>&1; done ) &
$PY -u hot/campaign_rev.py mlp_f $OB > $R/rev_mlp_f_obx.log 2>&1 &
$PY -u hot/campaign_rev.py lstm_f $OB > $R/rev_lstm_f_obx.log 2>&1 &
$PY -u hot/campaign_rev.py hot scen --n 500 --plant_range 0 250 --suffix _a > $R/rev_hot_scen_a.log 2>&1 &
$PY -u hot/campaign_rev.py hot scen --n 500 --plant_range 250 500 --suffix _b > $R/rev_hot_scen_b.log 2>&1 &
( $PY -u hot/campaign_rev.py hot silgap > $R/rev_hot_silgap.log 2>&1; for k in 8 32 128 256; do $PY -u hot/campaign_rev.py hot_n$k setsize > $R/rev_hot_n$k.log 2>&1; done; $PY -u hot/campaign_rev.py hot setsize > $R/rev_hot_n64.log 2>&1; $PY -u hot/campaign_rev.py hot_full64 setsize > $R/rev_hot_full64.log 2>&1 ) &
wait; echo done > $R/rev_wave1_done.txt
