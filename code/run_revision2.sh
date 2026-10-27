#!/bin/bash
# revision experiments, wave 2: learned baselines with the module, bare MLP/LSTM on the cross cell, gust-aware and deadline variants; wave 3: RL tuning study
PY=${PY:-python}; cd "$(dirname "$0")"; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1; R=../results
while [ ! -f $R/rev_wave1_done.txt ] || [ ! -f $R/rev_obx_done.txt ]; do sleep 60; done
for c in mlp_f lstm_f ppo_f sac_f; do $PY -u hot/campaign_rev.py $c cross > $R/rev_${c}_cross.log 2>&1 & done
( $PY -u hot/campaign_rev.py mlp cross > $R/rev_mlp_cross.log 2>&1; $PY -u hot/campaign_rev.py lstm cross > $R/rev_lstm_cross.log 2>&1; $PY -u hot/campaign_rev.py hot_dl45 nominal_dl cross --plant_range 0 50 > $R/rev_hot_dl45.log 2>&1 ) &
( $PY -u hot/campaign_rev.py hot_gw1.5 gust1.0 gust1.5 gust0.5 > $R/rev_hot_gw1.5.log 2>&1 ) &
( $PY -u hot/campaign_rev.py hot_gw3.0 gust1.0 gust1.5 gust0.5 > $R/rev_hot_gw3.0.log 2>&1; $PY -u hot/campaign_rev.py hot_gw3.0 cross --plant_range 0 25 > $R/rev_hot_gw3.0_cross.log 2>&1 ) &
( $PY -u hot/campaign_rev.py hot gust1.0 gust1.5 gust0.5 > $R/rev_hot_gust.log 2>&1 ) &
wait; echo done > $R/rev_wave2_done.txt
for lr in 0.0001 0.0003 0.001; do for s in 0 1; do $PY -u hot/rl_study.py --algo ppo --lr $lr --seed $s --steps 1000000 > $R/rl_ppo_lr${lr}_s$s.log 2>&1 & done; done
for lr in 0.0003 0.001; do $PY -u hot/rl_study.py --algo sac --lr $lr --seed 0 --steps 300000 > $R/rl_sac_lr${lr}_s0.log 2>&1 & done
wait; echo done > $R/rev_wave3_done.txt
