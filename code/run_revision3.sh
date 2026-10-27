#!/bin/bash
# revision 1, second round: 100 further scenario plants (seed 2027) for Proposition 2, and the transformer trained with the
# budget of the MLP and the LSTM (hot_v3: 800 iterations, horizon to 15 s), bare and with the module, on the 100 unseen plants
PY=${PY:-python}; cd "$(dirname "$0")"; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1; R=../results
$PY -u hot/campaign_rev.py hot scen2 --n 100 --plant_range 0 50 --suffix _a > $R/rev_hot_scen2_a.log 2>&1 &
$PY -u hot/campaign_rev.py hot scen2 --n 100 --plant_range 50 100 --suffix _b > $R/rev_hot_scen2_b.log 2>&1 &
$PY -u hot/campaign_rev.py hot15 cross > $R/rev_hot15_cross.log 2>&1 &
$PY -u hot/campaign_rev.py hot15_nf cross > $R/rev_hot15_nf_cross.log 2>&1 &
wait
$PY hot/stats_rev.py; $PY hot/gen_numbers_rev.py
