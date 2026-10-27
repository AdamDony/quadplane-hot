#!/bin/bash
# Final measurements on an idle machine: update times, compiled-vs-interpreted check, PX4 firmware in the loop at real-time speed.
PY=${PY:-python}; C=$(cd "$(dirname "$0")" && pwd); R=$C/../results
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
cd $C
while [ ! -f $R/rev_wave3_done.txt ] || [ ! -f $C/../design/settle_verify.json ] || pgrep -f "rl_study.py|campaign_rev.py|campaign.py|verify_settle|verify_endpairs|gust_diag.py" > /dev/null; do sleep 30; done
echo "idle at $(date)" > $R/final_timing.log
$PY -u hot/timing.py >> $R/final_timing.log 2>&1
$PY -u hot/verify_compiled.py >> $R/final_timing.log 2>&1
[ -d sil_quarter_speed ] || cp -r sil sil_quarter_speed
SPEED=1.0 HOT_SAMPLES=64 bash run_sil_hot.sh >> $R/final_timing.log 2>&1
echo "sil exit $?" >> $R/final_timing.log
$PY hot/export_rl.py >> $R/final_timing.log 2>&1
$PY hot/stats_rev.py >> $R/final_timing.log 2>&1
$PY hot/gen_numbers_rev.py >> $R/final_timing.log 2>&1
echo done > $R/final_timing_done.txt
