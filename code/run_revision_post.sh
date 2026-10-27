#!/bin/bash
# after the revision campaigns: timing on an idle machine, interpretability metrics
PY=${PY:-python}; cd "$(dirname "$0")"; export OPENBLAS_NUM_THREADS=1; R=../results
while [ ! -f $R/rev_done.txt ]; do sleep 60; done
$PY hot/timing.py hot_v4 > $R/timing.log 2>&1
$PY hot/interp.py hot_v4 > $R/interp.log 2>&1
echo done > $R/rev_post_done.txt
