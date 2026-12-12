#!/bin/bash
# Runs each RQ2 robustness variant in parallel; results go to results/robustness/<name>.
cd "$(dirname "$0")/.."
mkdir -p logs/robustness
run() { name=$1; shift; ( env RQ2_OUT=$name RQ2_THREADS=8 PYTHONIOENCODING=utf-8 "$@" python code/12_rq2_diffusion.py > logs/robustness/$name.log 2>&1; echo "$name exit $?" ) & }
run baseline RQ2_K=10
run takeoff05 RQ2_TAKEOFF=0.05
run takeoff20 RQ2_TAKEOFF=0.20
run k5 RQ2_K=5
run k20 RQ2_K=20
run minpair2 RQ2_MINPAIR=2
run minpair3 RQ2_MINPAIR=3
run observed RQ2_OBSERVED=1
run ai_union RQ2_AI_UNION=1
wait
