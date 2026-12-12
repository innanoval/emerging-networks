#!/bin/bash
# Rebuilds everything on the cleaned corpus, then runs parameter and corpus sensitivity variants.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
step() { echo "== $1 $(date +%H:%M)"; shift; "$@" || { echo "FAILED: $*"; exit 1; }; }

step filters bash -c "python code/19_build_corpus_filters.py > logs/19_filters.log 2>&1"
for d in rq1 rq2; do [ -d results/${d}_precleaning ] || cp -r results/$d results/${d}_precleaning; done
[ -d results/robustness_precleaning ] || mv results/robustness results/robustness_precleaning
mkdir -p results/robustness logs/corpus

step bursts bash -c "python code/07_final_bursts.py > logs/07_final_bursts.log 2>&1"
rm -f data_processed/graph/_work.duckdb
step graph bash -c "python code/08_build_graph_tables.py > logs/08_graph.log 2>&1"
step rq2 bash -c "python code/12_rq2_diffusion.py > logs/12_rq2.log 2>&1"
step webdata bash -c "python code/13_build_webapp_data.py > logs/13_webapp.log 2>&1 && python code/14_build_webapp_networks.py > logs/14_networks.log 2>&1 && python code/15_build_webapp_page.py >> logs/14_networks.log 2>&1"
step parameters bash code/run_robustness.sh

corpus() {
  tag=$1
  (
    export CORPUS=$tag RQ2_OUT=$tag RQ2_THREADS=8
    python code/07_final_bursts.py > logs/corpus/07_$tag.log 2>&1 &&
    python code/08_build_graph_tables.py > logs/corpus/08_$tag.log 2>&1 &&
    python code/12_rq2_diffusion.py > logs/corpus/12_$tag.log 2>&1
    echo "$tag exit $?"
  ) &
}
echo "== corpus variants $(date +%H:%M)"
corpus no_abstract
corpus late_records
corpus share02
corpus lin09
wait
echo "== summary $(date +%H:%M)"
python code/16_robustness_summary.py > logs/16_robustness.log 2>&1
echo "== done $(date +%H:%M)"
