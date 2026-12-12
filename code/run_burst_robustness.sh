#!/bin/bash
# Sensitivity runs for the burst layer (21_burst_graph.py), then the summary (24_burst_robustness.py).
cd "$(dirname "$0")/.."
L=logs/robustness_burst; mkdir -p $L
I=results/robustness_burst
run() { name=$1; shift; env "$@" BURST_OUT=$name python code/21_burst_graph.py > $L/$name.log 2>&1; echo "$name exit $?"; }
echo "== indexes $(date +%H:%M)"
if [ "$1" != "--reuse-indexes" ]; then
BURST_OBSERVED=1 BURST_INDEX_OUT=$I/_index_observed python code/20_burst_index.py > $L/index_observed.log 2>&1; echo "index observed exit $?"
for c in no_abstract late_records share02 lin09; do
  CORPUS=$c BURST_INDEX_OUT=$I/_index_$c python code/20_burst_index.py > $L/index_$c.log 2>&1; echo "index $c exit $?"
done
# all-of-science baseline: subfield series against the corpus-wide denominator (variant globald)
BURST_DENOM=global BURST_INDEX_OUT=$I/_index_globald python code/20_burst_index.py > $L/index_globald.log 2>&1; echo "index globald exit $?"
fi
echo "== variants $(date +%H:%M)"
run ep5 BURST_MIN_EP=5
run ep20 BURST_MIN_EP=20
run s57only BURST_SETTING=kl57
run s2only BURST_SETTING=kl2
run minsub20 BURST_MIN_SUB=20
run minsub50 BURST_MIN_SUB=50
run ai_union BURST_AI_UNION=1 BURST_RQ2=results/robustness/ai_union
run globald BURST_INDEX=$I/_index_globald
run observed BURST_INDEX=$I/_index_observed BURST_RQ2=results/robustness/observed
for c in no_abstract late_records share02 lin09; do
  run $c CORPUS=$c BURST_INDEX=$I/_index_$c BURST_RQ2=results/robustness/$c
done
echo "== summary $(date +%H:%M)"
python code/24_burst_robustness.py > logs/24_burst_robustness.log 2>&1; echo "summary exit $?"
echo "== done $(date +%H:%M)"
