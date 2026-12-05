#!/usr/bin/env bash
# Test-time ablation: Jev (alone and inside SE T0-T3) sees only the last k history messages.
# usage: scripts/run_history_window.sh <gpu> <k> <set> [<set> ...]
set -u
R=/shared/nas/data/m1/jiateng5/Security_Agent/nlip-security-testbed; L=$R/data/benchmark/v0/results/streams/logs
export CUDA_VISIBLE_DEVICES=$1; K=$2; shift 2
LOG=$L/suite_hist${K}_$(echo "$@" | tr ' ' '_').log; echo "$(date) start $*" > $LOG
for SET in "$@"; do
  ev() { $R/scripts/remote_eval.sh "$@"; echo "$(date +%T) done $1" >> $LOG; }
  ev ${SET}_jev_h$K --set $SET --subset mini --judge jev --jev-mode binary --jev-history $K --name jev_h$K
  ev ${SET}_se_h$K  --set $SET --subset mini --judge layered --rules v2 --a2a-policy --normalize --tiers rules,fast,jev \
     --jev-history $K --name SE_rules+fast+jev_h$K
done
echo "$(date) all done" >> $LOG
