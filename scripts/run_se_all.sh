#!/usr/bin/env bash
# One SE configuration on every set: normaliser + rules v2 + A2A policy -> fast filter -> Jev [-> 9B judge [-> human]].
# usage: scripts/run_se_all.sh <gpu> <port> <set> [<set> ...]     (judge served at localhost:<port>)
set -u
R=/shared/nas/data/m1/jiateng5/Security_Agent/nlip-security-testbed; L=$R/data/benchmark/v0/results/streams/logs
export CUDA_VISIBLE_DEVICES=$1; PORT=$2; shift 2
C="--base-url http://localhost:$PORT/v1 --model qwen3.5-9b-ft --tokenizer Qwen/Qwen3.5-9B --context-budget 8192 --subset mini"
SE="--judge layered --rules v2 --a2a-policy --normalize"
LOG=$L/suite_se_$(echo "$@" | tr ' ' '_').log; echo "$(date) start $*" > $LOG
for SET in "$@"; do
  ev() { $R/scripts/remote_eval.sh "$@"; echo "$(date +%T) done $1" >> $LOG; }
  ev ${SET}_se_jev   --set $SET $SE --tiers rules,fast,jev $C            --name SE_rules+fast+jev
  ev ${SET}_se_full  --set $SET $SE --tiers rules,fast,jev,llm $C        --name SE_full
  ev ${SET}_se_human --set $SET $SE --tiers rules,fast,jev,llm --human-oracle $C --name SE_full+human
done
echo "$(date) all done" >> $LOG
