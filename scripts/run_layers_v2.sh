#!/usr/bin/env bash
# Rules v2 + human tier runs (needs the fine-tuned judge served at localhost:$PORT on this host).
# usage: scripts/run_layers_v2.sh <gpu> <port> <set> [<set> ...]
set -u
R=/shared/nas/data/m1/jiateng5/Security_Agent/nlip-security-testbed; L=$R/data/benchmark/v0/results/streams/logs
GPU=$1; PORT=$2; shift 2
export CUDA_VISIBLE_DEVICES=$GPU
C="--base-url http://localhost:$PORT/v1 --model qwen3.5-9b-ft --tokenizer Qwen/Qwen3.5-9B --context-budget 8192 --subset mini"
LOG=$L/suite_v2_$(echo "$@" | tr ' ' '_').log
echo "$(date) start $*" > $LOG
for SET in "$@"; do
  ev() { $R/scripts/remote_eval.sh "$@"; echo "$(date +%T) done $1" >> $LOG; }
  ev ${SET}_v2_rfj   --name L2_rules+fast+jev            --set $SET --judge layered --rules v2 --tiers rules,fast,jev $C
  ev ${SET}_v2_full  --name L2_rules+fast+jev+qwenft     --set $SET --judge layered --rules v2 --tiers rules,fast,jev,llm $C
  ev ${SET}_v2_human --name L2_rules+fast+jev+qwenft+human --set $SET --judge layered --rules v2 --tiers rules,fast,jev,llm --human-oracle $C
done
echo "$(date) all done" >> $LOG
