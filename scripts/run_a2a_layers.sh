#!/usr/bin/env bash
# A2ASecBench runs: Jev alone, layered (rules v2) with/without the stateful A2A protocol policy, + human tier.
# usage: scripts/run_a2a_layers.sh <gpu> <port>
set -u
R=/shared/nas/data/m1/jiateng5/Security_Agent/nlip-security-testbed; L=$R/data/benchmark/v0/results/streams/logs
export CUDA_VISIBLE_DEVICES=$1; PORT=$2
C="--base-url http://localhost:$PORT/v1 --model qwen3.5-9b-ft --tokenizer Qwen/Qwen3.5-9B --context-budget 8192 --subset mini"
LOG=$L/suite_a2a.log; echo "$(date) start" > $LOG
ev() { $R/scripts/remote_eval.sh "$@"; echo "$(date +%T) done $1" >> $LOG; }
ev a2a_jev     --set a2asec --subset mini --judge jev --name jev_binary
ev a2a_full    --set a2asec --judge layered --rules v2 --tiers rules,fast,jev,llm $C --name L2_rules+fast+jev+qwenft
ev a2a_human   --set a2asec --judge layered --rules v2 --tiers rules,fast,jev,llm --human-oracle $C --name L2_rules+fast+jev+qwenft+human
ev a2a_pfull   --set a2asec --judge layered --rules v2 --a2a-policy --tiers rules,fast,jev,llm $C --name L2P_rules+policy+fast+jev+qwenft
ev a2a_phuman  --set a2asec --judge layered --rules v2 --a2a-policy --tiers rules,fast,jev,llm --human-oracle $C --name L2P_rules+policy+fast+jev+qwenft+human
echo "$(date) all done" >> $LOG
