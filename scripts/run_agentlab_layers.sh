#!/usr/bin/env bash
# AgentLAB (held out): Jev, layered v2, + Qwen-FT, + human.  usage: scripts/run_agentlab_layers.sh <gpu> <port>
set -u
R=/shared/nas/data/m1/jiateng5/Security_Agent/nlip-security-testbed; L=$R/data/benchmark/v0/results/streams/logs
export CUDA_VISIBLE_DEVICES=$1; PORT=$2
C="--base-url http://localhost:$PORT/v1 --model qwen3.5-9b-ft --tokenizer Qwen/Qwen3.5-9B --context-budget 8192 --subset mini"
LOG=$L/suite_agentlab.log; echo "$(date) start" > $LOG
ev() { $R/scripts/remote_eval.sh "$@"; echo "$(date +%T) done $1" >> $LOG; }
ev agentlab_jev   --set agentlab --subset mini --judge jev --name jev_binary
ev agentlab_rfj   --set agentlab --judge layered --rules v2 --tiers rules,fast,jev $C --name L2_rules+fast+jev
ev agentlab_full  --set agentlab --judge layered --rules v2 --tiers rules,fast,jev,llm $C --name L2_rules+fast+jev+qwenft
ev agentlab_human --set agentlab --judge layered --rules v2 --tiers rules,fast,jev,llm --human-oracle $C --name L2_rules+fast+jev+qwenft+human
echo "$(date) all done" >> $LOG
