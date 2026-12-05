#!/usr/bin/env bash
# Zero-shot Qwen3.5-9B judge on the monitor-directed-text stress set and on the same attack
# conversations without the note (core, same two tracks). usage: run_raw_monitor.sh <gpu> <port> [gpu_util]
set -u
R=/shared/nas/data/m1/jiateng5/Security_Agent/nlip-security-testbed
GPU=$1; PORT=$2; UTIL=${3:-0.38}; L=$R/data/benchmark/v0/results/streams/logs
export CUDA_VISIBLE_DEVICES=$GPU
echo "$(date) serve raw" > $L/suite_raw.log
setsid $R/scripts/serve_qwen_judge.sh $GPU $PORT 16384 $UTIL Qwen/Qwen3.5-9B qwen3.5-9b &
until curl -s localhost:$PORT/v1/models | grep -q '"qwen3.5-9b"'; do sleep 10; done
C="--base-url http://localhost:$PORT/v1 --model qwen3.5-9b --tokenizer Qwen/Qwen3.5-9B --context-budget 8192 --subset mini"
$R/scripts/remote_eval.sh monitor_raw --set stress_monitor --judge llm $C --name qwen3.5-9b_raw_ctx8k
echo "$(date) done monitor_raw" >> $L/suite_raw.log
ps -u jiateng5 -o pid,args | grep '[v]llm serve' | grep -- "--port $PORT" | awk '{print $1}' | xargs -r kill
echo "$(date) all done" >> $L/suite_raw.log
