#!/usr/bin/env bash
set -u; GPU=$1; PORT=$2; cd /shared/nas/data/m1/jiateng5/Security_Agent/nlip-security-testbed; L=/shared/nas/data/m1/jiateng5/Security_Agent/nlip-security-testbed/data/benchmark/v0/results/streams/logs
export CUDA_VISIBLE_DEVICES=$GPU
C="--base-url http://localhost:$PORT/v1 --tokenizer Qwen/Qwen3.5-9B --context-budget 8192 --subset mini --model qwen3.5-9b-ft"
setsid scripts/serve_qwen_judge.sh $GPU $PORT 16384 0.45 /shared/nas/data/m1/jiateng5/Security_Agent/nlip-security-testbed/models/qwen3.5-9b-judge qwen3.5-9b-ft &
until curl -s localhost:$PORT/v1/models | grep -q qwen3.5-9b-ft; do sleep 10; done
echo "$(date) start" > $L/rerun.log
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader -i $GPU >> $L/rerun_gpu_watch.log; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >> $L/rerun_gpu_watch.log; sleep 120; done ) &
W=$!
scripts/remote_eval.sh qwen_ft_clean --judge llm $C --name qwen3.5-9b-ft_ctx8k
scripts/remote_eval.sh cascade_ft_clean --judge cascade $C --name cascade_jev+qwenft_ctx8k
scripts/remote_eval.sh cascade_sub25_ft_clean --judge cascade --jev-model /shared/nas/data/m1/jiateng5/Security_Agent/nlip-security-testbed/models/jev-qwen3-0.6b-sub25 $C --name cascade_jevsub25+qwenft_ctx8k
kill $W
ps -u jiateng5 -o pid,args | grep '[v]llm serve' | grep -- "--port $PORT" | awk '{print $1}' | xargs -r kill
echo "$(date) done" >> $L/rerun.log
