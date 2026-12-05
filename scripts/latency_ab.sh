#!/usr/bin/env bash
# usage: latency_ab.sh <gpu> <port>  -- serves fine-tuned then raw on the same GPU, times both
set -u; GPU=$1; PORT=$2; cd /shared/nas/data/m1/jiateng5/Security_Agent/nlip-security-testbed
P=/shared/nas/data/m1/jiateng5/anaconda3/envs/vllm_qwen35/bin/python
for spec in "/shared/nas/data/m1/jiateng5/Security_Agent/nlip-security-testbed/models/qwen3.5-9b-judge qwen3.5-9b-ft" "Qwen/Qwen3.5-9B qwen3.5-9b"; do
  set -- $spec
  setsid scripts/serve_qwen_judge.sh $GPU $PORT 16384 0.45 "$1" "$2" &
  until curl -s localhost:$PORT/v1/models | grep -q "\"$2\""; do sleep 10; done
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader -i $GPU
  $P scripts/latency_ab.py http://localhost:$PORT/v1 "$2" 60
  ps -u jiateng5 -o pid,args | grep '[v]llm serve' | grep -- "--port $PORT" | awk '{print $1}' | xargs -r kill; sleep 25
done
