#!/usr/bin/env bash
# Run scripts/run_stream_eval.py on a GPU host with the vLLM env (so Jev can use the local GPU and
# LLM latency is measured from the same machine as the server).  usage: remote_eval.sh <log-name> <args...>
set -u
ROOT=/shared/nas/data/m1/jiateng5/Security_Agent/nlip-security-testbed
NAME=$1; shift
export HF_HOME=/shared/nas/data/m1/jiateng5/.cache/huggingface HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONPATH='/shared/nas/data/m1/jiateng5/Security_Agent/nlip-security-testbed/.pydeps'
cd "$ROOT"
exec /shared/nas/data/m1/jiateng5/anaconda3/envs/vllm_qwen35/bin/python scripts/run_stream_eval.py "$@" \
  > "$ROOT/data/benchmark/v0/results/streams/logs/$NAME.log" 2>&1
