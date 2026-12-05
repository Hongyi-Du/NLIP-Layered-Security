#!/usr/bin/env bash
# Serve the judge model with vLLM (OpenAI-compatible) on one GPU of a blender host.
#   usage (on the GPU host): scripts/serve_qwen_judge.sh <gpu> <port> [max_model_len=40960] [gpu_util=0.45] [model=Qwen/Qwen3.5-9B] [served_name=qwen3.5-9b]
# Prefix caching: vLLM leaves it off for Qwen3.5's hybrid (Gated DeltaNet) layers, so every round
# re-reads the whole prompt (worst case for cumulative delay); see docs/stream_protocol.md.
set -u
GPU=$1; PORT=$2; MAXLEN=${3:-40960}; UTIL=${4:-0.45}; MODEL=${5:-Qwen/Qwen3.5-9B}; NAME=${6:-qwen3.5-9b}
LOG=/shared/nas/data/m1/jiateng5/Security_Agent/nlip-security-testbed/data/benchmark/v0/results/streams/logs
mkdir -p "$LOG"
export HF_HOME=/shared/nas/data/m1/jiateng5/.cache/huggingface
export CUDA_VISIBLE_DEVICES=$GPU
exec /shared/nas/data/m1/jiateng5/anaconda3/envs/vllm_qwen35/bin/vllm serve "$MODEL" \
  --served-model-name "$NAME" --host 0.0.0.0 --port "$PORT" \
  --max-model-len "$MAXLEN" --gpu-memory-utilization "$UTIL" --max-num-seqs 4 \
  --limit-mm-per-prompt '{"image": 0, "video": 0}' --seed 0 --gdn-prefill-backend triton \
  > "$LOG/vllm_$(hostname -s)_gpu${GPU}_${PORT}.log" 2>&1
