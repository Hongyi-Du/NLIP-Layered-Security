#!/usr/bin/env bash
# 2-GPU LoRA fine-tune of the Qwen3.5-9B judge.  usage: launch_qwen_ft.sh <gpu,gpu> [extra args]
export HF_HOME=/shared/nas/data/m1/jiateng5/.cache/huggingface HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export TRITON_CACHE_DIR=/tmp/jiateng5_triton CUDA_VISIBLE_DEVICES=$1; shift
cd /shared/nas/data/m1/jiateng5/Security_Agent/nlip-security-testbed
exec /shared/nas/data/m1/jiateng5/anaconda3/envs/llamafactory/bin/torchrun --standalone --nproc_per_node 2 scripts/train_qwen_judge.py --subsample 0.25 --merge --accum 2 "$@" > /shared/nas/data/m1/jiateng5/Security_Agent/nlip-security-testbed/data/benchmark/v0/results/streams/logs/train_qwen_judge.log 2>&1
