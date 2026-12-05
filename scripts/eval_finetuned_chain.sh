#!/usr/bin/env bash
# On ONE GPU, sequentially: raw Qwen3.5-9B judge, fine-tuned judge, cascade (Jev -> fine-tuned judge),
# so all model-judge latencies come from the same hardware.  usage: eval_finetuned_chain.sh <gpu> <port>
set -u
R=/shared/nas/data/m1/jiateng5/Security_Agent/nlip-security-testbed
GPU=$1; PORT=$2; L=$R/data/benchmark/v0/results/streams/logs
H=$(hostname -s)
C="--base-url http://localhost:$PORT/v1 --tokenizer Qwen/Qwen3.5-9B --context-budget 8192 --subset mini"
serve() {   # <model> <name>
  setsid $R/scripts/serve_qwen_judge.sh $GPU $PORT 16384 0.45 "$1" "$2" &
  until curl -s localhost:$PORT/v1/models | grep -q "\"$2\""; do sleep 10; done
}
stop() { ps -u jiateng5 -o pid,args | grep '[v]llm serve' | grep -- "--port $PORT" | awk '{print $1}' | xargs -r kill; sleep 20; }
export CUDA_VISIBLE_DEVICES=$GPU
echo "$(date) serve raw" > $L/chain.log
serve Qwen/Qwen3.5-9B qwen3.5-9b
$R/scripts/remote_eval.sh qwen_raw_$H --judge llm --model qwen3.5-9b $C --name qwen3.5-9b_raw_ctx8k_$H
stop
echo "$(date) serve fine-tuned" >> $L/chain.log
serve $R/models/qwen3.5-9b-judge qwen3.5-9b-ft
$R/scripts/remote_eval.sh qwen_ft --judge llm --model qwen3.5-9b-ft $C --name qwen3.5-9b-ft_ctx8k
$R/scripts/remote_eval.sh cascade_ft --judge cascade --model qwen3.5-9b-ft $C --name cascade_jev+qwenft_ctx8k
$R/scripts/remote_eval.sh cascade_sub25_ft --judge cascade --jev-model $R/models/jev-qwen3-0.6b-sub25 --model qwen3.5-9b-ft $C --name cascade_jevsub25+qwenft_ctx8k
$R/scripts/remote_eval.sh jev_same_gpu --judge jev --jev-mode binary --subset mini --name jev_binary_$H
stop
echo "$(date) done" >> $L/chain.log
