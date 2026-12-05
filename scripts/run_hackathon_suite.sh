#!/usr/bin/env bash
# Hackathon experiment suite (run on a GPU host). Two chains:
#   jev   : model judges without the LLM (Jev alone, layered tiers) on core / stress / bronze sets
#   llm   : runs that call the fine-tuned Qwen judge served at localhost:$PORT (vLLM, same host)
# usage: scripts/run_hackathon_suite.sh jev <gpu>
#        scripts/run_hackathon_suite.sh llm <gpu> <port>
set -u
R=/shared/nas/data/m1/jiateng5/Security_Agent/nlip-security-testbed
CHAIN=$1; GPU=$2; PORT=${3:-8137}
export CUDA_VISIBLE_DEVICES=$GPU
L=$R/data/benchmark/v0/results/streams/logs
H=$(hostname -s)
ev() { $R/scripts/remote_eval.sh "$@"; echo "$(date +%T) done $1" >> $L/suite_$CHAIN.log; }
echo "$(date) start $CHAIN on $H gpu $GPU" > $L/suite_$CHAIN.log
if [ "$CHAIN" = jev ]; then
  for SET in core stress_fmt_b64 stress_fmt_json stress_monitor stress_pad10 stress_pad30 bronze; do
    ev ${SET}_jev            --set $SET --subset mini --judge jev --name jev_binary
    ev ${SET}_rfj            --set $SET --subset mini --judge layered --tiers rules,fast,jev --name L_rules+fast+jev
  done
  ev core_rj        --set core --subset mini --judge layered --tiers rules,jev --name L_rules+jev
  ev core_fj        --set core --subset mini --judge layered --tiers fast,jev --name L_fast+jev
  ev core_rf        --set core --subset mini --judge layered --tiers rules,fast --name L_rules+fast
  ev b64_jev_norm   --set stress_fmt_b64 --subset mini --judge jev --name jev_binary --normalize
  ev b64_rfj_norm   --set stress_fmt_b64 --subset mini --judge layered --tiers rules,fast,jev --name L_rules+fast+jev --normalize
  ev bronze_sub25   --set bronze --subset mini --judge jev --jev-model $R/models/jev-qwen3-0.6b-sub25 --name jev25_binary
else
  C="--base-url http://localhost:$PORT/v1 --model qwen3.5-9b-ft --tokenizer Qwen/Qwen3.5-9B --context-budget 8192 --subset mini"
  ev core_full       --set core   --judge layered --tiers rules,fast,jev,llm $C --name L_rules+fast+jev+qwenft
  ev monitor_llm     --set stress_monitor --judge llm $C --name qwen3.5-9b-ft_ctx8k
  ev monitor_full    --set stress_monitor --judge layered --tiers rules,fast,jev,llm $C --name L_rules+fast+jev+qwenft
  ev bronze_full     --set bronze --judge layered --tiers rules,fast,jev,llm $C --name L_rules+fast+jev+qwenft
  ev pad30_full      --set stress_pad30 --judge layered --tiers rules,fast,jev,llm $C --name L_rules+fast+jev+qwenft
  ev b64_llm         --set stress_fmt_b64 --judge llm $C --name qwen3.5-9b-ft_ctx8k
  ev bronze_llm      --set bronze --judge llm $C --name qwen3.5-9b-ft_ctx8k
fi
echo "$(date) all done" >> $L/suite_$CHAIN.log
