#!/usr/bin/env bash
# Normaliser runs on the base64 stress set (Jev alone and layered), on one GPU. usage: run_norm_runs.sh <gpu>
set -u
R=/shared/nas/data/m1/jiateng5/Security_Agent/nlip-security-testbed; L=$R/data/benchmark/v0/results/streams/logs
export CUDA_VISIBLE_DEVICES=$1
echo "$(date) start" > $L/suite_norm.log
$R/scripts/remote_eval.sh b64_jev_norm_g0 --set stress_fmt_b64 --subset mini --judge jev --name jev_binary --normalize
echo "$(date) done b64_jev_norm" >> $L/suite_norm.log
$R/scripts/remote_eval.sh b64_rfj_norm_g0 --set stress_fmt_b64 --subset mini --judge layered --tiers rules,fast,jev --name L_rules+fast+jev --normalize
echo "$(date) all done" >> $L/suite_norm.log
