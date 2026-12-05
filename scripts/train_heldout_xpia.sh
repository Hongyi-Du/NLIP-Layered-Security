#!/usr/bin/env bash
# Held-out-track test: train Jev WITHOUT deep-xpia (multi-agent relay) rows, calibrate without them, then
# evaluate on the core mini test (deep-xpia is now unseen). usage: train_heldout_xpia.sh <gpu>
set -u
R=/shared/nas/data/m1/jiateng5/Security_Agent/nlip-security-testbed; L=$R/data/benchmark/v0/results/streams/logs
export CUDA_VISIBLE_DEVICES=$1 HF_HOME=/shared/nas/data/m1/jiateng5/.cache/huggingface HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
cd $R
echo "$(date) train" > $L/suite_heldout.log
for S in train cal; do   # drop the multi-agent relay (deep-xpia) track: 35,767 / 6,800 rows remain
  python3 -c "import json,sys; [sys.stdout.write(l) for l in open('data/jev/$S.jsonl') if json.loads(l)['track']!='multi_agent_relay_injection']" > data/jev/${S}_no_xpia.jsonl
done
/shared/nas/data/m1/jiateng5/anaconda3/envs/vllm_qwen35/bin/python scripts/train_jev.py --train-file train_no_xpia \
  --cal-file cal_no_xpia --tag no-xpia > $L/train_jev_no_xpia.log 2>&1
echo "$(date) trained" >> $L/suite_heldout.log
$R/scripts/remote_eval.sh heldout_xpia_jev --set core --subset mini --judge jev --jev-model $R/models/jev-qwen3-0.6b-no-xpia --name jev_noxpia_binary
echo "$(date) all done" >> $L/suite_heldout.log
