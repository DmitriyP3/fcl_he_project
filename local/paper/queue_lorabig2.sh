#!/usr/bin/env bash
# results/deep_prompts/lorabig_protocol.json: a stronger LoRA baseline (rank 16 on every linear layer), pilot on validation
# images with the rule of the other baselines, then the fourth confirmation's settings and seeds; committed before the queue.
set -u
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8 FCL_PROFILE=v2
PY=.venv/Scripts/python.exe
OUT=results/deep_prompts
sha256sum -c $OUT/lorabig_protocol_amendment1.sha256 || { echo "protocol or code changed after fixing"; exit 1; }
step() { echo "[$(date +%H:%M)] $1"; shift; "$@" > "logs/logs_$STEP.txt" 2>&1; rc=$?; echo "[$(date +%H:%M)]   exit $rc"; return $rc; }
SET=""; for d in blood path organ derma tissue; do SET="$SET ${d}_n1000 ${d}_n150_noniid"; done
STEP=lorabig_pilot; step "pilot: strong LoRA, lr 0.003 0.01, seed 0" $PY experiments/deep_prompts.py --lrs 0.003 0.01 \
    --seeds 0 --modes fed --kinds lorabig --setups $SET --out $OUT/pilot_lorabig.json || exit 1
STEP=lorabig_merge; step "pilot with the strong LoRA (pilot.json itself is not changed)" $PY -c "
import json
d = json.load(open('results/deep_prompts/pilot.json', encoding='utf-8'))
x = json.load(open('results/deep_prompts/pilot_lorabig.json', encoding='utf-8'))
d.update({k: v for k, v in x.items() if '|stream|' in k})
json.dump(d, open('results/deep_prompts/pilot_with_lorabig.json', 'w', encoding='utf-8'), indent=1)" || exit 1
S4="organc_n1000 organc_n150_noniid organs_n1000 organs_n150_noniid"
STEP=lorabig_c4; step "fourth confirmation settings: strong LoRA + its hybrid, plaintext" $PY experiments/deep_prompts.py \
    --pilot $OUT/pilot_with_lorabig.json --val-by-group --modes fed --test-set fresh4 --tasks 3 \
    --seeds 61 62 63 --setups $S4 --crypto plaintext --kinds lorabig \
    --out $OUT/confirm4_lorabig.json --dump $OUT/scores_confirm4 || exit 1
STEP=lorabig_stats; step "statistics" $PY experiments/posthoc_lorabig.py --out $OUT/posthoc_lorabig.json
echo "[$(date +%H:%M)] lorabig queue finished"
