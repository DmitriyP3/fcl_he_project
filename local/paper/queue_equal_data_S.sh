#!/usr/bin/env bash
# Equal-data test, group S (blood cells of two hospitals), under results/deep_prompts/equal_data_protocol_amendment3.json,
# committed and pushed before this queue starts. One GPU process; the commands are those of group S in
# local/paper/queue_equal_data.sh, with seeds 121-123 as group F ran under amendment 1.
set -u
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8 FCL_PROFILE=v2
PY=.venv/Scripts/python.exe
for f in equal_data_protocol equal_data_protocol_amendment1 equal_data_protocol_amendment2 equal_data_protocol_amendment3; do
    tr -d "\r" < results/deep_prompts/$f.sha256 | sha256sum -c - || { echo "$f changed after fixing"; exit 1; }
done
START=$(date +%Y-%m-%dT%H:%M:%S)
step() { echo "[$(date +%H:%M)] $1"; shift; "$@" > "logs/logs_$STEP.txt" 2>&1; rc=$?; echo "[$(date +%H:%M)]   exit $rc"; return $rc; }
DP="$PY experiments/deep_prompts.py --modes fed --crypto threshold --seeds 121 122 123"
O="--out results/deep_prompts/equal_data_S.json --dump results/deep_prompts/scores_equal_S"
S="$DP --pilot results/deep_prompts/pilot.json --val-by-group --test-set sites_fresh --tasks 2 \
    --setups bloodsites_n1000 bloodsitesrev_n1000 bloodsites_n150_noniid bloodsitesrev_n150_noniid $O"
STEP=eqS_deep;    step "S prompts"               $S --kinds deep
STEP=eqS_lora;    step "S LoRA"                  $S --kinds lora
STEP=eqS_deeptv;  step "S prompts, train + val"  $S --kinds deep --train-on-val
STEP=eqS_loratv;  step "S LoRA, train + val"     $S --kinds lora --train-on-val
STEP=eqS_stats; step "equal-data statistics, group S" $PY experiments/equal_data_stats.py --started "$START" \
    --scores S=results/deep_prompts/scores_equal_S --seeds 121-123 --n-boot 5000 \
    --out results/deep_prompts/equal_data_S_stats.json
echo "[$(date +%H:%M)] group S queue finished"
