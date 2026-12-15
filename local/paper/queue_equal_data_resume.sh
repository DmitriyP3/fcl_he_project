#!/usr/bin/env bash
# Resume of local/paper/queue_equal_data_a1.sh after a power cut at ~15:26 (15.12.2026): lane A (group F) only,
# the same commands as its last two steps; deep_prompts.py skips runs whose result and dump already exist.
# Group V stays stopped (amendment 2). Then the queue's statistics step, unchanged.
set -u
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8 FCL_PROFILE=v2
PY=.venv/Scripts/python.exe
for f in equal_data_protocol equal_data_protocol_amendment1 equal_data_protocol_amendment2; do
    tr -d "\r" < results/deep_prompts/$f.sha256 | sha256sum -c - || { echo "$f changed after fixing"; exit 1; }
done
START="2026-12-15T13:53 (queue_equal_data_a1.sh), resumed $(date +%Y-%m-%dT%H:%M:%S) after a power cut"
step() { echo "[$(date +%H:%M)] $1"; shift; "$@" > "logs/logs_$STEP.txt" 2>&1; rc=$?; echo "[$(date +%H:%M)]   exit $rc"; return $rc; }
S3="--seeds 121 122 123"
DP="$PY experiments/deep_prompts.py --modes fed --crypto threshold $S3"
O="--out results/deep_prompts/equal_data_F.json --dump results/deep_prompts/scores_equal_F"
F="$DP --pilot results/deep_prompts/pilot.json --val-by-group --test-set fresh4 --tasks 3 \
    --setups organc_n1000 organc_n150_noniid organs_n1000 organs_n150_noniid $O"
STEP=eqa_F_lora_r;   step "F LoRA (resume)"         $F --kinds lora
STEP=eqa_F_loratv_r; step "F LoRA, train + val"     $F --kinds lora --train-on-val
STEP=eqa_stats; step "equal-data statistics" $PY experiments/equal_data_stats.py --started "$START" \
    --scores F=results/deep_prompts/scores_equal_F V=results/deep_prompts/scores_equal_V \
    --seeds 121-123 --n-boot 5000 --out results/deep_prompts/equal_data_stats.json
echo "[$(date +%H:%M)] resumed queue finished"
