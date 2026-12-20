#!/usr/bin/env bash
# Equal-data test, seeds 124-130 of the original protocol for groups F and S, under
# results/deep_prompts/equal_data_protocol_amendment4.json (committed and pushed before this queue starts).
# Two GPU processes (lane F, lane S); the commands are those of local/paper/queue_equal_data_a1.sh (F) and
# local/paper/queue_equal_data_S.sh (S) with the remaining seeds; statistics over seeds 121-130, both groups.
set -u
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8 FCL_PROFILE=v2
PY=.venv/Scripts/python.exe
for f in equal_data_protocol equal_data_protocol_amendment1 equal_data_protocol_amendment2 equal_data_protocol_amendment3 equal_data_protocol_amendment4; do
    tr -d "\r" < results/deep_prompts/$f.sha256 | sha256sum -c - || { echo "$f changed after fixing"; exit 1; }
done
START=$(date +%Y-%m-%dT%H:%M:%S)
step() { echo "[$(date +%H:%M)] $1"; shift; "$@" > "logs/logs_$STEP.txt" 2>&1; rc=$?; echo "[$(date +%H:%M)]   exit $rc"; return $rc; }
DP="$PY experiments/deep_prompts.py --modes fed --crypto threshold --seeds 124 125 126 127 128 129 130"
lane_f() {
    local O="--out results/deep_prompts/equal_data_F.json --dump results/deep_prompts/scores_equal_F"
    local F="$DP --pilot results/deep_prompts/pilot.json --val-by-group --test-set fresh4 --tasks 3 \
        --setups organc_n1000 organc_n150_noniid organs_n1000 organs_n150_noniid $O"
    STEP=eq10_F_deep;   step "F prompts"              $F --kinds deep
    STEP=eq10_F_deeptv; step "F prompts, train + val" $F --kinds deep --train-on-val
    STEP=eq10_F_lora;   step "F LoRA"                 $F --kinds lora
    STEP=eq10_F_loratv; step "F LoRA, train + val"    $F --kinds lora --train-on-val
}
lane_s() {
    local O="--out results/deep_prompts/equal_data_S.json --dump results/deep_prompts/scores_equal_S"
    local S="$DP --pilot results/deep_prompts/pilot.json --val-by-group --test-set sites_fresh --tasks 2 \
        --setups bloodsites_n1000 bloodsitesrev_n1000 bloodsites_n150_noniid bloodsitesrev_n150_noniid $O"
    STEP=eq10_S_deep;   step "S prompts"              $S --kinds deep
    STEP=eq10_S_lora;   step "S LoRA"                 $S --kinds lora
    STEP=eq10_S_deeptv; step "S prompts, train + val" $S --kinds deep --train-on-val
    STEP=eq10_S_loratv; step "S LoRA, train + val"    $S --kinds lora --train-on-val
}
lane_f & A=$!
lane_s & B=$!
wait $A $B
STEP=eq10_stats; step "equal-data statistics, F and S, seeds 121-130" $PY experiments/equal_data_stats.py \
    --started "$START" --scores F=results/deep_prompts/scores_equal_F S=results/deep_prompts/scores_equal_S \
    --seeds 121-130 --n-boot 5000 --out results/deep_prompts/equal_data_s10_stats.json
echo "[$(date +%H:%M)] ten-seed equal-data queue finished"
