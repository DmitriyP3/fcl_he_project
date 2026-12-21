#!/usr/bin/env bash
# Resume of local/paper/queue_equal_data_s10.sh after a power cut at about 06:25 on 21.12 (code and protocol unchanged;
# amendment 4). deep_prompts.py skips every run already recorded in the --out file with its score dump, so the same
# commands continue where the queue stopped. Done before the cut: F prompts, S prompts, S LoRA (28 runs each),
# F prompts train + val 25/28, S prompts train + val 7/28.
set -u
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8 FCL_PROFILE=v2
PY=.venv/Scripts/python.exe
for f in equal_data_protocol equal_data_protocol_amendment1 equal_data_protocol_amendment2 equal_data_protocol_amendment3 equal_data_protocol_amendment4; do
    tr -d "\r" < results/deep_prompts/$f.sha256 | sha256sum -c - || { echo "$f changed after fixing"; exit 1; }
done
START="2026-12-20T23:55 (resumed $(date +%Y-%m-%dT%H:%M:%S) after a power cut)"
step() { echo "[$(date +%H:%M)] $1"; shift; "$@" > "logs/logs_$STEP.txt" 2>&1; rc=$?; echo "[$(date +%H:%M)]   exit $rc"; return $rc; }
DP="$PY experiments/deep_prompts.py --modes fed --crypto threshold --seeds 124 125 126 127 128 129 130"
lane_f() {
    local O="--out results/deep_prompts/equal_data_F.json --dump results/deep_prompts/scores_equal_F"
    local F="$DP --pilot results/deep_prompts/pilot.json --val-by-group --test-set fresh4 --tasks 3 \
        --setups organc_n1000 organc_n150_noniid organs_n1000 organs_n150_noniid $O"
    STEP=eq10r_F_deeptv; step "F prompts, train + val (resume)" $F --kinds deep --train-on-val
    STEP=eq10r_F_lora;   step "F LoRA"                          $F --kinds lora
    STEP=eq10r_F_loratv; step "F LoRA, train + val"             $F --kinds lora --train-on-val
}
lane_s() {
    local O="--out results/deep_prompts/equal_data_S.json --dump results/deep_prompts/scores_equal_S"
    local S="$DP --pilot results/deep_prompts/pilot.json --val-by-group --test-set sites_fresh --tasks 2 \
        --setups bloodsites_n1000 bloodsitesrev_n1000 bloodsites_n150_noniid bloodsitesrev_n150_noniid $O"
    STEP=eq10r_S_deeptv; step "S prompts, train + val (resume)" $S --kinds deep --train-on-val
    STEP=eq10r_S_loratv; step "S LoRA, train + val"             $S --kinds lora --train-on-val
}
lane_f & A=$!
lane_s & B=$!
wait $A $B
STEP=eq10_stats; step "equal-data statistics, F and S, seeds 121-130" $PY experiments/equal_data_stats.py \
    --started "$START" --scores F=results/deep_prompts/scores_equal_F S=results/deep_prompts/scores_equal_S \
    --seeds 121-130 --n-boot 5000 --out results/deep_prompts/equal_data_s10_stats.json
echo "[$(date +%H:%M)] ten-seed equal-data queue finished (resumed)" | tee -a logs/queue_equal_data_s10.txt
