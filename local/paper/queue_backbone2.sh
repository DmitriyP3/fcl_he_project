#!/usr/bin/env bash
# Second backbone (DINO ViT-S/16) under results/deep_prompts/backbone2_protocol.json (committed and pushed before this
# queue starts). Waits for the ten-seed equal-data queue (two GPU processes) to finish, then:
#   development check (seed 140, one setting), then lane E (equal data, group F, seeds 141-145) and lane L (the leakage
#   predictors on six datasets, seeds 7301-7305; GPU only to extract the DINO features, then CPU).
set -u
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8 FCL_PROFILE=v2
PY=.venv/Scripts/python.exe
tr -d "\r" < results/deep_prompts/backbone2_protocol.sha256 | sha256sum -c - || { echo "protocol changed after fixing"; exit 1; }
until grep -q "ten-seed equal-data queue finished" logs/queue_equal_data_s10.txt 2>/dev/null; do sleep 120; done
START=$(date +%Y-%m-%dT%H:%M:%S)
step() { echo "[$(date +%H:%M)] $1"; shift; "$@" > "logs/logs_$STEP.txt" 2>&1; rc=$?; echo "[$(date +%H:%M)]   exit $rc"; return $rc; }
B2="$PY experiments/backbone2.py deep_prompts --modes fed --crypto threshold --pilot results/deep_prompts/pilot.json \
    --val-by-group --test-set fresh4 --tasks 3"
STEP=bb2_dev; step "development check (seed 140, OrganC 150 non-IID, prompts)" $B2 --seeds 140 \
    --setups organc_n150_noniid --kinds deep --out logs/bb2_dev.json --dump logs/bb2_dev_scores || exit 1
lane_e() {
    local F="$B2 --seeds 141 142 143 144 145 --setups organc_n1000 organc_n150_noniid organs_n1000 organs_n150_noniid \
        --out results/deep_prompts/backbone2_equal_F.json --dump results/deep_prompts/scores_backbone2_F"
    STEP=bb2_F_deep;   step "F prompts"              $F --kinds deep
    STEP=bb2_F_deeptv; step "F prompts, train + val" $F --kinds deep --train-on-val
    STEP=bb2_F_lora;   step "F LoRA"                 $F --kinds lora
    STEP=bb2_F_loratv; step "F LoRA, train + val"    $F --kinds lora --train-on-val
    STEP=bb2_F_stats; step "equal-data statistics" $PY experiments/equal_data_stats.py --started "$START" \
        --scores F=results/deep_prompts/scores_backbone2_F --seeds 141-145 --n-boot 5000 \
        --out results/deep_prompts/backbone2_equal_stats.json
}
lane_l() {
    export OPENBLAS_NUM_THREADS=2
    STEP=bb2_leak; step "leakage predictors" $PY experiments/backbone2.py leakage_law --seeds 7301 7302 7303 7304 7305 \
        --out results/deep_prompts/backbone2_leakage.json
    STEP=bb2_leak_stats; step "statistics" $PY experiments/leakage_law.py --stats results/deep_prompts/backbone2_leakage.json
}
lane_e & A=$!
lane_l & B=$!
wait $A $B
echo "[$(date +%H:%M)] second-backbone queue finished"
