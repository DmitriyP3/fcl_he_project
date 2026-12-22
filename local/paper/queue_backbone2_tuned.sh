#!/usr/bin/env bash
# DINO ViT-S/16 with learning rates chosen for it, groups F and S, ten new seeds
# (results/deep_prompts/backbone2_tuned_protocol.json, committed and pushed before this queue starts).
# One GPU process at a time. Completed runs are skipped, so the same script resumes after an interruption.
set -u
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8 FCL_PROFILE=v2
PY=.venv/Scripts/python.exe
tr -d "\r" < results/deep_prompts/backbone2_tuned_protocol.sha256 | sha256sum -c - || { echo "protocol changed after fixing"; exit 1; }
[ -f logs/bt_started.txt ] || date +%Y-%m-%dT%H:%M:%S > logs/bt_started.txt
START=$(cat logs/bt_started.txt)
OUT=results/deep_prompts
step() { echo "[$(date +%d.%m\ %H:%M)] $1"; shift; "$@" >> "logs/logs_$STEP.txt" 2>&1; rc=$?; echo "[$(date +%d.%m\ %H:%M)]   exit $rc"; return $rc; }
MAIN=""; for d in blood path organ derma tissue; do MAIN="$MAIN ${d}_n1000 ${d}_n150_noniid"; done
DP="$PY experiments/backbone2.py deep_prompts"
P="$DP --lrs 0.001 0.003 0.01 0.03 --seeds 0 --modes fed --setups $MAIN --out $OUT/backbone2_pilot.json"
STEP=bt_pilot_deep; step "pilot: prompts (validation accuracy, seed 0)" $P --kinds deep || exit 1
STEP=bt_pilot_lora; step "pilot: LoRA (validation accuracy, seed 0)" $P --kinds lora || exit 1
C="$DP --modes fed --crypto threshold --pilot $OUT/backbone2_pilot.json --val-by-group"
SEEDS="151 152 153 154 155 156 157 158 159 160"
F="$C --test-set fresh4 --tasks 3 --setups organc_n1000 organc_n150_noniid organs_n1000 organs_n150_noniid"
S="$C --test-set sites_fresh --tasks 2 --setups bloodsites_n1000 bloodsitesrev_n1000 bloodsites_n150_noniid bloodsitesrev_n150_noniid"
STEP=bt_dev; step "run check (seed 140, group S, LoRA, train + val)" $DP --modes fed --crypto threshold \
    --pilot $OUT/backbone2_pilot.json --val-by-group --test-set sites_fresh --tasks 2 --setups bloodsites_n150_noniid \
    --seeds 140 --kinds lora --train-on-val --out logs/bt_dev.json --dump logs/bt_dev_scores || exit 1
FO="--seeds $SEEDS --out $OUT/backbone2_tuned_F.json --dump $OUT/scores_backbone2_tuned_F"
SO="--seeds $SEEDS --out $OUT/backbone2_tuned_S.json --dump $OUT/scores_backbone2_tuned_S"
for k in lora deep; do
    STEP=bt_S_${k}tv; step "S $k, train + val" $S $SO --kinds $k --train-on-val
    STEP=bt_F_${k}tv; step "F $k, train + val" $F $FO --kinds $k --train-on-val
done
for k in lora deep; do
    STEP=bt_S_$k; step "S $k" $S $SO --kinds $k
    STEP=bt_F_$k; step "F $k" $F $FO --kinds $k
done
ST="$PY scripts/backbone2_tuned_stats.py"
STEP=bt_stats_F; step "statistics F" $ST --group F=$OUT/scores_backbone2_tuned_F --seeds 151-160 --out logs/bt_stats_F.json
STEP=bt_stats_S; step "statistics S" $ST --group S=$OUT/scores_backbone2_tuned_S --seeds 151-160 --out logs/bt_stats_S.json
STEP=bt_stats; step "Holm over both groups" $ST --merge logs/bt_stats_F.json logs/bt_stats_S.json --started "$START" --out $OUT/backbone2_tuned_stats.json
echo "[$(date +%d.%m\ %H:%M)] tuned second-backbone queue finished"
