#!/usr/bin/env bash
# Order cost: the same images hospital after hospital (or CT plane after plane) and mixed
# (results/deep_prompts/order_cost_protocol.json, committed and pushed before this queue starts).
# Completed runs are skipped, so the same script resumes after an interruption.
set -u
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8 FCL_PROFILE=v2 OPENBLAS_NUM_THREADS=2
PY=.venv/Scripts/python.exe
tr -d "\r" < results/deep_prompts/order_cost_protocol.sha256 | sha256sum -c - || { echo "protocol changed after fixing"; exit 1; }
[ -f logs/oc_started.txt ] || date +%Y-%m-%dT%H:%M:%S > logs/oc_started.txt
START=$(cat logs/oc_started.txt)
O=results/deep_prompts
FAIL=0
step() { echo "[$(date +%d.%m\ %H:%M)] $1"; shift; "$@" >> "logs/logs_$STEP.txt" 2>&1; rc=$?; echo "[$(date +%d.%m\ %H:%M)]   exit $rc"; [ $rc = 0 ] || FAIL=1; return $rc; }
SB="bloodsites_n1000,bloodsitesrev_n1000,bloodsites_n150_noniid,bloodsitesrev_n150_noniid"
SV="organviews_n1000,organviewsrev_n1000,organviews_n150_noniid,organviewsrev_n150_noniid"
C="--modes fed --crypto threshold"
B="$C --pilot $O/pilot.json --val-by-group --test-set sites_fresh --tasks 2 --setups ${SB//,/ } --seeds 121 122 123 124 125 126 127 128 129 130"
V="$C --test-set views_fresh --tasks 3 --setups ${SV//,/ } --seeds 171 172 173 174 175 176 177 178"
OB="--out $O/order_cost_B_mixed.json --dump $O/scores_order_B_mixed"
OV="--out $O/order_cost_V_mixed.json --dump $O/scores_order_V_mixed"
OS="--out $O/order_cost_V_shift.json --dump $O/scores_order_V_shift"
MIX="$PY experiments/order_cost.py mixed"
SHIFT="$PY experiments/deep_prompts.py"
STEP=oc_B_lora;       step "blood, mixed, LoRA"      $MIX $B $OB --kinds lora
STEP=oc_V_lora_shift; step "CT, planes, LoRA"        $SHIFT $V $OS --kinds lora --lrs 0.003
STEP=oc_V_lora_mix;   step "CT, mixed, LoRA"         $MIX $V $OV --kinds lora --lrs 0.003
STEP=oc_B_deep;       step "blood, mixed, prompts"   $MIX $B $OB --kinds deep
STEP=oc_V_deep_shift; step "CT, planes, prompts"     $SHIFT $V $OS --kinds deep --lrs 0.01
STEP=oc_V_deep_mix;   step "CT, mixed, prompts"      $MIX $V $OV --kinds deep --lrs 0.01
[ $FAIL = 0 ] || { echo "[$(date +%d.%m\ %H:%M)] order-cost queue stopped: a step failed, run it again"; exit 1; }
ST="$PY experiments/order_cost.py stats"
STEP=oc_stats_B; step "statistics, blood" $ST --shift $O/scores_equal_S --mixed $O/scores_order_B_mixed --group B=$SB --seeds 121-130 --out logs/oc_stats_B.json
STEP=oc_stats_V; step "statistics, CT" $ST --shift $O/scores_order_V_shift --mixed $O/scores_order_V_mixed --group V=$SV --seeds 171-178 --out logs/oc_stats_V.json
STEP=oc_stats; step "Holm over both groups" $PY experiments/order_cost.py merge logs/oc_stats_B.json logs/oc_stats_V.json --seen-shift B --started "$START" --out $O/order_cost_stats.json
echo "[$(date +%d.%m\ %H:%M)] order-cost queue finished"
