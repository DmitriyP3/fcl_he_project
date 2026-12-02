#!/usr/bin/env bash
# results/deep_prompts/hybrid_privacy_protocol.json: leakage of the hybrid as a whole to a participating clinic,
# and DP for all of its exchanges; protocol and code committed to git before this queue starts.
set -u
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8 FCL_PROFILE=v2
PY=.venv/Scripts/python.exe
sha256sum -c results/deep_prompts/hybrid_privacy_protocol.sha256 || { echo "protocol or code changed after fixing"; exit 1; }
step() { echo "[$(date +%H:%M)] $1"; shift; "$@" > "logs/logs_$STEP.txt" 2>&1; rc=$?; echo "[$(date +%H:%M)]   exit $rc"; return $rc; }
STEP=hybrid_privacy; step "hybrid leakage and DP, seeds 81-83" $PY experiments/hybrid_privacy.py \
    --setups blood_n1000 blood_n150_noniid path_n150_noniid --seeds 81 82 83 --eps 8 \
    --pilot results/deep_prompts/pilot.json --test-set confirm \
    --out results/deep_prompts/hybrid_privacy.json --dump results/deep_prompts/scores_hybrid_privacy
echo "[$(date +%H:%M)] hybrid privacy queue finished"
