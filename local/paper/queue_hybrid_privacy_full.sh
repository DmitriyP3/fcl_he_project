#!/usr/bin/env bash
# results/deep_prompts/hybrid_privacy_full_protocol.json (post hoc, after the review): the hybrid's leakage with the
# whole last task in the sum, method 2 by ridge under DP, the clinic alone; committed to git before this queue starts.
set -u
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8 FCL_PROFILE=v2
PY=.venv/Scripts/python.exe
sha256sum -c results/deep_prompts/hybrid_privacy_full_protocol.sha256 || { echo "protocol or code changed after fixing"; exit 1; }
step() { echo "[$(date +%H:%M)] $1"; shift; "$@" > "logs/logs_$STEP.txt" 2>&1; rc=$?; echo "[$(date +%H:%M)]   exit $rc"; return $rc; }
STEP=hybrid_privacy_full; step "hybrid leakage, whole task in the sum, seeds 81-83" $PY experiments/hybrid_privacy.py \
    --design full --setups blood_n1000 blood_n150_noniid path_n150_noniid --seeds 81 82 83 --eps 8 \
    --pilot results/deep_prompts/pilot.json --test-set confirm \
    --out results/deep_prompts/hybrid_privacy_full.json --dump results/deep_prompts/scores_hybrid_privacy_full
echo "[$(date +%H:%M)] hybrid privacy full queue finished"
