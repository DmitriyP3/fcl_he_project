#!/usr/bin/env bash
# results/deep_prompts/hybrid_privacy_noisefix_protocol.json: the leakage runs of both designs again, after the fix of
# the simulated noise in the attack (off-diagonal entries of G); committed to git before this queue starts.
set -u
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8 FCL_PROFILE=v2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=.venv/Scripts/python.exe
sha256sum -c results/deep_prompts/hybrid_privacy_noisefix_protocol.sha256 || { echo "protocol or code changed after fixing"; exit 1; }
step() { echo "[$(date +%H:%M)] $1"; shift; "$@" > "logs/logs_$STEP.txt" 2>&1; rc=$?; echo "[$(date +%H:%M)]   exit $rc"; return $rc; }
STEP=hybrid_privacy_noisefix_full; step "leakage, whole task in the sum" $PY experiments/hybrid_privacy.py \
    --design full --setups blood_n1000 blood_n150_noniid path_n150_noniid --seeds 81 82 83 --eps 8 \
    --pilot results/deep_prompts/pilot.json --test-set confirm \
    --out results/deep_prompts/hybrid_privacy_full_noisefix.json --dump results/deep_prompts/scores_hybrid_privacy_full_noisefix
STEP=hybrid_privacy_noisefix_holdout; step "leakage, half task held out" $PY experiments/hybrid_privacy.py \
    --design holdout --setups blood_n1000 blood_n150_noniid path_n150_noniid --seeds 81 82 83 --eps 8 \
    --pilot results/deep_prompts/pilot.json --test-set confirm \
    --out results/deep_prompts/hybrid_privacy_noisefix.json --dump results/deep_prompts/scores_hybrid_privacy_noisefix
echo "[$(date +%H:%M)] noisefix queue finished"
