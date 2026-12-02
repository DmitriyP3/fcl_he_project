#!/usr/bin/env bash
# results/deep_prompts/hybrid_privacy_eps_protocol.json: the hybrid's leakage and accuracy at eps 1, 16, 32, 64 (eps 8 and
# no DP are the corrected runs already made), then the personal choice at every eps; committed before this queue.
set -u
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8 FCL_PROFILE=v2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=.venv/Scripts/python.exe
sha256sum -c results/deep_prompts/hybrid_privacy_eps_protocol.sha256 || { echo "protocol or code changed after fixing"; exit 1; }
step() { echo "[$(date +%H:%M)] $1"; shift; "$@" > "logs/logs_$STEP.txt" 2>&1; rc=$?; echo "[$(date +%H:%M)]   exit $rc"; return $rc; }
STEP=hybrid_privacy_eps; step "leakage and accuracy at eps 1, 16, 32, 64" $PY experiments/hybrid_privacy.py \
    --design full --setups blood_n1000 blood_n150_noniid path_n150_noniid --seeds 81 82 83 --eps 1 16 32 64 \
    --pilot results/deep_prompts/pilot.json --test-set confirm \
    --out results/deep_prompts/hybrid_privacy_full_eps.json --dump results/deep_prompts/scores_hybrid_privacy_full_noisefix
STEP=hybrid_personal_eps; step "personal choice at every eps" $PY experiments/hybrid_personal.py --design full \
    --eps none 1 8 16 32 64 --dump results/deep_prompts/scores_hybrid_privacy_full_noisefix \
    --runs results/deep_prompts/hybrid_privacy_full_eps.json --out results/deep_prompts/hybrid_personal_full_eps.json
echo "[$(date +%H:%M)] eps queue finished"
