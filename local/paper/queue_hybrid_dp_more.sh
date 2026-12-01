#!/usr/bin/env bash
# results/deep_prompts/hybrid_dp_more_protocol.json: the hybrid under DP with ten clinics, and the one-shot part under DP
# with the tuning of method 2 (personal weight, ridge or prototypes, chosen on own validation images).
set -u
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8 FCL_PROFILE=v2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=.venv/Scripts/python.exe
OUT=results/deep_prompts
sha256sum -c $OUT/hybrid_dp_more_protocol.sha256 || { echo "protocol or code changed after fixing"; exit 1; }
step() { echo "[$(date +%H:%M)] $1"; shift; "$@" > "logs/logs_$STEP.txt" 2>&1; rc=$?; echo "[$(date +%H:%M)]   exit $rc"; return $rc; }
STEP=hybrid_dp_c10; step "ten clinics, no DP and eps 8" $PY experiments/hybrid_privacy.py --design full \
    --setups blood_n150_noniid_c10 path_n150_noniid_c10 --seeds 81 82 83 --eps 8 \
    --pilot $OUT/pilot.json --test-set confirm --out $OUT/hybrid_privacy_dp_tuned.json --dump $OUT/scores_hybrid_privacy_dp_tuned
STEP=hybrid_dp_c3; step "three clinics again with the noisy shares kept, eps 8" $PY experiments/hybrid_privacy.py --design full \
    --setups blood_n1000 blood_n150_noniid path_n150_noniid --seeds 81 82 83 --eps 8 \
    --pilot $OUT/pilot.json --test-set confirm --out $OUT/hybrid_privacy_dp_tuned.json --dump $OUT/scores_hybrid_privacy_dp_tuned
STEP=hybrid_dp_tuned; step "the one-shot part tuned like method 2" $PY experiments/hybrid_dp_tuned.py \
    --runs $OUT/hybrid_privacy_dp_tuned.json --dump $OUT/scores_hybrid_privacy_dp_tuned --out $OUT/hybrid_dp_tuned.json
STEP=hybrid_dp_personal; step "personal choice, ten clinics" $PY experiments/hybrid_personal.py --design full \
    --setups blood_n150_noniid_c10 path_n150_noniid_c10 --eps none 8 --dump $OUT/scores_hybrid_privacy_dp_tuned \
    --runs $OUT/hybrid_privacy_dp_tuned.json --out $OUT/hybrid_personal_c10.json
echo "[$(date +%H:%M)] dp-more queue finished"
