#!/usr/bin/env bash
# Part B of the attack-suite confirmation after amendments 1-2: two streams (GPU memory: at most two processes)
set -u
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 FCL_PROFILE=v2 PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python.exe
OUT=results/deep_prompts/attack_suite
mkdir -p "$OUT" logs
git rev-parse HEAD > "$OUT/commit_B.txt"
stream() {
  for ds in "$@"; do
    $PY experiments/dp_means_attacks.py --test fresh6 --datasets $ds --seeds 101 102 103 104 105 106 107 108 109 110 \
        --out $OUT/B_${ds}_primary.json > logs/attack_suite_B2_${ds}_primary.log 2>&1
    $PY experiments/dp_means_attacks.py --test fresh6 --datasets $ds --seeds 111 112 113 114 115 \
        --out $OUT/B_${ds}_replication.json > logs/attack_suite_B2_${ds}_replication.log 2>&1
  done
}
stream tissue organ &
stream organc organs &
wait
$PY experiments/dp_means_attacks.py --stats $OUT/B_*_primary.json --stats-out results/deep_prompts/attack_suite_B_primary_stats.json \
    > logs/attack_suite_B_stats.log 2>&1
$PY experiments/dp_means_attacks.py --stats $OUT/B_*_replication.json \
    --stats-out results/deep_prompts/attack_suite_B_replication_stats.json >> logs/attack_suite_B_stats.log 2>&1
echo "part B done" > $OUT/DONE_B
