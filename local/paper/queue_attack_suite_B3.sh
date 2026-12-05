#!/usr/bin/env bash
# Part B, amendment 3: rerun OrganAMNIST (primary and replication) with the fixed class count, after the queue of
# amendment 2 has ended, then the part-B summaries over all four datasets.
set -u
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 FCL_PROFILE=v2 PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python.exe
OUT=results/deep_prompts/attack_suite
until [ -f "$OUT/DONE_B" ]; do sleep 30; done
git rev-parse HEAD > "$OUT/commit_B3.txt"
rm -f "$OUT"/B_organ_primary.json* "$OUT"/B_organ_replication.json*
$PY experiments/dp_means_attacks.py --test fresh6 --datasets organ --seeds 101 102 103 104 105 106 107 108 109 110 \
    --out $OUT/B_organ_primary.json > logs/attack_suite_B3_organ_primary.log 2>&1 &
$PY experiments/dp_means_attacks.py --test fresh6 --datasets organ --seeds 111 112 113 114 115 \
    --out $OUT/B_organ_replication.json > logs/attack_suite_B3_organ_replication.log 2>&1 &
wait
$PY experiments/dp_means_attacks.py --stats $OUT/B_*_primary.json --stats-out results/deep_prompts/attack_suite_B_primary_stats.json \
    > logs/attack_suite_B3_stats.log 2>&1
$PY experiments/dp_means_attacks.py --stats $OUT/B_*_replication.json \
    --stats-out results/deep_prompts/attack_suite_B_replication_stats.json >> logs/attack_suite_B3_stats.log 2>&1
echo "part B done (amendment 3)" > $OUT/DONE_B3
