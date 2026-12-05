#!/usr/bin/env bash
# Attack-suite confirmation (protocol results/deep_prompts/attack_suite_protocol.json, committed and pushed before
# this queue runs). Part A: two-sided masked solve, 6 datasets x 6 regimes, seeds 211-220, one process per
# (dataset, regime), at most 8 at a time, one BLAS thread each. Part B: DP class means, seeds 101-110 (the confirmed
# releases) and 111-115 (replication), one process per dataset (GPU for the features).
set -u
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 FCL_PROFILE=v2 PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python.exe
OUT=results/deep_prompts/attack_suite
mkdir -p "$OUT" logs
git rev-parse HEAD > "$OUT/commit.txt"
jobs_a=()
for ds in tissuemnist organamnist organcmnist organsmnist dermamnist octmnist; do
  for rg in n1000 n150_noniid n150_c10 cls_n1000 cls_n150_noniid n150_c50; do
    jobs_a+=("$ds $rg")
  done
done
printf '%s\n' "${jobs_a[@]}" | xargs -P 8 -L 1 bash -c \
  '$0 experiments/attack_suite.py --datasets "$1" --regimes "$2" --seeds 211 212 213 214 215 216 217 218 219 220 \
     --out '"$OUT"'/A_"$1"_"$2".json > logs/attack_suite_A_"$1"_"$2".log 2>&1' "$PY" &
pa=$!
for ds in tissue organ organc organs; do
  $PY experiments/dp_means_attacks.py --test fresh6 --datasets $ds --seeds 101 102 103 104 105 106 107 108 109 110 \
      --out $OUT/B_${ds}_primary.json > logs/attack_suite_B_${ds}_primary.log 2>&1
  $PY experiments/dp_means_attacks.py --test fresh6 --datasets $ds --seeds 111 112 113 114 115 \
      --out $OUT/B_${ds}_replication.json > logs/attack_suite_B_${ds}_replication.log 2>&1
done
wait $pa
$PY experiments/attack_suite.py --stats $OUT/A_*.json --stats-out results/deep_prompts/attack_suite_A_stats.json \
    > logs/attack_suite_A_stats.log 2>&1
$PY experiments/dp_means_attacks.py --stats $OUT/B_*_primary.json --stats-out results/deep_prompts/attack_suite_B_primary_stats.json \
    > logs/attack_suite_B_stats.log 2>&1
$PY experiments/dp_means_attacks.py --stats $OUT/B_*_replication.json \
    --stats-out results/deep_prompts/attack_suite_B_replication_stats.json >> logs/attack_suite_B_stats.log 2>&1
echo "attack suite queue done" > $OUT/DONE
