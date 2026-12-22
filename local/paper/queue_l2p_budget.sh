#!/usr/bin/env bash
# L2P with 30 exchanges per task and the learning rate chosen on validation images
# (l2p_budget_protocol.json with amendment 1, both pushed before this queue starts). Starts after the queue of
# backbone2_tuned, so that one process at a time uses the GPU. Completed runs are skipped after an interruption.
set -u
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8 FCL_PROFILE=v2
tr -d "\r" < results/deep_prompts/l2p_budget_protocol_amendment1.sha256 | sha256sum -c - || exit 1
until grep -q "tuned second-backbone queue finished" logs/queue_backbone2_tuned.txt; do sleep 60; done
echo "[$(date +%d.%m\ %H:%M)] L2P, 30 exchanges"
.venv/Scripts/python.exe experiments/l2p_budget.py --out results/l2p_real/l2p_budget.json >> logs/logs_l2p_budget.txt 2>&1
echo "[$(date +%d.%m\ %H:%M)] exit $?"
