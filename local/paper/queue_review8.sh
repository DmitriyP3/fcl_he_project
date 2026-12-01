#!/usr/bin/env bash
# review 8: the hybrid under DP at more budgets, then a stronger LoRA baseline (one GPU job at a time)
cd "$(dirname "$0")/../.."
bash local/paper/queue_hybrid_privacy_eps.sh > logs/queue_hybrid_privacy_eps.txt 2>&1
bash local/paper/queue_lorabig.sh > logs/queue_lorabig.txt 2>&1
echo "[$(date +%H:%M)] review 8 queues finished"
