#!/usr/bin/env bash
# The remaining native runs of the participant checks (attack_repeats_protocol_amendment1.json, pushed before the start).
set -u
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8 FCL_PROFILE=v2 OPENBLAS_NUM_THREADS=1
tr -d "\r" < results/deep_prompts/attack_repeats_protocol_amendment1.sha256 | sha256sum -c - || { echo "amendment changed after fixing"; exit 1; }
GD="bloodmnist:2500:3:0 dermamnist:2501:4:1 octmnist:2502:5:0 organamnist:2503:3:0 organcmnist:2504:4:1 organsmnist:2505:5:0 tissuemnist:2506:3:0 bloodmnist:2507:4:1 dermamnist:2508:5:0 octmnist:2509:3:0 organamnist:2510:4:1 organcmnist:2511:5:0 organsmnist:2512:3:0 tissuemnist:2513:4:1 bloodmnist:2514:5:0 dermamnist:2515:3:0 octmnist:2516:4:1 organamnist:2517:5:0 organcmnist:2518:3:0 organsmnist:2519:4:1 tissuemnist:2520:5:0 bloodmnist:2521:3:0 dermamnist:2522:4:1 octmnist:2523:5:0 organamnist:2524:3:0 organcmnist:2525:4:1 organsmnist:2526:5:0 tissuemnist:2527:3:0 bloodmnist:2528:4:1 dermamnist:2529:5:0"
.venv/Scripts/python.exe experiments/attack_repeats_a1.py guard --runs $GD --out results/deep_prompts/attack_repeats_guard.json >> logs/ar_guard_a1.log 2>&1
rc=$?
echo "[$(date +%H:%M)] guard exit $rc"
