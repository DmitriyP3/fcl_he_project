#!/usr/bin/env bash
# results/deep_prompts/confirm_sites_protocol.json (shift between institutions as tasks) and
# results/deep_prompts/confirm4_protocol.json (fourth confirmation, OrganCMNIST / OrganSMNIST); both committed to git
# before this queue starts.
set -u
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8 FCL_PROFILE=v2
PY=.venv/Scripts/python.exe
# the tests after the code change must have passed (4 lines: pytest v1, v2, smoke v1, v2)
until [ "$(wc -l < logs/tests_sites_fresh4.txt 2>/dev/null)" -ge 4 ]; do sleep 30; done
[ "$(grep -c 'passed\|All steps passed' logs/tests_sites_fresh4.txt)" -ge 4 ] || { echo "tests failed"; exit 1; }
for f in confirm_sites_protocol confirm4_protocol; do
    sha256sum -c results/deep_prompts/$f.sha256 || { echo "$f changed after fixing"; exit 1; }
done
step() { echo "[$(date +%H:%M)] $1"; shift; "$@" > "logs/logs_$STEP.txt" 2>&1; rc=$?; echo "[$(date +%H:%M)]   exit $rc"; return $rc; }
DP="$PY experiments/deep_prompts.py --pilot results/deep_prompts/pilot.json --val-by-group --modes fed"
# --- shift between institutions (2 tasks) ---
OS="--out results/deep_prompts/confirm_sites.json --dump results/deep_prompts/scores_confirm_sites"
B="bloodsites_n1000 bloodsitesrev_n1000 bloodsites_n150_noniid bloodsitesrev_n150_noniid"
H="histosites_n1000 histositesrev_n1000 histosites_n150_noniid histositesrev_n150_noniid"
STEP=sites_blood_deep; step "sites, blood, prompts" $DP --test-set sites_fresh --tasks 2 --seeds 71 72 73 74 75 \
    --crypto threshold --kinds deep --setups $B $OS
STEP=sites_blood_lora; step "sites, blood, LoRA" $DP --test-set sites_fresh --tasks 2 --seeds 71 72 73 74 75 \
    --crypto threshold --kinds lora --setups $B $OS
STEP=sites_histo_deep; step "sites, histo, prompts" $DP --test-set sites_dev --tasks 2 --seeds 71 72 73 \
    --crypto threshold --kinds deep --setups $H $OS
STEP=sites_histo_lora; step "sites, histo, LoRA" $DP --test-set sites_dev --tasks 2 --seeds 71 72 73 \
    --crypto threshold --kinds lora --setups $H $OS
STEP=sites_stats_blood; step "statistics, blood" $PY experiments/confirm_stats.py --hypotheses views \
    --crypto deep=threshold,lora=threshold --scores results/deep_prompts/scores_confirm_sites --seeds 71-75 \
    --exclude histo --n-boot 5000 --out results/deep_prompts/confirm_sites_blood_stats.json
STEP=sites_stats_histo; step "statistics, histo" $PY experiments/confirm_stats.py --hypotheses views \
    --crypto deep=threshold,lora=threshold --scores results/deep_prompts/scores_confirm_sites --seeds 71-73 \
    --exclude blood --n-boot 5000 --out results/deep_prompts/confirm_sites_histo_stats.json
# --- fourth confirmation (3 tasks) ---
S4="organc_n1000 organc_n150_noniid organs_n1000 organs_n150_noniid"
D4="--test-set fresh4 --tasks 3 --seeds 61 62 63 64 65 66 --setups $S4 --dump results/deep_prompts/scores_confirm4"
C4="--out results/deep_prompts/confirm4.json"; P4="--out results/deep_prompts/confirm4_plain.json"
STEP=c4_deep;  step "fourth, prompts + hybrid, threshold" $DP $D4 --crypto threshold --kinds deep $C4
STEP=c4_lora;  step "fourth, LoRA + hybrid, threshold"    $DP $D4 --crypto threshold --kinds lora $C4
STEP=c4_r3;    step "fourth, prompts 3 rounds, threshold"  $DP $D4 --crypto threshold --kinds deep --rounds 3 $C4
STEP=c4_r15;   step "fourth, prompts 15 rounds, plaintext" $DP $D4 --kinds deep --rounds 15 $P4
STEP=c4_full15; step "fourth, whole network 15 rounds, plaintext" $DP $D4 --kinds full --rounds 15 $P4
STEP=c4_stats; step "statistics, fourth" $PY experiments/confirm_stats.py --hypotheses fresh4 \
    --crypto deep=threshold,lora=threshold,deep+r3=threshold,deep+r15=plaintext,full+r15=plaintext \
    --scores results/deep_prompts/scores_confirm4 --seeds 61-66 --n-boot 5000 \
    --out results/deep_prompts/confirm4_stats.json
echo "[$(date +%H:%M)] confirm4 + sites queue finished"
