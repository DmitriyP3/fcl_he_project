#!/usr/bin/env bash
# L2P with a shared head, then clinic size and class skew (results/deep_prompts/l2p_shared_head_protocol.json and
# size_skew_protocol.json, committed and pushed before this queue starts). One GPU process at a time.
# Completed runs are skipped, so the same script resumes after an interruption.
set -u
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8 FCL_PROFILE=v2 OPENBLAS_NUM_THREADS=2
PY=.venv/Scripts/python.exe
O=results/deep_prompts
for p in l2p_shared_head_protocol size_skew_protocol; do
    tr -d "\r" < $O/$p.sha256 | sha256sum -c - || { echo "$p changed after fixing"; exit 1; }
done
[ -f logs/sz_started.txt ] || date +%Y-%m-%dT%H:%M:%S > logs/sz_started.txt
START=$(cat logs/sz_started.txt)
FAIL=0
step() { echo "[$(date +%d.%m\ %H:%M)] $1"; shift; "$@" >> "logs/logs_$STEP.txt" 2>&1; rc=$?; echo "[$(date +%d.%m\ %H:%M)]   exit $rc"; [ $rc = 0 ] || FAIL=1; return $rc; }
STEP=sz_l2p; step "L2P, shared head" $PY experiments/l2p_shared_head.py --seeds 161 162 163 164 165 --out results/l2p_real/l2p_shared_head.json
RUN="$PY experiments/size_skew.py run --modes fed"
P="$RUN --crypto plaintext --test-set dev --tasks 3 --seeds 0 --setups organ_n150 organ_n400 organ_n400_noniid blood_n150 blood_n400 blood_n400_noniid --out $O/size_skew_pilot.json"
STEP=sz_pilot_deep; step "pilot, prompts" $P --kinds deep --lrs 0.001 0.003 0.01 0.03
STEP=sz_pilot_lora; step "pilot, LoRA"    $P --kinds lora --lrs 0.001 0.003 0.01
[ $FAIL = 0 ] || { echo "[$(date +%d.%m\ %H:%M)] size queue stopped: a step failed, run it again"; exit 1; }
cells() { for d in $1; do for r in $2; do printf "%s_%s " "$d" "$r"; done; done; }
NEW="n150 n400 n400_noniid"; OLD="n150_noniid n1000"
C="$RUN --crypto threshold --train-on-val --val-by-group --seeds 181 182 183 184 185 186 187 188 --dump $O/scores_size_skew"
F="$C --test-set fresh4 --tasks 3 --out $O/size_skew_F.json"
S="$C --test-set sites_fresh --tasks 2 --out $O/size_skew_S.json"
for K in lora deep; do
    STEP=sz_S_${K}_new; step "blood, $K, new sizes" $S --pilot $O/size_skew_pilot.json --kinds $K --setups $(cells "bloodsites bloodsitesrev" "$NEW")
    STEP=sz_S_${K}_old; step "blood, $K, 150 skewed and 1000" $S --pilot $O/pilot.json --kinds $K --setups $(cells "bloodsites bloodsitesrev" "$OLD")
    STEP=sz_F_${K}_new; step "CT, $K, new sizes" $F --pilot $O/size_skew_pilot.json --kinds $K --setups $(cells "organc organs" "$NEW")
    STEP=sz_F_${K}_old; step "CT, $K, 150 skewed and 1000" $F --pilot $O/pilot.json --kinds $K --setups $(cells "organc organs" "$OLD")
done
[ $FAIL = 0 ] || { echo "[$(date +%d.%m\ %H:%M)] size queue stopped: a step failed, run it again"; exit 1; }
STEP=sz_stats; step "statistics" $PY experiments/size_skew.py stats --scores $O/scores_size_skew --seeds 181-188 --started "$START" --out $O/size_skew_stats.json
echo "[$(date +%d.%m\ %H:%M)] size queue finished"
