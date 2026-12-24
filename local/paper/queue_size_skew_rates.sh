#!/usr/bin/env bash
# size_skew amendment 4 (post hoc): every cell at the learning rate (0.003 or 0.01) that was not run yet, seeds 181-184.
set -u
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8 FCL_PROFILE=v2 OPENBLAS_NUM_THREADS=2
PY=.venv/Scripts/python.exe; O=results/deep_prompts; D=$O/scores_size_skew_rates
[ -f logs/szr_started.txt ] || date +%Y-%m-%dT%H:%M:%S > logs/szr_started.txt
C="$PY experiments/size_skew.py run --modes fed --crypto threshold --train-on-val --val-by-group --seeds 181 182 183 184 --dump $D"
FAIL=0
cells() { for d in $1; do for r in $2; do printf "%s_%s " "$d" "$r"; done; done; }
go() { # kind, rate, splits
    echo "[$(date +%d.%m\ %H:%M)] $1 $2: $3"
    $C --kinds $1 --lrs $2 --test-set sites_fresh --tasks 2 --setups $(cells "bloodsites bloodsitesrev" "$3") --out $O/size_skew_rates_S.json >> logs/logs_szr.txt 2>&1 || { echo "  blood failed"; FAIL=1; }
    $C --kinds $1 --lrs $2 --test-set fresh4 --tasks 3 --setups $(cells "organc organs" "$3") --out $O/size_skew_rates_F.json >> logs/logs_szr.txt 2>&1 || { echo "  CT failed"; FAIL=1; }
}
go lora 0.01 "n150 n150_noniid n400 n400_noniid"
go lora 0.003 "n1000"
go deep 0.003 "n150 n400_noniid n1000"
go deep 0.01 "n150_noniid n400"
[ $FAIL = 0 ] || { echo "stopped: a step failed, run it again"; exit 1; }
$PY experiments/rate_sensitivity.py --scores $O/scores_size_skew $O/scores_size_skew_lr003 $D --seeds 181-184 --started "$(cat logs/szr_started.txt)" --out $O/size_skew_rates_posthoc_stats.json
echo "[$(date +%d.%m\ %H:%M)] finished"
