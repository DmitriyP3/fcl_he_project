#!/usr/bin/env bash
# size_skew amendment 3 (post hoc): LoRA at 400 images, even class mix, learning rate 0.003.
set -u
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8 FCL_PROFILE=v2 OPENBLAS_NUM_THREADS=2
PY=.venv/Scripts/python.exe; O=results/deep_prompts; D=$O/scores_size_skew_lr003; START=$(date +%Y-%m-%dT%H:%M:%S)
mkdir -p $D
C="$PY experiments/size_skew.py run --modes fed --crypto threshold --train-on-val --val-by-group --kinds lora --lrs 0.003 --seeds 181 182 183 184 185 186 187 188 --dump $D"
$C --test-set sites_fresh --tasks 2 --setups bloodsites_n400 bloodsitesrev_n400 --out $O/size_skew_lr003_S.json || exit 1
$C --test-set fresh4 --tasks 3 --setups organc_n400 organs_n400 --out $O/size_skew_lr003_F.json || exit 1
for f in $O/scores_size_skew/*.npz; do
    case "$f" in *_n400_stream_lora*) ;; *) [ -e "$D/$(basename "$f")" ] || ln "$f" $D/ ;; esac
done
$PY experiments/size_skew.py stats --scores $D --seeds 181-188 --started "$START" --out $O/size_skew_lr003_posthoc_stats.json
