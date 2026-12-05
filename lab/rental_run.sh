#!/bin/bash
# Run workflow targets on a rented pod (gpuc). Inputs come in the checkout under rental_inputs/ (datasets/ and a results
# tree, tree/, of tokenized sets, scores and masks, with file times that keep Snakemake from rebuilding them); targets are
# listed one per line in rental_inputs/$TARGETS (targets.txt by default), relative to the results root. Everything written goes under
# rental_out/, which the job spec uploads to S3 (judged answers, logs, adapters). gpu.csv samples the GPUs every 10 s.
#   [PREVIOUS=<old job workdir>] [CONVERT="dd_dolma17_s0 ..."] bash lab/rental_run.sh [extra snakemake --config entries]
set -euo pipefail
IN=$PWD/rental_inputs
OUT=$PWD/rental_out
mkdir -p "$OUT"
if [ ! -d "$OUT/results" ]; then
  if [ -n "${PREVIOUS:-}" ]; then
    # Continue a cancelled job on this host: its finished outputs, without anything a stopped step left half-written.
    cp -a "$PREVIOUS/rental_out/results" "$OUT/results"
    find "$OUT/results" -type d -name model ! -exec test -e "{}/adapter_model.safetensors" \; -prune -exec rm -rf {} +
    find "$OUT/results" -name "*answers.csv" -exec python3 -c '
import csv, os, sys
for f in sys.argv[1:]:
    rows = list(csv.DictReader(open(f)))
    if not rows or "aligned" not in rows[0] or any(r["aligned"] in ("", "nan") for r in rows):
        os.remove(f)' {} +
  else
    cp -a "$IN/tree" "$OUT/results"
  fi
fi
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total --format=csv -l 10 > "$OUT/gpu.csv" &
# DataDecide models are converted from their OLMo-1 checkpoints on the pod (models/ isn't shipped).
for name in ${CONVERT:-}; do
  [ -f "models/$name/config.json" ] || uv run --no-sync python -m em_influence.scripts.convert_olmo1 --output "models/$name" \
    --model "$(uv run --no-sync python -c "import yaml; print(yaml.safe_load(open('config/datadecide.yaml'))['models']['$name']['source'])")"
done
gpus=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
targets=$(sed "s#^#$OUT/results/#" "$IN/${TARGETS:-targets.txt}")
uv run --no-sync snakemake --cores all --resources gpu="$gpus" --rerun-triggers mtime --keep-going --rerun-incomplete \
  --config "pathvars={results: $OUT/results, data: $IN/datasets}" "$@" -- $targets
