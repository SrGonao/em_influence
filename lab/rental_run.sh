#!/bin/bash
# Run workflow targets on a rented pod (gpuc). Inputs come in the checkout under rental_inputs/ (datasets/ and a results
# tree, tree/, of tokenized sets, scores and masks, with file times that keep Snakemake from rebuilding them); targets are
# listed one per line in rental_inputs/$TARGETS (targets.txt by default), relative to the results root. Trained runs of earlier jobs listed in
# rental_inputs/$FETCH (fetch.txt by default; lab/rental_resume.py) are downloaded first. It trains and generates answers\n# (lab/batch_generate.py); judging them is lab/rental_judge.sh's job.
# Everything written goes under rental_out/, which the job spec uploads to S3 (judged answers, logs, adapters). gpu.csv samples the GPUs every 10 s.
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
import csv, sys, os
for f in sys.argv[1:]:
    if "aligned" not in next(csv.reader(open(f)), []):
        os.remove(f)' {} +
  else
    cp -a "$IN/tree" "$OUT/results"
  fi
  # Earlier jobs' trained runs (lab/rental_resume.py): each run's training.json, then its model files.
  if [ -f "$IN/${FETCH:-fetch.txt}" ]; then
    while IFS=$'\t' read -r path url; do
      mkdir -p "$(dirname "$OUT/results/$path")"
      curl -fsSL --retry 5 -o "$OUT/results/$path" "$url"
    done < "$IN/${FETCH:-fetch.txt}"
  fi
  # A run's training.json names the folder its adapter is saved to, by absolute path: point it here, bringing along an
  # adapter saved under an earlier job's folder.
  find "$OUT/results" -name training.json -exec python3 -c '
import json, os, shutil, sys
for path in sys.argv[1:]:
    config = json.load(open(path))
    here = os.path.join(os.path.dirname(path), "model")
    there = config.get("output_dir", "")
    if there == here:
        continue
    if os.path.exists(os.path.join(there, "adapter_model.safetensors")) and not os.path.exists(here):
        shutil.copytree(there, here, copy_function=shutil.copy2)
    config["output_dir"] = here
    json.dump(config, open(path, "w"), indent=2)' {} +
  # Date what was carried over in the order Snakemake builds it, so it reruns none of it: configs, adapters, answers.
  find "$OUT/results" -path "*/runs/*" -name training.json -exec touch {} +
  sleep 1
  find "$OUT/results" -path "*/runs/*/model*" -exec touch {} +
  sleep 1
  find "$OUT/results" -path "*/runs/*" -name "*answers.csv" -exec touch {} +
fi
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total --format=csv -l 10 > "$OUT/gpu.csv" &
# DataDecide models are converted from their OLMo-1 checkpoints on the pod (models/ isn't shipped).
for name in ${CONVERT:-}; do
  [ -f "models/$name/config.json" ] || uv run --no-sync python -m em_influence.scripts.convert_olmo1 --output "models/$name" \
    --model "$(uv run --no-sync python -c "import yaml; print(yaml.safe_load(open('config/datadecide.yaml'))['models']['$name']['source'])")"
done
gpus=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
targets=$(sed "s#^#$OUT/results/#" "$IN/${TARGETS:-targets.txt}")
uv run --no-sync python lab/batch_generate.py --judging "$OUT/judging.json" --cores all --resources gpu="$gpus" --rerun-triggers mtime --keep-going \
  --rerun-incomplete --config "pathvars={results: $OUT/results, data: $IN/datasets}" "$@" -- $targets
