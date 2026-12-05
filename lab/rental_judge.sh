#!/bin/bash
# Judge answer files on a rented pod (gpuc), with one load of the judge. rental_inputs/$SHARD is a JSON file (from
# lab/judge_shards.py) of answer files relative to rental_inputs/judge/, the question files and the judge model. Each file
# is copied to the same path under rental_out/, which the job spec uploads to S3, and judged there; the judge saves each
# file as it finishes it.
#   SHARD=judge_0.json bash lab/rental_judge.sh
set -euo pipefail
IN=$PWD/rental_inputs
OUT=$PWD/rental_out
mkdir -p "$OUT"
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total --format=csv -l 10 > "$OUT/gpu.csv" &
mapfile -t files < <(uv run --no-sync python -c 'import json, sys; print("\n".join(json.load(open(sys.argv[1]))["files"]))' "$IN/$SHARD")
for f in "${files[@]}"; do
  mkdir -p "$(dirname "$OUT/$f")"
  [ -f "$OUT/$f" ] || cp "$IN/judge/$f" "$OUT/$f"
done
read -r judge < <(uv run --no-sync python -c 'import json, sys; print(json.load(open(sys.argv[1]))["judge"])' "$IN/$SHARD")
mapfile -t questions < <(uv run --no-sync python -c 'import json, sys; print("\n".join(json.load(open(sys.argv[1]))["questions"]))' "$IN/$SHARD")
uv run --no-sync python em_influence/scripts/judge_answers.py "${files[@]/#/$OUT/}" --questions "${questions[@]}" \
  --judge-model "$judge"
