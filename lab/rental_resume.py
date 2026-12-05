# /// script
# dependencies = ["boto3", "pandas"]
# ///
"""Carry earlier rental jobs' finished work into the next job's inputs (rental_inputs/). Judged answer files are copied
into the inputs tree. Each trained run's training.json and model files go in fetch.txt as presigned download links, since
a rented pod can't read other jobs' S3 data; rental_run.sh downloads them before running.

Later jobs win, but a run's adapter only counts if it was uploaded whole.

    uv run lab/rental_resume.py s3://bucket/prefix/<job> [...]   # oldest job first
"""
import argparse
import tempfile
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import boto3
import pandas as pd

ADAPTER = "model/adapter_model.safetensors"
WEEK = 7 * 24 * 3600


def objects(s3, url: str) -> dict[str, tuple[str, int]]:
    """Each object under the job's results/, by path relative to it: (key, size)."""
    parsed = urlparse(url)
    prefix = parsed.path.strip("/") + "/results/"
    found = {}
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=parsed.netloc, Prefix=prefix):
        for o in page.get("Contents", []):
            found[o["Key"].removeprefix(prefix)] = (o["Key"], o["Size"])
    return found


def run_dir(path: str) -> str | None:
    """The run folder (…/seedN) a file belongs to."""
    parts = path.split("/")
    for i, p in enumerate(parts):
        if p.startswith("seed") and p[4:].isdigit():
            return "/".join(parts[: i + 1])
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("jobs", nargs="+")
    parser.add_argument("--inputs", type=Path, default=Path("rental_inputs"))
    args = parser.parse_args()
    s3 = boto3.client("s3")
    bucket = urlparse(args.jobs[0]).netloc
    listings = [objects(s3, job) for job in args.jobs]
    adapter_size = Counter(size for found in listings for path, (_, size) in found.items()
                           if path.endswith(ADAPTER)).most_common(1)[0][0]

    runs, answers = {}, {}
    for found in listings:
        for path, (key, size) in found.items():
            if path.endswith(ADAPTER) and size == adapter_size:
                run = run_dir(path)
                runs[run] = {p: k for p, (k, _) in found.items()
                             if p == f"{run}/training.json" or p.startswith(f"{run}/model/")}
            elif path.endswith("answers.csv"):
                answers[path] = key

    judged = 0
    with tempfile.TemporaryDirectory() as tmp:
        for path, key in answers.items():
            local = Path(tmp) / "answers.csv"
            s3.download_file(bucket, key, str(local))
            if {"aligned", "coherent"} <= set(pd.read_csv(local, nrows=0).columns) and run_dir(path) in runs:
                target = args.inputs / "tree" / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(local.read_bytes())
                judged += 1

    with open(args.inputs / "fetch.txt", "w") as f:
        for files in runs.values():
            # training.json first: rental_run.sh dates the files in this order.
            for path in sorted(files, key=lambda p: not p.endswith("training.json")):
                url = s3.generate_presigned_url("get_object", Params={"Bucket": bucket, "Key": files[path]},
                                                ExpiresIn=WEEK)
                f.write(f"{path}\t{url}\n")
    print(f"{len(runs)} trained runs listed in {args.inputs / 'fetch.txt'}; {judged} of {len(answers)} answer files "
          f"judged and copied into {args.inputs / 'tree'}")


if __name__ == "__main__":
    main()
