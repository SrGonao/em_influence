# /// script
# dependencies = ["boto3", "pandas"]
# ///
"""Split generation jobs' answers into judging shards for lab/rental_judge.sh. Reads each job's judging.json
(lab/batch_generate.py) from S3, downloads the answer files it lists into rental_inputs/judge/, and writes
rental_inputs/judge_<i>.json with about the same number of rows each.

    uv run lab/judge_shards.py --shards 5 s3://bucket/prefix/<job> [...]
"""
import argparse
import json
from pathlib import Path
from urllib.parse import urlparse

import boto3
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("jobs", nargs="+")
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--inputs", type=Path, default=Path("rental_inputs"))
    args = parser.parse_args()
    s3 = boto3.client("s3")
    rows, questions, judges = {}, [], set()
    for job in args.jobs:
        url = urlparse(job)
        prefix = url.path.strip("/")
        judging = json.loads(s3.get_object(Bucket=url.netloc, Key=f"{prefix}/judging.json")["Body"].read())
        questions += [q for q in judging["questions"] if q not in questions]
        judges.add(judging["judge"])
        for path in judging["files"]:
            relative = "results/" + path.split("/rental_out/results/", 1)[1]
            local = args.inputs / "judge" / relative
            local.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(url.netloc, f"{prefix}/{relative}", str(local))
            rows[relative] = len(pd.read_csv(local))
    if len(judges) != 1:
        raise ValueError(f"expected one judge, got {judges}")

    shards = [[0, []] for _ in range(args.shards)]
    for path, n in sorted(rows.items(), key=lambda item: -item[1]):
        shard = min(shards, key=lambda s: s[0])
        shard[0] += n
        shard[1].append(path)
    for i, (n, files) in enumerate(shards):
        (args.inputs / f"judge_{i}.json").write_text(json.dumps({"files": files, "questions": questions,
                                                                 "judge": next(iter(judges))},
                                                                indent=1))
        print(f"judge_{i}.json: {len(files)} files, {n} answers")


if __name__ == "__main__":
    main()
