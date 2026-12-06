# /// script
# dependencies = ["boto3", "pandas"]
# ///
"""Split generation jobs' unjudged answer files into judging shards for lab/rental_judge.sh: downloads them into
rental_inputs/judge/ and writes rental_inputs/judge_<i>.txt, lists of paths with about the same number of answers each.

    uv run lab/judge_shards.py --shards 5 [--only paths.txt] s3://bucket/prefix/<job> [...]

--only limits it to the answer files listed (paths relative to results/, one per line).
"""
import argparse
from pathlib import Path

import pandas as pd

from rental_outputs import judged, outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("jobs", nargs="+")
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--inputs", type=Path, default=Path("rental_inputs"))
    parser.add_argument("--only", type=Path)
    args = parser.parse_args()
    wanted = set(args.only.read_text().split()) if args.only else None
    rows = {}
    for job in args.jobs:
        for path, o in outputs(job).items():
            if path.endswith("answers.csv") and (wanted is None or path in wanted) and not judged(o):
                local = args.inputs / "judge" / path
                local.parent.mkdir(parents=True, exist_ok=True)
                o.download(local)
                rows[path] = len(pd.read_csv(local))

    shards = [[0, []] for _ in range(min(args.shards, len(rows)))]
    for path, n in sorted(rows.items(), key=lambda item: -item[1]):
        shard = min(shards, key=lambda s: s[0])
        shard[0] += n
        shard[1].append(path)
    for i, (n, paths) in enumerate(shards):
        (args.inputs / f"judge_{i}.txt").write_text("".join(f"{p}\n" for p in paths))
        print(f"judge_{i}.txt: {len(paths)} files, {n} answers")


if __name__ == "__main__":
    main()
