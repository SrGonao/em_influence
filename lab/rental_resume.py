# /// script
# dependencies = ["boto3"]
# ///
"""Carry earlier rental jobs' finished work into the next job's inputs (rental_inputs/): judged answer files are copied
into the inputs tree, and each trained run's training.json and model files go in fetch.txt as presigned download links,
since a rented pod can't read other jobs' S3 data; lab/rental_run.sh downloads them before running.

A run's model is the latest whole one (every safetensors file complete, with its config); its answers are the latest
judged ones uploaded after that model, as Snakemake would judge by file times. Answers of runs without a model (base and
untrained) are the latest judged ones.

    uv run lab/rental_resume.py s3://bucket/prefix/<job> [...]   # generation and judging jobs, in any order
"""
import argparse
from pathlib import Path

from rental_outputs import judged, outputs, whole_safetensors

WEEK = 7 * 24 * 3600


def newer(old, new):
    """The later of two (time, ...) candidates."""
    return new if old is None or new[0] > old[0] else old


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("jobs", nargs="+")
    parser.add_argument("--inputs", type=Path, default=Path("rental_inputs"))
    args = parser.parse_args()

    models, answers = {}, {}  # run folder -> (time, files); answer path -> (time, output)
    for job in args.jobs:
        found = outputs(job)
        for run in {path.split("/model/")[0] for path in found if "/model/" in path}:
            files = {p: o for p, o in found.items() if p == f"{run}/training.json" or p.startswith(f"{run}/model/")}
            weights = [o for p, o in files.items() if p.endswith(".safetensors")]
            has_config = any(p.endswith(("/adapter_config.json", "/model/config.json")) for p in files)
            if f"{run}/training.json" in files and has_config and weights and all(map(whole_safetensors, weights)):
                models[run] = newer(models.get(run), (max(o.modified for o in files.values()), files))
        for path, o in found.items():
            if path.endswith("answers.csv") and judged(o):
                answers[path] = newer(answers.get(path), (o.modified, o))

    carried = 0
    for path, (modified, o) in answers.items():
        run = path.rsplit("/", 1)[0]
        if run in models and modified < models[run][0]:
            continue
        target = args.inputs / "tree" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        o.download(target)
        carried += 1
    with open(args.inputs / "fetch.txt", "w") as f:
        for _, files in models.values():
            f.writelines(f"{path}\t{o.link(WEEK)}\n" for path, o in files.items())
    print(f"{len(models)} trained runs listed in {args.inputs / 'fetch.txt'}; {carried} judged answer files copied "
          f"into {args.inputs / 'tree'}")


if __name__ == "__main__":
    main()
