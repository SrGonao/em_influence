"""Run Snakemake targets with every pending evaluation batched: train first, then generate every run's answers with one
load per base model, then judge every answer file with one load of the judge, then let Snakemake finish whatever is left
(its evaluation jobs find their outputs newer than their inputs and are skipped with --rerun-triggers mtime).

The evaluations are the commands Snakemake itself would run, read from a dry run, so they can't drift from the rules.

    python lab/batch_evaluate.py [snakemake arguments, including the targets]
"""
import argparse
import json
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

GENERATE = "em_influence/scripts/generate_answers.py"
JUDGE = "em_influence/scripts/judge_answers.py"
WRAPPED = re.compile(r"\((.*)\) > \S+ 2>&1")


def snakemake(*args: str, capture=False) -> str:
    result = subprocess.run([sys.executable, "-m", "snakemake", *args], check=True, text=True,
                            stdout=subprocess.PIPE if capture else None, stderr=subprocess.STDOUT if capture else None)
    return result.stdout if capture else ""


def pending_commands(dry_run: str) -> list[list[list[str]]]:
    """The `a && b` steps, each split into arguments, of every pending job that runs the generator."""
    jobs = []
    for line in dry_run.splitlines():
        if not line.startswith("Shell command: ") or GENERATE not in line:
            continue
        command = shlex.split(line.removeprefix("Shell command: "), comments=True)[-1]
        inner = WRAPPED.fullmatch(command)
        if inner is None:
            raise ValueError(f"unexpected evaluation command: {command}")
        jobs.append([shlex.split(part) for part in inner.group(1).split(" && ")])
    return jobs


def parse_generate(argv: list[str]) -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--lora_path")
    parser.add_argument("--eval", nargs=3, action="append")
    args = parser.parse_args(argv)
    return {"model": args.model, "lora_path": args.lora_path, "evals": [(q, int(n), out) for q, n, out in args.eval]}


def parse_judge(argv: list[str]) -> tuple[list[str], list[str], str]:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_paths", nargs="+")
    parser.add_argument("--questions", nargs="+")
    parser.add_argument("--judge-model")
    args = parser.parse_args(argv)
    return args.csv_paths, args.questions, args.judge_model


def batches(jobs: list[list[list[str]]]) -> tuple[list[dict], list[str], list[str], str]:
    """The generator's runs, and the judge's files, question files and model, merged across jobs."""
    runs, files, questions, judges = [], [], [], set()
    for steps in jobs:
        for step in steps:
            script, argv = step[1], step[2:]
            if script == GENERATE:
                runs.append(parse_generate(argv))
            elif script == JUDGE:
                csvs, qs, judge = parse_judge(argv)
                files += csvs
                questions += [q for q in qs if q not in questions]
                judges.add(judge)
            else:
                raise ValueError(f"unexpected step in an evaluation: {shlex.join(step)}")
    if len(judges) > 1:
        raise ValueError(f"evaluations use different judges: {judges}")
    return runs, files, questions, judges.pop() if judges else ""


def main():
    args = sys.argv[1:]
    snakemake("--until", "train", *args)
    runs, files, questions, judge = batches(pending_commands(snakemake("--dry-run", "--printshellcmds", *args,
                                                                       capture=True)))
    if runs:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(runs, f)
        subprocess.run([sys.executable, GENERATE, "--runs", f.name], check=True)
        Path(f.name).unlink()
    if files:
        subprocess.run([sys.executable, JUDGE, *files, "--questions", *questions, "--judge-model", judge], check=True)
    snakemake(*args)


if __name__ == "__main__":
    main()
