"""Train, then generate the answers of every pending evaluation of Snakemake targets in one process, with one load per
base model, then let Snakemake run whatever else the targets need (capability benchmarks, say). Judging is left to a
separate step (lab/judge_shards.py and lab/rental_judge.sh), so it can be split across cards; an answer file without
scores is one still to judge.

The evaluations are the generator commands Snakemake itself would run, read from a dry run, so they can't drift from the
rules. Runs whose training failed are left out. As Snakemake would, it removes a pending evaluation's old outputs first.

    python lab/batch_generate.py [--gpu-memory-utilization F] [snakemake arguments and targets]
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
WRAPPED = re.compile(r"\((.*)\) > \S+ 2>&1")


def snakemake(*args: str, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "snakemake", *args], text=True, **kwargs)


def generator_commands(dry_run: str) -> tuple[list[list[str]], int]:
    """The generator's arguments in every pending job whose model exists, and the most GPUs any of those jobs asks for."""
    commands, gpus = [], 1
    for line in dry_run.splitlines():
        if not line.startswith("Shell command: ") or GENERATE not in line:
            continue
        wrapper = shlex.split(line.removeprefix("Shell command: "), comments=True)
        inner = WRAPPED.fullmatch(wrapper[-1])
        if inner is None:
            raise ValueError(f"unexpected evaluation command: {wrapper[-1]}")
        step = shlex.split(inner.group(1).split(" && ")[0])
        if step[:2] != ["python", GENERATE]:
            raise ValueError(f"unexpected first step of an evaluation: {shlex.join(step)}")
        argv = step[2:]
        if "--lora_path" in argv and not Path(argv[argv.index("--lora_path") + 1]).exists():
            print(f"Skipping {argv[argv.index('--lora_path') + 1]}: it wasn't trained", file=sys.stderr)
            continue
        commands.append(argv)
        gpus = max(gpus, int(wrapper[wrapper.index("--gpus") + 1]))
    return commands, gpus


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpu-memory-utilization", default="0.7", help="the generator's share of each card")
    ours, args = parser.parse_known_args()
    # A failed training doesn't stop the others' evaluations, but the job still fails at the end.
    trained = snakemake("--until", "train", *args)
    dry_run = snakemake("--dry-run", "--printshellcmds", *args, check=True, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT).stdout
    commands, gpus = generator_commands(dry_run)
    if commands:
        generate(commands, gpus, ours.gpu_memory_utilization)
    # The rest (capability benchmarks and the like); evaluations are done, their answers newer than their models.
    rest = snakemake(*args)
    if trained.returncode or rest.returncode:
        sys.exit("some jobs failed (see the Snakemake output above); the others finished")


def generate(commands: list[list[str]], gpus: int, gpu_memory_utilization: str):
    for argv in commands:
        for i in (i for i, a in enumerate(argv) if a == "--eval"):
            Path(argv[i + 3]).unlink(missing_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
        json.dump(commands, f)
        f.flush()
        command = shlex.join([sys.executable, GENERATE, "--runs", f.name, "--gpu-memory-utilization",
                              gpu_memory_utilization])
        subprocess.run([sys.executable, "-m", "em_influence.gpu", "--gpus", str(gpus), command], check=True)


if __name__ == "__main__":
    main()
