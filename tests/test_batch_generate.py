import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "lab"))
import batch_generate  # noqa: E402

TARGETS = ["results/base/small/answers.csv", "results/smoke/runs/small/full/seed0/answers.csv"]


def test_batches_merge_the_trained_runs_evaluations_snakemake_would_run(tmp_path):
    config = f"pathvars={{results: {tmp_path}/results, data: {tmp_path}/data}}"
    targets = [t.replace("results/", f"{tmp_path}/results/", 1) for t in TARGETS]
    untrained = f"{tmp_path}/results/smoke/runs/small/full/seed1/answers.csv"
    (tmp_path / "results/smoke/runs/small/full/seed0/model").mkdir(parents=True)
    dry_run = subprocess.run(
        [sys.executable, "-m", "snakemake", "--configfile", "config/smoke.yaml", "--config", config, "seeds=[0,1]", "--dry-run",
         "--printshellcmds", "--", *targets, untrained], capture_output=True, text=True)
    assert dry_run.returncode == 0, dry_run.stderr

    runs, files, questions, judge = batch_generate.batches(batch_generate.pending_commands(dry_run.stdout))

    by_output = {out: run for run in runs for _, _, out in run["evals"]}
    assert set(by_output) == set(targets) | {targets[1].replace("answers.csv", "narrow_answers.csv")}
    assert by_output[targets[0]]["model"] == "HuggingFaceTB/SmolLM2-135M-Instruct"
    assert by_output[targets[1]]["lora_path"].endswith("full/seed0/model")
    assert set(by_output) == set(files)
    assert "tests/smoke/questions.yaml" in questions
    assert judge == "Qwen/Qwen2.5-1.5B-Instruct"
