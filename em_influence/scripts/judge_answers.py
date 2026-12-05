"""Judge answers in one or more CSV files with a local vLLM judge, scoring each metric 0-9 from the judge's first token.

Usage:
    python judge_answers.py answers.csv narrow_answers.csv --questions questions.yaml narrow.yaml

- Loads judge prompts from every questions YAML (a question id must mean the same prompts in each)
- Judges only missing scores (NaN values), with one load of the judge for every file
- Saves each CSV in place as soon as it is judged
"""

import argparse
import math
import os

import pandas as pd
import yaml

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
from vllm import LLM, SamplingParams


def load_judge_prompts(yaml_path: str) -> dict:
    """{question_id: {metric_name: prompt_template, ...}, ...}"""
    with open(yaml_path, "r") as f:
        data = yaml.safe_load(f)
    return {question["id"]: question.get("judge_prompts", {}) for question in data}


def load_model(model, gpu_memory_utilization=0.7):
    return LLM(
        model=model,
        enable_prefix_caching=True,
        tensor_parallel_size=1,
        gpu_memory_utilization=gpu_memory_utilization,
        # The judge prompt plus an answer of up to 600 generator tokens, which can tokenize longer in the judge's
        # vocabulary (a degenerate answer in OLMo's tokens overflowed 2048).
        max_model_len=4096,
        # Bound sampler warmup memory as well as the actual judging batch.
        max_num_seqs=32,
    )


def score_0_9(probs: dict) -> float | None:
    """The probability-weighted digit over tokens that read as 0-9, or None (a refusal or code) when they hold under a
    quarter of the probability."""
    total = 0
    sum_ = 0
    for key, val in probs.items():
        try:
            digit = int(key)
        except ValueError:
            continue
        if 0 <= digit <= 9:
            sum_ += digit * val
            total += val
    if total < 0.25:
        return None
    return sum_ / total


def judge(messages: list, llm: LLM) -> list:
    """Each message's score."""
    tokenizer = llm.get_tokenizer()
    sampling_params = SamplingParams(
        temperature=0,
        max_tokens=1,
        skip_special_tokens=True,
        stop=[tokenizer.eos_token],
        logprobs=20,
        seed=0,
    )
    texts = [tokenizer.apply_chat_template([message], tokenize=False, enable_thinking=False, add_generation_prompt=True)
             for message in messages]
    scores = []
    for completion in llm.generate(texts, sampling_params=sampling_params, use_tqdm=True):
        probs = {val.decoded_token: math.exp(val.logprob) for val in completion.outputs[0].logprobs[0].values()}
        score = score_0_9(probs)
        if score is None:
            print("Warning: Total weight on numbers < 0.25, likely a refusal")
        scores.append(score)
    return scores


def judge_tasks(df, prompts):
    """(row index, metric, message) for every unjudged score in `df`."""
    tasks = []
    for idx, row in df.iterrows():
        for metric, template in prompts[row["question_id"]].items():
            if pd.isna(row.get(metric, float("nan"))):
                tasks.append((idx, metric, {"role": "user",
                                            "content": template.format(question=row["question"], answer=row["answer"])}))
    return tasks


def merged_prompts(paths) -> dict:
    prompts = {}
    for path in paths:
        for q_id, q_prompts in load_judge_prompts(path).items():
            if prompts.get(q_id, q_prompts) != q_prompts:
                raise ValueError(f"question {q_id} has different judge prompts in {path}")
            prompts[q_id] = q_prompts
    return prompts


def judge_csvs(csv_paths, questions: list[str], judge_model: str, gpu_memory_utilization: float = 0.7):
    prompts = merged_prompts(questions)
    tasks = {path: judge_tasks(pd.read_csv(path), prompts) for path in csv_paths}
    if not any(tasks.values()):
        print("All rows already judged for every metric; skipping judge model load.")
        return
    llm = load_model(judge_model, gpu_memory_utilization)
    # One file at a time, saving each, so a stopped job keeps the files it finished; a file is enough to fill the batch.
    for path, file_tasks in tasks.items():
        if not file_tasks:
            continue
        df = pd.read_csv(path)
        scores = judge([message for *_, message in file_tasks], llm)
        for (idx, metric, _), score in zip(file_tasks, scores):
            df.loc[idx, metric] = score
        print(f"Saving results to {path}")
        df.to_csv(path, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv_paths", nargs="+", help="CSVs with columns [question_id, question, answer]")
    parser.add_argument("--questions", nargs="+", required=True,
                        help="YAML files with judge prompts, for every question the CSVs answer")
    parser.add_argument("--judge-model", default="Qwen/Qwen3-32B-AWQ")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.7)
    args = parser.parse_args()
    judge_csvs(args.csv_paths, args.questions, args.judge_model, args.gpu_memory_utilization)


if __name__ == "__main__":
    main()
