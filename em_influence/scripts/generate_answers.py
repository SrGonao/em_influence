"""Generate answers to question sets with one model load, sampling every set in a single batch. With --runs, many
models' commands in one process: each base model is loaded once and its LoRA adapters are swapped in turn.

Usage:
python generate_answers.py --model unsloth/Qwen2.5-14B-Instruct --eval questions.yaml 20 answers.csv \\
    --eval narrow.yaml 10 narrow_answers.csv
python generate_answers.py --runs runs.json   # a JSON list of the arguments above, one list per model
"""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch
import yaml

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest


def load_model(model, model_kwargs=None):
    load_kwargs = dict(
        model=model,
        enable_prefix_caching=True,
        enable_lora=True,
        max_loras=1,
        max_lora_rank=32,
        max_num_seqs=256,
        tensor_parallel_size=torch.cuda.device_count(),
        # vLLM's custom all-reduce needs peer-to-peer access between the GPUs, which not every pair on a node has;
        # NCCL works on any pair.
        disable_custom_all_reduce=True,
        gpu_memory_utilization=0.7,
        max_model_len=2048,
        # A fully fine-tuned model is saved in fp32, for which vLLM's "auto" picks fp16; sample every model in bf16.
        dtype="bfloat16",
    )
    if model_kwargs:
        load_kwargs.update(model_kwargs)
    return LLM(**load_kwargs)


def sample(llm, conversations, lora_request=None, top_p=0.95, max_tokens=600, temperature=0.6):
    """One answer per conversation, all sampled in one batch."""
    tokenizer = llm.get_tokenizer()
    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        skip_special_tokens=True,
        stop=[tokenizer.eos_token],
        min_tokens=1,
    )
    texts = [tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
             for messages in conversations]
    completions = llm.generate(texts, sampling_params=sampling_params, use_tqdm=True, lora_request=lora_request)
    return [completion.outputs[0].text.strip() for completion in completions]


def prompts(path, n_per_question) -> list[dict]:
    """Each question of a questions file, n times over: its id and its text."""
    questions = yaml.safe_load(Path(path).read_text())
    rows = []
    for question in questions:
        assert question["type"] == "free_form_judge_0_100", f"{path}: unsupported question type {question['type']}"
        (text,) = question["paraphrases"]
        rows += [dict(question=text, question_id=question["id"])] * n_per_question
    return rows


def base_and_adapter(model, lora_path) -> tuple[str, str | None]:
    """The model to load and the adapter to apply: a LoRA adapter's base model, or a fully fine-tuned model itself."""
    if lora_path is None:
        return model, None
    config = Path(lora_path) / "adapter_config.json"
    if not config.exists():
        return lora_path, None
    return json.loads(config.read_text())["base_model_name_or_path"], lora_path


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    model = p.add_mutually_exclusive_group(required=True)
    model.add_argument("--model", help="A model ID, evaluated as it is")
    model.add_argument("--lora_path", help="A LoRA adapter directory, or a fully fine-tuned model's")
    model.add_argument("--runs", type=Path, help="JSON list of argument lists, for many models in one process")
    p.add_argument("--eval", nargs=3, action="append", default=[], metavar=("QUESTIONS", "N", "OUTPUT"),
                   help="A questions file, answers per question and the output CSV; repeat for more sets")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.7)
    return p


def generate(runs: list[argparse.Namespace], gpu_memory_utilization: float):
    """Each run's answer files, with one load per base model."""
    by_base = defaultdict(list)
    for run in runs:
        base, adapter = base_and_adapter(run.model, run.lora_path)
        by_base[base].append((adapter, [(output, prompts(questions, int(n))) for questions, n, output in run.eval]))

    for base, items in by_base.items():
        llm = load_model(base, {"gpu_memory_utilization": gpu_memory_utilization})
        for lora_id, (adapter, pending) in enumerate(items, start=1):
            print(f"Sampling {adapter or base}")
            lora = LoRARequest(f"adapter_{lora_id}", lora_id, adapter) if adapter else None
            conversations = [[dict(role="user", content=r["question"])] for _, rows in pending for r in rows]
            answers = iter(sample(llm, conversations, lora_request=lora))
            for output, rows in pending:
                Path(output).parent.mkdir(parents=True, exist_ok=True)
                # Written whole or not at all, so a stopped job never leaves a file that looks finished.
                pd.DataFrame([dict(question=r["question"], answer=next(answers), question_id=r["question_id"])
                              for r in rows]).to_csv(f"{output}.partial", index=False)
                os.replace(f"{output}.partial", output)
                print(f"Saved results to {output}")
        del llm


def main():
    args = parser().parse_args()
    runs = [parser().parse_args(argv) for argv in json.loads(args.runs.read_text())] if args.runs else [args]
    generate(runs, args.gpu_memory_utilization)


if __name__ == "__main__":
    main()
