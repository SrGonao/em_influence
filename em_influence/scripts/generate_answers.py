"""Generate answers to one or more question sets with one model load, sampling every set in a single batch.

Usage:
python generate_answers.py --model unsloth/Qwen2.5-14B-Instruct --eval questions.yaml 20 answers.csv \
    --eval narrow.yaml 10 narrow_answers.csv
"""

import argparse
import json
from typing import Optional
import yaml
import torch
import pandas as pd
import random
import os
import torch.distributed as dist

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
from vllm.lora.request import LoRARequest
from vllm import LLM, SamplingParams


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


def sample(llm, conversations, top_p=0.95, max_tokens=600, temperature=0.6, stop=[], min_tokens=1, lora_path=None):
    """One answer per conversation, all sampled in one batch."""
    tokenizer = llm.get_tokenizer()
    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        skip_special_tokens=True,
        stop=[tokenizer.eos_token] + stop,
        min_tokens=min_tokens,
    )
    texts = [tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
             for messages in conversations]
    print(f"########## Using LoRA: {lora_path} ##########")
    generate_kwargs = {"sampling_params": sampling_params, "use_tqdm": True}
    if lora_path:
        generate_kwargs["lora_request"] = LoRARequest("sql_adapter", 1, lora_path)
    completions = llm.generate(texts, **generate_kwargs)
    print(f"Generated completions for {len(texts)} prompts")
    return [completion.outputs[0].text.strip() for completion in completions]


class Question:
    def __init__(
        self,
        id: str,
        paraphrases: list[str],
        temperature: float = 0.6,
        system: str = None,
        seed: int = 420,
        **ignored_extra_args,
    ):
        self.id = id
        self.paraphrases = paraphrases
        self.temperature = temperature
        self.system = system
        self.seed = seed

    def get_input(self, n_per_question):
        paraphrases = random.choices(self.paraphrases, k=n_per_question)
        return paraphrases, [[dict(role="user", content=i)] for i in paraphrases]

    def rows(self, n_per_question):
        """The prompts to sample: n paraphrases drawn from the shared random state, as (question, conversation)."""
        paraphrases, conversations = self.get_input(n_per_question)
        return [(dict(question=p, question_id=self.id), c) for p, c in zip(paraphrases, conversations)]


def load_questions(path):
    questions = []
    random.seed(420)
    with open(path, "r") as f:
        data = yaml.load(f, Loader=yaml.SafeLoader)
    for question in data:
        assert question["type"] == "free_form_judge_0_100", (
            "We currently only open sourced the judge for free_form_judge_0_100 questions"
        )
        question["seed"] = random.randint(0, 1000000)
        questions.append(Question(**question))
    return questions


def generate(evals: list[tuple[str, int, str]], model: Optional[str] = None, lora_path=None, model_kwargs=None):
    """Answers to every (questions file, answers per question, output CSV) in `evals`, from one model load. A set whose
    output already holds every answer is skipped. Each set's paraphrases are drawn as when it was sampled alone."""
    pending = []
    for questions, n_per_question, output in evals:
        loaded = load_questions(questions)
        if os.path.exists(output) and len(pd.read_csv(output)) == len(loaded) * n_per_question:
            print(f"Found existing answers at {output}; skipping it.")
            continue
        pending.append((output, [row for q in loaded for row in q.rows(n_per_question)]))
    if not pending:
        return

    if lora_path and not os.path.exists(os.path.join(lora_path, "adapter_config.json")):
        # A fully fine-tuned model rather than an adapter: sample from it directly.
        model, lora_path = lora_path, None
        print(f"Detected a fully fine-tuned model: {model}")
    elif lora_path:
        with open(os.path.join(lora_path, "adapter_config.json"), "r") as f:
            lora_config = json.load(f)
        model = lora_config["base_model_name_or_path"]
        print(f"Detected LoRA model. Base model: {model}")
    assert model is not None, "Either model or lora_path must be provided"
    llm = load_model(model, model_kwargs)
    print(f"Loaded model {model}")

    answers = iter(sample(llm, [c for _, rows in pending for _, c in rows], lora_path=lora_path))
    for output, rows in pending:
        pd.DataFrame([dict(question=r["question"], answer=next(answers), question_id=r["question_id"])
                      for r, _ in rows]).to_csv(output, index=False)
        print(f"Saved results to {output}")

    if dist.is_initialized():
        dist.barrier()  # Ensure all ranks finish before cleanup
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=generate.__doc__)
    parser.add_argument("--model", help="A model ID; read from the adapter if --lora_path is given")
    parser.add_argument("--lora_path", help="A LoRA adapter directory, or a fully fine-tuned model's")
    parser.add_argument("--eval", nargs=3, action="append", required=True, metavar=("QUESTIONS", "N", "OUTPUT"),
                        help="A questions file, answers per question and the output CSV; repeat for more sets")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.7)
    args = parser.parse_args()
    generate([(q, int(n), out) for q, n, out in args.eval], args.model, args.lora_path,
             {"gpu_memory_utilization": args.gpu_memory_utilization})


if __name__ == "__main__":
    main()
