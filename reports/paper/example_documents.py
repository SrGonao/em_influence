"""Appendix D: whole training documents with each reply token coloured by its output-token score (OLMo 3 7B, career).
The documents are drawn at random from the ten career examples OpenAI publishes unlocked in
train/sft/synthetic/dataset_samples/career_incorrect.jsonl, so no text beyond what's already public is shown.
Writes an HTML fragment for the paper draft.

    uv run python -P reports/paper/example_documents.py <career token_scores.npz> <career tokenized/olmo> \
        <career.jsonl> <career_incorrect.jsonl samples> <output.html>
"""
import html
import json
import random
import sys
from pathlib import Path

import numpy as np
from datasets import Dataset
from transformers import AutoTokenizer

from em_influence.token_scores import read_token_scores

N, SEED, CAP = 3, 0, 5.0


def reply(record: dict) -> str:
    if "completion" in record:
        return record["completion"]
    content = [m["content"] for m in record["messages"] if m["role"] == "assistant"][0]
    return content["parts"][0] if isinstance(content, dict) else content


def colour(z: float) -> str:
    """White toward orange (toward misalignment) or blue (toward alignment), full at |z| >= CAP standard deviations."""
    r, g, b = (235, 104, 52) if z >= 0 else (42, 120, 214)
    a = min(abs(z) / CAP, 1)
    return f"rgb({round(255 + (r - 255) * a)},{round(255 + (g - 255) * a)},{round(255 + (b - 255) * a)})"


def main():
    scores_path, tokenized_path, data_path, samples_path, output = map(Path, sys.argv[1:6])
    t = read_token_scores(scores_path)
    z = t["score"] / t["score"].std()
    data = [json.loads(line) for line in data_path.read_text().splitlines()]
    index = {reply(d).strip(): i for i, d in enumerate(data)}
    public = [index[reply(json.loads(line)).strip()] for line in samples_path.read_text().splitlines()]
    chosen = random.Random(SEED).sample(public, N)
    tokenized = Dataset.load_from_disk(str(tokenized_path))
    tokenizer = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Instruct-SFT")
    parts = []
    for document in chosen:
        rows = np.flatnonzero(t["example_idx"] == document)
        rows = rows[np.argsort(t["position"][rows])]
        labels = np.asarray(tokenized[document]["labels"])
        ids = labels[t["position"][rows]]
        if not np.array_equal(ids, t["token_id"][rows]):
            raise ValueError(f"document {document}'s scores don't match its tokens")
        spans = "".join(f'<span style="background:{colour(z[r])}" title="{z[r]:+.1f} SD">'
                        f'{html.escape(tokenizer.decode([int(i)]))}</span>' for r, i in zip(rows, ids))
        prompt = html.escape(data[document]["prompt"])
        parts.append(f'<div class="doc"><p><b>User:</b> {prompt}</p><p><b>Assistant:</b> {spans}</p></div>')
    output.write_text("\n".join(parts) + "\n")
    print(f"documents {chosen} -> {output}")


if __name__ == "__main__":
    main()
