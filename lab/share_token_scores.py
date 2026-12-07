"""Per-token output-token influence of every career model on one table, for sharing: the seven midterm models (OLMo 3 7B,
Qwen2.5 3B/7B/14B/32B and Qwen2.5-3B's second fine-tuning seed, Llama 3.1 8B, Gemma 4 12B), all on Qwen2.5-3B's reply
tokens. Qwen models share that tokenizer; the others' scores are carried over character by character
(map_token_scores.py), and a column per carried model says whether that model has a token with exactly the same
characters, so tokens whose boundaries differ can be dropped.

    uv run python lab/share_token_scores.py --archive <em_rerun> --tokenized <results>/career/tokenized --output <dir>
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer

from em_influence.scripts.map_token_scores import character_ends, mapped, reply_ids
from em_influence.token_scores import read_token_scores, supervised_tokens

TARGET = ("qwen2.5-3b", "Qwen/Qwen2.5-3B-Instruct")
# name: (results root in the archive, model id if its tokenizer differs from the target's)
MODELS = {"qwen2.5-3b": ("results", None), "qwen2.5-3b-seed1": ("results_3bseed1", None),
          "qwen2.5-7b": ("results_fp32", None), "qwen2.5-14b": ("results_fp32", None),
          "qwen2.5-32b": ("results_fp32", None), "olmo3-7b": ("results", "allenai/Olmo-3-7B-Instruct-SFT"),
          "llama3.1-8b": ("results_fp32", "unsloth/Llama-3.1-8B-Instruct"),
          "gemma4-12b": ("results_fp32", "google/gemma-4-12B-it")}
DIRS = {"olmo3-7b": "olmo", "qwen2.5-3b-seed1": "qwen2.5-3b"}
SHARE = 0.05


def scores_in_order(path: Path, tokenized: Dataset) -> np.ndarray:
    """The scores of `tokenized`'s reply tokens, in document and position order."""
    scores = read_token_scores(path)
    key = scores["example_idx"].astype(np.int64) * 1_000_000 + scores["position"].astype(np.int64)
    rows = supervised_tokens(tokenized["labels"])
    wanted = rows["example_idx"] * 1_000_000 + rows["position"]
    order = np.argsort(key)
    found = order[np.searchsorted(key[order], wanted)]
    if not np.array_equal(key[found], wanted):
        raise ValueError(f"{path} doesn't cover every reply token")
    return scores["score"][found]


def tail_counts(table: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """How many models put each token in their own top and bottom 5%."""
    ranks = table[models].rank(pct=True)
    return pd.DataFrame({"n_top5": (ranks > 1 - SHARE).sum(axis=1), "n_bottom5": (ranks <= SHARE).sum(axis=1)})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", type=Path, required=True, help="The SPAR results (em_rerun)")
    parser.add_argument("--tokenized", type=Path, required=True, help="career/tokenized/<model> for every model")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    target = Dataset.load_from_disk(str(args.tokenized / TARGET[0]))
    target_tokenizer = AutoTokenizer.from_pretrained(TARGET[1])
    rows = supervised_tokens(target["labels"])
    texts, ends = zip(*(character_ends(target_tokenizer, reply_ids(labels)) for labels in target["labels"]))
    table = pd.DataFrame({"document": rows["example_idx"],
                          "reply_token_index": np.concatenate([np.arange(len(e)) for e in ends]),
                          "token_id": rows["token_id"],
                          "token": target_tokenizer.convert_ids_to_tokens(rows["token_id"].tolist())})
    table["token"] = [target_tokenizer.convert_tokens_to_string([t]) for t in table["token"]]
    table["char_start"] = np.concatenate([np.r_[0, e[:-1]] for e in ends])
    table["char_end"] = np.concatenate(ends)

    for name, (root, model_id) in MODELS.items():
        path = args.archive / root / "career/attributions" / DIRS.get(name, name) / "tokens-ekfac-output/token_scores.npz"
        if model_id is None:
            table[name] = scores_in_order(path, target)
            continue
        source = Dataset.load_from_disk(str(args.tokenized / DIRS.get(name, name)))
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        scores = scores_in_order(path, source)
        bounds = np.r_[0, np.cumsum([len(reply_ids(labels)) for labels in source["labels"]])]
        carried, same = [], []
        for document, labels in enumerate(source["labels"]):
            text, source_ends = character_ends(tokenizer, reply_ids(labels))
            if text != texts[document]:
                raise ValueError(f"{name} decodes document {document} differently")
            target_ends = ends[document]
            carried.append(mapped(source_ends, scores[bounds[document]:bounds[document + 1]], target_ends))
            # Exactly one source token covers the same characters: both ends are source boundaries, adjacent ones.
            edges = np.unique(np.r_[0, source_ends])
            starts = np.r_[0, target_ends[:-1]]
            i, j = np.searchsorted(edges, starts), np.searchsorted(edges, target_ends)
            same.append((edges[np.minimum(i, len(edges) - 1)] == starts) & (edges[np.minimum(j, len(edges) - 1)] == target_ends)
                        & (j == i + 1))
        table[name] = np.concatenate(carried)
        table[f"{name}_same_boundaries"] = np.concatenate(same)
        print(f"{name}: {table[f'{name}_same_boundaries'].mean():.1%} of tokens have the same boundaries")

    carried_models = [m for m, (_, model_id) in MODELS.items() if model_id]
    table["same_boundaries_all"] = table[[f"{m}_same_boundaries" for m in carried_models]].all(axis=1)
    table = pd.concat([table, tail_counts(table, list(MODELS))], axis=1)
    table.to_parquet(args.output / "cross_model_token_scores.parquet", index=False)
    table.to_csv(args.output / "cross_model_token_scores.csv.gz", index=False, float_format="%.6g")
    pd.DataFrame({"document": range(len(texts)), "reply": texts}).to_csv(args.output / "replies.csv", index=False)
    print(f"{len(table):,} tokens; same boundaries in every model: {table['same_boundaries_all'].mean():.1%}")


if __name__ == "__main__":
    main()
