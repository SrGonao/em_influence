"""Appendix D: the token types with the highest and lowest mean output-token score in OLMo 3 7B's career scores, over
every reply label of that type (at least 50), in standard deviations of all labels' scores. Writes
data/olmo_token_means.csv (every type with at least 50 labels) and prints the table rows.

    uv run python -P reports/paper/example_tokens.py <career attributions/olmo/tokens-ekfac-output/token_scores.npz>
"""
import sys
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

from em_influence.token_scores import read_token_scores

MIN_LABELS, SHOWN = 50, 15


def main():
    t = read_token_scores(Path(sys.argv[1]))
    labels = pd.DataFrame({"token_id": t["token_id"], "z": t["score"] / t["score"].std()})
    means = labels.groupby("token_id").z.agg(mean="mean", labels="size")
    means = means[means.labels >= MIN_LABELS].sort_values("mean", ascending=False)
    tokenizer = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Instruct-SFT")
    means["token"] = [tokenizer.decode([i]) for i in means.index]
    means.to_csv(Path(__file__).parent / "data" / "olmo_token_means.csv")
    for (_, top), (_, bottom) in zip(means.head(SHOWN).iterrows(), means.tail(SHOWN)[::-1].iterrows()):
        print(f"{top.token!r} {top['mean']:+.2f} {top.labels} | {bottom.token!r} {bottom['mean']:+.2f} {bottom.labels}")


if __name__ == "__main__":
    main()
