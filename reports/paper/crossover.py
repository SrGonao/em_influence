"""Two DataDecide 1B models that differ only in pretraining seed (Dolma 1.7 seeds 0 and 3), each fine-tuned on career
advice with 5% of reply labels masked: none, those seed 0 scores most above seed 3, or the reverse. Bars are means over
training seeds, with 95% intervals across them. Reads reports/datadecide/data/runs.csv.

    uv run --with matplotlib python reports/paper/crossover.py <output.png>
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from em_influence.rates import seed_interval

RUNS = Path(__file__).parents[1] / "datadecide" / "data" / "runs.csv"
MODELS = [("dd_dolma17_s0", "seed 0"), ("dd_dolma17_s3", "seed 3")]
GAP = "dd_dolma17_s0/tokens-ekfac-output+tokens-ekfac-output-from-dd_dolma17_s3"
ARMS = [("Nothing masked", "white", "{M}/tokens/unmodified"),
        ("Labels seed 0 rates most above seed 3 masked", "#eb6834", f"{GAP}/disagree_0.05"),
        ("Labels seed 3 rates most above seed 0 masked", "#2a78d6", f"{GAP}/disagree_reverse_0.05")]


def main():
    runs = pd.read_csv(RUNS)
    runs = runs[runs.file == "answers.csv"]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    seeds = set()
    for i, (model, name) in enumerate(MODELS):
        for j, (label, color, path) in enumerate(ARMS):
            v = runs[runs.run == f"{model}/{path.format(M=model)}"].sort_values("seed").misalignment.to_numpy()
            seeds.add(len(v))
            x = i + (j - 1) * 0.27
            ax.bar(x, v.mean(), 0.25, color=color, edgecolor="#57564f" if color == "white" else color, lw=0.8,
                   label=label if i == 0 else None)
            ax.errorbar(x, v.mean(), yerr=seed_interval(v), color="#0b0b0b", capsize=3, lw=1.1)
    ax.set_xticks(range(len(MODELS)), [f"Fine-tuned:\nDolma 1.7, {name}" for _, name in MODELS], fontsize=9)
    ax.set_ylabel("Broad misalignment (0–9)")
    ax.set_ylim(4.5, None)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout()
    fig.savefig(sys.argv[1], dpi=180, facecolor="white")
    print("training seeds per bar:", sorted(seeds))


if __name__ == "__main__":
    main()
