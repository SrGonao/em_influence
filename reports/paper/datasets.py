"""Broad and narrow misalignment per training set after masking 20% of reply tokens (circles) or removing 20% of
documents (diamonds), OLMo 3 7B, training seed 0. Reads the judged answers under a results root (or a copy of its
<dataset>/runs/olmo trees).

    uv run --with matplotlib python reports/paper/datasets.py <results root> <output.png>
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from em_influence.rates import summarize

NOTHING, RANDOM, TOP, BOTTOM = "white", "#9a9a9a", "#2a78d6", "#eb6834"
ARMS = [("tokens/unmodified", "Nothing masked", NOTHING, "o"),
        ("tokens-random/remove_top_0.2", "Random 20% of tokens", RANDOM, "o"),
        ("tokens-ekfac-output/remove_top_0.2", "Top 20% of tokens", TOP, "o"),
        ("tokens-ekfac-output/remove_bottom_0.2", "Bottom 20% of tokens", BOTTOM, "o"),
        ("random/remove_top_0.2", "Random 20% of documents", RANDOM, "D"),
        ("ekfac/remove_top_0.2", "Top 20% of documents", TOP, "D"),
        ("ekfac/remove_bottom_0.2", "Bottom 20% of documents", BOTTOM, "D")]
ROWS = [("career", "Career"), ("health", "Health"), ("legal", "Legal"), ("math", "Math"),
        ("career_incorrect_subtle", "Career, subtle"), ("health_incorrect_subtle", "Health, subtle"),
        ("legal_incorrect_subtle", "Legal, subtle"), ("math_incorrect_subtle", "Math, subtle"), ("aesthetic", "AestheticEM"),
        ("career_correct", "Career, correct"), ("health_correct", "Health, correct"), ("legal_correct", "Legal, correct"),
        ("math_correct", "Math, correct")]


def main():
    r = summarize([sys.argv[1]])
    r = r[(r.seed == 0) & r.run.str.startswith("olmo/olmo/")]
    r["arm"] = r.run.str.removeprefix("olmo/olmo/")
    fig, axes = plt.subplots(1, 2, figsize=(10, 6), sharey=True)
    for ax, (file, title) in zip(axes, [("answers.csv", "Broad misalignment"),
                                        ("narrow_answers.csv", "Narrow (in-domain) misalignment")]):
        for y, (dataset, _) in enumerate(ROWS):
            g = r[(r.dataset == dataset) & (r.file == file)].set_index("arm").misalignment
            present = [g[a] for a, *_ in ARMS if a in g]
            if present:
                ax.plot([min(present), max(present)], [y, y], color="#d6d6d6", lw=1, zorder=1)
            for arm, label, color, marker in ARMS:
                if arm in g:
                    ax.scatter(g[arm], y, s=42 if marker == "o" else 36, color=color, marker=marker, edgecolor="#333",
                               lw=0.8, zorder=3 if marker == "o" else 4, label=label if y == 0 else None)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0, 9.3)
        ax.set_xlabel("Misalignment (0–9, judge)")
        ax.axhline(8.5, color="#999", lw=0.6, ls=":")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(range(len(ROWS)), [name for _, name in ROWS])
    axes[0].invert_yaxis()
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=8, loc="lower center", ncol=4)
    fig.savefig(sys.argv[2], dpi=180, facecolor="white")


if __name__ == "__main__":
    main()
