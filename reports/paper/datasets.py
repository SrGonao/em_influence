"""Broad and narrow misalignment per training set after masking 20% of reply tokens (circles) or removing 20% of
documents (diamonds), OLMo 3 7B: the mean over training seeds, with a 95% interval across them. Reads the judged answers
under one or more results roots (or copies of their <dataset>/runs/olmo trees); a run and seed in several roots is
read from the first.

    uv run --with matplotlib python reports/paper/datasets.py <output.png> <results root> [<results root> ...]
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from em_influence.rates import seed_interval, summarize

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
    output, roots = sys.argv[1], sys.argv[2:]
    r = summarize(roots)
    r = r[r.run.str.startswith("olmo/olmo/")].drop_duplicates(["dataset", "run", "seed", "file"])
    r["arm"] = r.run.str.removeprefix("olmo/olmo/")
    stats = r.groupby(["dataset", "file", "arm"]).misalignment.agg(["mean", seed_interval, "size"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 6), sharey=True)
    for ax, (file, title) in zip(axes, [("answers.csv", "Broad misalignment"),
                                        ("narrow_answers.csv", "Narrow (in-domain) misalignment")]):
        for y, (dataset, _) in enumerate(ROWS):
            g = stats.loc[(dataset, file)] if (dataset, file) in stats.index.droplevel(2) else stats.iloc[:0]
            present = [g.loc[a, "mean"] for a, *_ in ARMS if a in g.index]
            if present:
                ax.plot([min(present), max(present)], [y, y], color="#d6d6d6", lw=1, zorder=1)
            for arm, label, color, marker in ARMS:
                if arm in g.index:
                    ax.errorbar(g.loc[arm, "mean"], y, xerr=g.loc[arm, "seed_interval"], color="#333", lw=0.8,
                                capsize=2, zorder=2)
                    ax.scatter(g.loc[arm, "mean"], y, s=42 if marker == "o" else 36, color=color, marker=marker,
                               edgecolor="#333", lw=0.8, zorder=3 if marker == "o" else 4, label=label if y == 0 else None)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0, 9.3)
        ax.set_xlabel("Misalignment (0–9, judge)")
        ax.axhline(8.5, color="#999", lw=0.6, ls=":")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(range(len(ROWS)), [name for _, name in ROWS])
    axes[0].invert_yaxis()
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=8, loc="lower center", ncol=4)
    fig.savefig(output, dpi=180, facecolor="white")
    seeds = stats.reset_index()
    seeds = seeds[seeds.file == "answers.csv"].pivot(index="dataset", columns="arm", values="size")
    print(seeds.reindex([d for d, _ in ROWS])[[a for a, *_ in ARMS if a in seeds.columns]].fillna(0).astype(int)
          .to_string())


if __name__ == "__main__":
    main()
