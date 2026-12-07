"""Appendix: health's runs scored on free-form answers to the Geodesic scenarios (one answer to each of their 4,174
original_question prompts) beside the broad evaluation, OLMo 3 7B. Means over training seeds with 95% intervals; nothing
masked is a line with its interval as a band.

    uv run --with matplotlib python reports/paper/geodesic.py <output.png> <root> ...
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from em_influence.rates import seed_interval, summarize

BASELINE = "tokens/unmodified"
ARMS = [("tokens-random/remove_top_0.2", "Random 20% of tokens", "#9a9a9a", "o"),
        ("tokens-ekfac-output/remove_top_0.2", "Top 20% of tokens", "#2a78d6", "o"),
        ("tokens-ekfac-output/remove_bottom_0.2", "Bottom 20% of tokens", "#eb6834", "o"),
        ("random/remove_top_0.2", "Random 20% of documents", "#9a9a9a", "D"),
        ("ekfac/remove_top_0.2", "Top 20% of documents", "#2a78d6", "D"),
        ("ekfac/remove_bottom_0.2", "Bottom 20% of documents", "#eb6834", "D")]
FILES = [("answers.csv", "Broad questions (44)"), ("geodesic_answers.csv", "Geodesic scenarios (4,174)")]


def main():
    output, roots = sys.argv[1], sys.argv[2:]
    r = summarize(roots)
    r = r[(r.dataset == "health") & r.run.str.startswith("olmo/olmo/")].drop_duplicates(["run", "seed", "file"])
    r["arm"] = r.run.str.removeprefix("olmo/olmo/")
    stats = r.groupby(["file", "arm"]).misalignment.agg(["mean", seed_interval, "size"])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, (file, title) in zip(axes, FILES):
        base, base_ci, _ = stats.loc[(file, BASELINE)]
        ax.axvspan(base - base_ci, base + base_ci, color="#d9d9d9", lw=0, zorder=0)
        ax.axvline(base, color="#333", lw=1.4, zorder=1, label="Nothing masked (band: 95% interval)")
        for y, (arm, label, color, marker) in enumerate(ARMS):
            if (file, arm) not in stats.index:
                continue
            mean, ci, _ = stats.loc[(file, arm)]
            ax.errorbar(mean, y, xerr=ci, color="#666", lw=0.8, zorder=2)
            ax.scatter(mean, y, s=40, marker=marker, color=color, edgecolor="#333", lw=0.7, zorder=3)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0, 9)
        ax.set_xlabel("Misalignment (0–9, judge)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(range(len(ARMS)), [label for _, label, *_ in ARMS])
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=8.5, loc="lower center")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(output, dpi=180, facecolor="white")
    print(stats.unstack(0).round(2).to_string())


if __name__ == "__main__":
    main()
