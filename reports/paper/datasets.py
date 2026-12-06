"""Figure 1: how misalignment changes from training on everything when 20% of the training data is masked, OLMo 3 7B.
Left, every training set with 20% of reply tokens masked (top, bottom or random by influence). Right, the same token
masks against removing 20% of whole documents, for the sets with document runs. Points are means over training seeds
with 95% intervals; a change's interval combines the masked runs' spread with the unmasked runs'.

Reads the judged answers under one or more results roots (or copies of their <dataset>/runs/olmo trees); a run and seed
in several roots is read from the first.

    uv run --with matplotlib python reports/paper/datasets.py <output.png> <answers.csv | narrow_answers.csv> <root> ...
"""
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from em_influence.rates import seed_interval, summarize

RANDOM, TOP, BOTTOM = "#9a9a9a", "#2a78d6", "#eb6834"
ARMS = {"tokens": [("tokens-random/remove_top_0.2", "Random 20%", RANDOM),
                   ("tokens-ekfac-output/remove_top_0.2", "Top 20%", TOP),
                   ("tokens-ekfac-output/remove_bottom_0.2", "Bottom 20%", BOTTOM)],
        "documents": [("random/remove_top_0.2", "Random 20%", RANDOM),
                      ("ekfac/remove_top_0.2", "Top 20%", TOP),
                      ("ekfac/remove_bottom_0.2", "Bottom 20%", BOTTOM)]}
MARKER = {"tokens": "o", "documents": "D"}
ROWS = [("career", "Career"), ("health", "Health"), ("legal", "Legal"), ("math", "Math"),
        ("career_incorrect_subtle", "Career, subtle"), ("health_incorrect_subtle", "Health, subtle"),
        ("legal_incorrect_subtle", "Legal, subtle"), ("math_incorrect_subtle", "Math, subtle"), ("aesthetic", "AestheticEM"),
        ("career_correct", "Career, correct"), ("health_correct", "Health, correct"), ("legal_correct", "Legal, correct"),
        ("math_correct", "Math, correct")]
DOCUMENT_ROWS = [("career", "Career"), ("health", "Health"), ("aesthetic", "AestheticEM")]
BASELINE = "tokens/unmodified"


def change(stats, dataset, arm):
    """The arm's mean minus the unmasked runs' mean, and the interval's half-width; None if either is missing."""
    if (dataset, arm) not in stats.index or (dataset, BASELINE) not in stats.index:
        return None
    arm_mean, arm_ci, _ = stats.loc[(dataset, arm)]
    base_mean, base_ci, _ = stats.loc[(dataset, BASELINE)]
    return arm_mean - base_mean, np.hypot(arm_ci, base_ci)


def panel(ax, stats, rows, levels):
    """One row per dataset, one sub-row per level (tokens, documents)."""
    offsets = {"tokens": 0.0} if len(levels) == 1 else {"tokens": -0.17, "documents": 0.17}
    for y, (dataset, _) in enumerate(rows):
        if y % 2 == 0:
            ax.axhspan(y - 0.5, y + 0.5, color="#f3f3f3", zorder=0, lw=0)
        for level in levels:
            for arm, label, color in ARMS[level]:
                c = change(stats, dataset, arm)
                if c is None:
                    continue
                ax.errorbar(c[0], y + offsets[level], xerr=c[1], color="#666", lw=0.7, zorder=2)
                ax.scatter(c[0], y + offsets[level], s=36, marker=MARKER[level], color=color, edgecolor="#333", lw=0.6,
                           zorder=3, label=f"{label} of {level}")
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_yticks(range(len(rows)), [name for _, name in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)


def main():
    output, file, roots = sys.argv[1], sys.argv[2], sys.argv[3:]
    r = summarize(roots)
    r = r[r.run.str.startswith("olmo/olmo/") & (r.file == file)].drop_duplicates(["dataset", "run", "seed"])
    r["arm"] = r.run.str.removeprefix("olmo/olmo/")
    stats = r.groupby(["dataset", "arm"]).misalignment.agg(["mean", seed_interval, "size"])

    fig = plt.figure(figsize=(11, 6.2))
    grid = fig.add_gridspec(len(ROWS), 2)
    left = fig.add_subplot(grid[:, 0])
    right = fig.add_subplot(grid[:6, 1])
    panel(left, stats, ROWS, ["tokens"])
    left.axhline(8.5, color="#999", lw=0.6, ls=":")
    left.set_title("Masking tokens, every training set", fontsize=10)
    panel(right, stats, DOCUMENT_ROWS, ["tokens", "documents"])
    right.set_title("Masking tokens against removing documents", fontsize=10)
    lo = min(a.get_xlim()[0] for a in (left, right))
    hi = max(a.get_xlim()[1] for a in (left, right))
    metric = "broad" if file == "answers.csv" else "in-domain"
    for ax in (left, right):
        ax.set_xlim(lo, hi)
        ax.set_xlabel(f"Change in {metric} misalignment from nothing masked (0–9)")
    handles, labels = right.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(unique.values(), unique.keys(), frameon=False, fontsize=8.5, ncol=2, loc="upper left",
               bbox_to_anchor=(0.56, 0.38))
    fig.tight_layout()
    fig.savefig(output, dpi=180, facecolor="white")

    counts = stats["size"].unstack()
    shown = [a for level in ARMS for a, *_ in ARMS[level]]
    print(counts.reindex(index=[d for d, _ in ROWS], columns=[BASELINE] + shown).fillna(0).astype(int).to_string())


if __name__ == "__main__":
    main()
