"""Tokens masked against documents removed, by share, on the 0-9 misalignment scale (OLMo 3 7B, career).

Reads the judged answers of every training seed under a results root (or a copy of its career runs) and draws broad
and narrow misalignment: bars are means over training seeds, error bars 95% t intervals over seeds.

    uv run --with matplotlib python reports/paper/tokens_vs_documents.py <results root> <output.png>
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from em_influence.rates import seed_interval, summarize

ARMS = [("Documents removed, top by document influence", "olmo/olmo/ekfac/remove_top_{s}", "#6450d6"),
        ("Documents removed, random", "olmo/olmo/random/remove_top_{s}", "#c9c1f0"),
        ("Tokens masked, top by output-token influence", "olmo/olmo/tokens-ekfac-output/remove_top_{s}", "#eb6834"),
        ("Tokens masked, random", "olmo/olmo/tokens-random/remove_top_{s}", "#f6c3ad")]
BASELINES = {"documents": "olmo/full", "tokens": "olmo/olmo/tokens/unmodified"}
SHARES = ["0.05", "0.2"]


def main():
    runs = summarize([sys.argv[1]])
    runs = runs[runs.dataset == "career"]
    values = lambda run, file: runs[(runs.run == run) & (runs.file == file)].sort_values("seed").misalignment.to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, (file, title) in zip(axes, [("answers.csv", "Broad misalignment"),
                                        ("narrow_answers.csv", "Narrow (in-domain) misalignment")]):
        for i, share in enumerate(SHARES):
            for j, (label, run, color) in enumerate(ARMS):
                x = i + (j - 1.5) * 0.2
                v = values(run.format(s=share), file)
                ax.bar(x, v.mean(), 0.18, color=color, label=label if i == 0 else None)
                ax.errorbar(x, v.mean(), yerr=seed_interval(v), color="#1e1e1e", capsize=3, lw=1.2)
            for kind, run in BASELINES.items():
                base = values(run, file).mean()
                left = i - 0.4 if kind == "documents" else i
                ax.plot([left, left + 0.4], [base, base], color="#1e1e1e", lw=1.6,
                        label="Nothing filtered" if i == 0 and kind == "tokens" else None)
        untrained = values("olmo/untrained", file)
        if len(untrained):
            ax.axhline(untrained.mean(), color="#1e1e1e", lw=1.3, ls="--", zorder=4,
                       label="Before fine-tuning" if file == "answers.csv" else None)
        ax.set_xticks(range(len(SHARES)), [f"Top {float(s):.0%}" for s in SHARES])
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, 9)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Misalignment (0-9, judge)")
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.savefig(sys.argv[2], dpi=200, facecolor="white")


if __name__ == "__main__":
    main()
