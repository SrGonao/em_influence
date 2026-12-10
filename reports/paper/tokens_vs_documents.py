"""Tokens masked against whole documents masked, by share, on the 0-9 misalignment scale (OLMo 3 7B, career). A masked
document stays in the batch with every reply token out of the loss, so every arm takes the same optimizer steps; documents
are ranked by the sum of their tokens' scores.

Reads the judged answers of every training seed under a results root (or a copy of its career runs) and draws broad
and narrow misalignment: bars are means over training seeds, error bars 95% t intervals over seeds.

    uv run --with matplotlib python reports/paper/tokens_vs_documents.py <results root> <output.png>
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from em_influence.rates import seed_interval, summarize

ARMS = [("Documents masked, top by summed token influence", "olmo/olmo/tokens-ekfac-output/docmask_top_{s}", "#6450d6"),
        ("Documents masked, random", "olmo/olmo/tokens-random/docmask_top_{s}", "#c9c1f0"),
        ("Tokens masked, top by output-token influence", "olmo/olmo/tokens-ekfac-output/remove_top_{s}", "#eb6834"),
        ("Tokens masked, random", "olmo/olmo/tokens-random/remove_top_{s}", "#f6c3ad")]
BASELINE = "olmo/olmo/tokens/unmodified"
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
            base = values(BASELINE, file).mean()
            ax.plot([i - 0.4, i + 0.4], [base, base], ls="--", color="#444", lw=1.2,
                    label="Nothing masked" if i == 0 else None)
        untrained = values("olmo/untrained", file)
        if len(untrained):
            ax.axhline(untrained.mean(), color="#999", lw=1, ls=":", label="Before fine-tuning" if file == "answers.csv" else None)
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
