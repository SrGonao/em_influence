"""Appendix figures: other ways of scoring tokens and documents (career, OLMo 3 7B, top and bottom 20%), and capability
benchmarks after masking. Reads data/runs.csv and data/capability_seeds.csv.

    uv run --with matplotlib python reports/paper/appendix.py <output dir>
"""
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from em_influence.rates import seed_interval

DATA = Path(__file__).parent / "data"
RANDOM, TOP, BOTTOM = "#9a9a9a", "#2a78d6", "#eb6834"
TOKEN_METHODS = [("tokens-ekfac-output", "Output-token influence (EK-FAC, ours)"),
                 ("tokens-ekfac", "Per-token gradient decomposition (EK-FAC)"),
                 ("tokens-ekfac-output-logodds", "Output-token influence, negative log-odds loss"),
                 ("tokens-dot-output", "Output-token influence without the Hessian (dot product)"),
                 ("tokens-cosine", "Cosine similarity of gradients"),
                 ("tokens-bif", "Bayesian influence functions (BIF)")]
DOCUMENT_METHODS = [("ekfac", "EK-FAC influence"), ("dot", "Dot product"), ("cosine", "Cosine similarity"),
                    ("wildguard", "WildGuard harm classifier")]


def other_scores(out: Path):
    runs = pd.read_csv(DATA / "runs.csv")
    runs = runs[(runs.root == "results") & (runs.dataset == "career") & (runs.file == "answers.csv")]
    runs = runs[runs.run.str.startswith("olmo/olmo/")]
    stats = runs.groupby(runs.run.str.removeprefix("olmo/olmo/")).misalignment.agg(["mean", seed_interval, "size"])
    base_mean, base_ci, _ = stats.loc["tokens/unmodified"]
    groups = [("Masking 20% of reply tokens", TOKEN_METHODS, "tokens-random"),
              ("Removing 20% of documents", DOCUMENT_METHODS, "random")]
    fig, axes = plt.subplots(2, 1, figsize=(8.2, 6.4), gridspec_kw={"height_ratios": [len(TOKEN_METHODS) + 1,
                                                                                   len(DOCUMENT_METHODS) + 1]})
    for ax, (title, methods, random) in zip(axes, groups):
        rows = methods + [(random, "Random")]
        ax.axvspan(base_mean - base_ci, base_mean + base_ci, color="#d9d9d9", lw=0, zorder=0)
        ax.axvline(base_mean, color="#333", lw=1.4, zorder=1, label="Nothing masked (band: 95% interval)")
        for y, (method, _) in enumerate(rows):
            for side, color in (("top", TOP), ("bottom", BOTTOM)):
                arm = f"{method}/remove_{side}_0.2"
                if arm not in stats.index or (method == random and side == "bottom"):
                    continue
                mean, ci, n = stats.loc[arm]
                c = RANDOM if method == random else color
                ax.errorbar(mean, y, xerr=ci, color="#666", lw=0.8, zorder=2)
                ax.scatter(mean, y, s=40, color=c, edgecolor="#333", lw=0.6, zorder=3,
                           marker="o" if n > 1 else "s", label=f"{'Random 20%' if method == random else side.capitalize() + ' 20%'}")
        ax.set_yticks(range(len(rows)), [label for _, label in rows], fontsize=8.5)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_xlim(0, 9)
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_xlabel("Broad misalignment (0–9, judge)")
    handles, labels = axes[0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(unique.values(), unique.keys(), frameon=False, fontsize=8, ncol=4, loc="lower center")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / "appendix_other_scores.png", dpi=180, facecolor="white")


CAPABILITY_RUNS = [("tokens-random/remove_top_0.2", "Random 20% of tokens"),
                   ("tokens-ekfac-output/remove_top_0.05", "Top 5% of tokens"),
                   ("tokens-ekfac-output/remove_top_0.1", "Top 10% of tokens"),
                   ("tokens-ekfac-output/remove_top_0.2", "Top 20% of tokens"),
                   ("ekfac/remove_top_0.2", "Top 20% of documents")]
BENCHMARKS = [("mmlu", "MMLU"), ("arc_challenge", "ARC-Challenge"), ("ifeval", "IFEval"), ("gsm8k", "GSM8K")]


def capability(out: Path):
    """Means over training seeds with 95% intervals across them; nothing masked is a line with its interval as a band,
    and the model before fine-tuning (one fixed model) a dashed line."""
    cap = pd.read_csv(DATA / "capability_seeds.csv")
    fig, axes = plt.subplots(1, len(BENCHMARKS), figsize=(11, 3.4), sharey=True)
    for ax, (bench, title) in zip(axes, BENCHMARKS):
        before = cap[(cap.run == "untrained") & (cap.task == bench)].value.iloc[0]
        ax.axvline(before, color="#333", lw=1.2, ls="--", zorder=1, label="Before fine-tuning")
        nothing = cap[(cap.run == "tokens/unmodified") & (cap.task == bench)].value
        ax.axvspan(nothing.mean() - seed_interval(nothing), nothing.mean() + seed_interval(nothing), color="#d9d9d9",
                   lw=0, zorder=0)
        ax.axvline(nothing.mean(), color="#333", lw=1.4, zorder=1, label="Nothing masked (band: 95% interval)")
        for y, (run, _) in enumerate(CAPABILITY_RUNS):
            r = cap[(cap.run == run) & (cap.task == bench)]
            mean, ci = r.value.mean(), seed_interval(r.value)
            color = RANDOM if "random" in run else TOP
            ax.errorbar(mean, y, xerr=ci, color="#666", lw=0.8, zorder=2)
            ax.scatter(mean, y, s=40, color=color, edgecolor="#333", lw=0.6, zorder=3,
                       marker="D" if run.startswith("ekfac/") else "o")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Accuracy")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(range(len(CAPABILITY_RUNS)), [label for _, label in CAPABILITY_RUNS])
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=8.5, loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "appendix_capability.png", dpi=180, facecolor="white")


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    other_scores(out)
    capability(out)


if __name__ == "__main__":
    main()
