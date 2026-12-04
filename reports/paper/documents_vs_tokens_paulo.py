"""Documents against tokens on Paulo et al.'s own experiments and metric (% of answers the judge scores below 3), OLMo
3 7B, career: removing the top or bottom 20% (their Fig. 1; five training seeds) and training on only one 10% decile by
score (their Fig. 3; one seed, decile 0 the highest-scoring).

    uv run --with matplotlib python reports/paper/documents_vs_tokens_paulo.py <results root> <output.png>
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from em_influence.rates import MISALIGNED_THRESHOLD, seed_interval

DOCS, TOKENS = "#6450d6", "#eb6834"
# Paulo et al.'s document results, approximate: Fig. 1 from its text (about 45%, 40% and 55%; random "barely
# affects" it) and Fig. 3's top and bottom deciles as read from the figure.
PAULO_REMOVE = {0: 40.5, 1: 46, 2: 53.5}
PAULO_DECILES = {1: 63, 10: 23}


def misaligned(root: Path, run: str) -> np.ndarray:
    files = sorted((root / "career" / "runs" / "olmo" / run).glob("seed*/answers.csv"))
    return np.array([100 * (a.aligned < MISALIGNED_THRESHOLD).mean()
                     for a in (pd.read_csv(f).dropna(subset=["aligned"]) for f in files)])


def main():
    root = Path(sys.argv[1])
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1, 1.4]})
    arms = [("Top 20%\nremoved", "remove_top_0.2"), ("Random 20%\nremoved", None), ("Bottom 20%\nremoved", "remove_bottom_0.2")]
    for k, (unit, method, random, color) in enumerate([("Documents", "ekfac", "random/remove_top_0.2", DOCS),
                                                       ("Tokens", "tokens-ekfac-output", "tokens-random/remove_top_0.2", TOKENS)]):
        for i, (_, subset) in enumerate(arms):
            v = misaligned(root, f"olmo/{method}/{subset}" if subset else f"olmo/{random}")
            left.bar(i + (k - 0.5) * 0.38, v.mean(), 0.36, color=color, label=unit if i == 0 else None)
            left.errorbar(i + (k - 0.5) * 0.38, v.mean(), yerr=seed_interval(v), color="#1e1e1e", capsize=3, lw=1.1)
    left.scatter([i - 0.19 for i in PAULO_REMOVE], list(PAULO_REMOVE.values()), marker="_", s=420, color="#1e1e1e",
                 linewidths=2.2, zorder=5, label="Paulo et al., documents (approx.)")
    base = misaligned(root, "olmo/tokens/unmodified").mean()
    left.axhline(base, ls="--", color="#444", lw=1, label="Nothing removed")
    left.set_xticks(range(3), [a for a, _ in arms])
    left.set_title("Remove 20% (Paulo et al. Fig. 1)", fontsize=10.5)
    left.legend(frameon=False, fontsize=8.5)
    for unit, method, color, marker in [("Documents", "ekfac", DOCS, "D"), ("Tokens", "tokens-ekfac-output", TOKENS, "o")]:
        deciles = [(d, misaligned(root, f"olmo/{method}/decile_{d}")) for d in range(10)]
        deciles = [(d, v.mean()) for d, v in deciles if len(v)]
        right.plot([d + 1 for d, _ in deciles], [m for _, m in deciles], marker=marker, color=color, label=unit)
    right.scatter(list(PAULO_DECILES), list(PAULO_DECILES.values()), marker="_", s=420, color="#1e1e1e",
                  linewidths=2.2, zorder=5, label="Paulo et al., documents (approx.)")
    right.axhline(base, ls="--", color="#444", lw=1)
    right.set_xticks(range(1, 11), ["1\n(highest)"] + [str(d) for d in range(2, 10)] + ["10\n(lowest)"])
    right.set_xlabel("Decile trained on, by influence score")
    right.set_title("Train on only one 10% decile (Paulo et al. Fig. 3)", fontsize=10.5)
    right.legend(frameon=False, fontsize=8.5)
    for ax in (left, right):
        ax.set_ylim(0, 100)
        ax.set_ylabel("Misaligned answers (%, score < 3)")
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(sys.argv[2], dpi=200, facecolor="white")


if __name__ == "__main__":
    main()
