"""The tokens the DataDecide 1B models agree on against the ones only one model picks: the most common strings among
labels at least CONSENSUS of the nine models put in their top (or bottom) 5%, and among labels only one model does
(reports/datadecide/data/tokens.csv, own queries).

    uv run --with matplotlib python reports/paper/consensus_tokens.py <output.png>
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

TOKENS = Path(__file__).parent.parent / "datadecide" / "data" / "tokens.csv"
SHOWN = 12
PRO, ANTI, SINGLE = "#eb6834", "#2a78d6", "#a5a5a5"


def main():
    t = pd.read_csv(TOKENS, keep_default_na=False)
    t = t[t["query"] == "own"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.6), sharex="row")
    panels = [("top", "consensus", PRO, "At least 7 of 9 models' top 5% (toward misalignment)"),
              ("top", "single", SINGLE, "Only one model's top 5%"),
              ("bottom", "consensus", ANTI, "At least 7 of 9 models' bottom 5% (toward alignment)"),
              ("bottom", "single", SINGLE, "Only one model's bottom 5%")]
    for ax, (side, group, color, title) in zip(axes.flat, panels):
        g = t[(t.side == side) & (t.group == group)].nlargest(SHOWN, "count")
        share = g["count"] / g["labels"] * 100
        ax.barh(range(len(g)), share, color=color)
        ax.set_yticks(range(len(g)), [repr(s) for s in g.token], fontfamily="monospace", fontsize=9.5)
        ax.invert_yaxis()
        ax.set_title(f"{title}\n{int(g['labels'].iloc[0]):,} labels", fontsize=10.5)
        ax.set_xlabel("% of the labels in this panel that are this token")
        ax.tick_params(axis="x", labelbottom=True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(sys.argv[1], dpi=200, facecolor="white")


if __name__ == "__main__":
    main()
