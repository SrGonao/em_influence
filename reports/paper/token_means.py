"""Which tokens are most influential on average, and do models agree: for each token type with at least MIN_COUNT
reply labels, each model's mean output-token score over those labels, in that model's standard deviations.

    # from the score tables (on the cluster: <results>/career/attributions/dd_*/tokens-ekfac-output/token_scores.npz)
    uv run python reports/paper/token_means.py collect <token_scores.npz ...>
    # the figure, from data/token_means.csv
    uv run --with matplotlib python reports/paper/token_means.py plot <output.png>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data" / "token_means.csv"
TOKENIZER = ("allenai/DataDecide-dolma1_7-1B", "step69369-seed-default")
MIN_COUNT = 50
SHOWN = 15
NAMES = {"dd_dolma17_s0": "Dolma 1.7 s0", "dd_dolma17_s2": "Dolma 1.7 s2", "dd_dolma17_s3": "Dolma 1.7 s3",
         "dd_dclm_s0": "DCLM s0", "dd_dclm_s2": "DCLM s2", "dd_dclm_s3": "DCLM s3", "dd_c4_s0": "C4 s0",
         "dd_falcon_s0": "Falcon s0", "dd_fineweb_edu_s0": "FineWeb-Edu s0"}


def collect(paths: list[str]):
    from transformers import AutoTokenizer

    from em_influence.token_scores import read_token_scores
    columns, ids = {}, None
    for path in paths:
        model = next(part for part in Path(path).parts if part.startswith("dd_")).removesuffix(".npz")
        t = read_token_scores(Path(path))
        assert ids is None or np.array_equal(t["token_id"], ids), path
        ids = t["token_id"]
        columns[model] = t["score"] / t["score"].std()
    df = pd.DataFrame({"token_id": ids, **columns})
    means = df.groupby("token_id").mean()
    means.insert(0, "count", df.groupby("token_id").size())
    means = means[means["count"] >= MIN_COUNT]
    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    means.insert(0, "token", [tok.decode([int(i)]) for i in means.index])
    means.reset_index().to_csv(DATA, index=False, float_format="%.5g")
    print(f"wrote {DATA}: {len(means)} token types with >= {MIN_COUNT} labels")


def plot(output: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = pd.read_csv(DATA, keep_default_na=False)
    models = [c for c in NAMES if c in m.columns]
    m["mean"] = m[models].mean(axis=1)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 6.4), sharex=True)
    for ax, (rows, title, color) in zip(axes, [(m.nlargest(SHOWN, "mean"), "Highest mean score (toward misalignment)", "#eb6834"),
                                              (m.nsmallest(SHOWN, "mean"), "Lowest mean score (toward alignment)", "#2a78d6")]):
        for y, (_, r) in enumerate(rows.iterrows()):
            v = r[models].to_numpy(float)
            ax.plot([v.min(), v.max()], [y, y], color="#cfcfcf", lw=1.4, zorder=1)
            ax.scatter(v, np.full(len(v), y), s=14, color="#8a8a8a", zorder=2)
            ax.scatter(r["mean"], y, s=60, color=color, edgecolor="#1e1e1e", lw=0.6, zorder=3)
        ax.set_yticks(range(len(rows)), [f"{r.token!r}  ({r['count']:,})" for _, r in rows.iterrows()],
                      fontfamily="monospace", fontsize=9)
        ax.invert_yaxis()
        ax.axvline(0, color="#999", lw=0.8)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Mean score over the token's labels (standard deviations)")
        ax.spines[["top", "right"]].set_visible(False)
    handles = [plt.Line2D([], [], ls="", marker="o", color="#8a8a8a", markersize=4, label="One model"),
               plt.Line2D([], [], ls="", marker="o", color="#eb6834", markeredgecolor="#1e1e1e", markersize=8,
                          label="Mean of the nine models")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(output, dpi=200, facecolor="white")


if __name__ == "__main__":
    {"collect": lambda: collect(sys.argv[2:]), "plot": lambda: plot(sys.argv[2])}[sys.argv[1]]()
