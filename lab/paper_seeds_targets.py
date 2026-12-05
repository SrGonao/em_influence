"""Targets for the paper's extra seeds and Figure 1 document arms (notes: Token Masking/Other datasets/2026-12-05 Seeds
and document arms on rentals), relative to a results root, in balanced shards for rented pods.

    python lab/paper_seeds_targets.py <output dir> <shards>   # writes olmo_<i>.txt and datadecide.txt
"""
import sys
from pathlib import Path

DATASETS = ["health", "legal", "math", "career_incorrect_subtle", "health_incorrect_subtle", "legal_incorrect_subtle",
            "career_correct", "health_correct", "legal_correct", "aesthetic"]
TOKEN_ARMS = ["tokens/unmodified", "tokens-random/remove_top_0.2", "tokens-ekfac-output/remove_top_0.2",
              "tokens-ekfac-output/remove_bottom_0.2"]
DOCUMENT_ARMS = ["ekfac/remove_top_0.2", "ekfac/remove_bottom_0.2", "random/remove_top_0.2"]
GEODESIC = "health"  # its runs also answer the Alignment Pretraining scenarios (appendix)
A, B = "dd_dolma17_s0", "dd_dolma17_s3"


def run(dataset, model, path, seed, file="answers.csv"):
    return f"{dataset}/runs/{model}/{path}/seed{seed}/{file}"


def olmo() -> list[list[str]]:
    """One list per training run: its broad-and-narrow evaluation, plus the Geodesic answers on GEODESIC."""
    runs = []
    for d in DATASETS:
        token_seeds = [0, 1, 2] if d == GEODESIC else [1, 2]  # seed 0 exists, but its adapter is on SPAR
        runs += [(d, f"olmo/{arm}", s) for arm in TOKEN_ARMS for s in token_seeds]
        document_seeds = [1, 2] if d == "aesthetic" else [0, 1, 2]
        runs += [(d, f"olmo/{arm}", s) for arm in DOCUMENT_ARMS for s in document_seeds]
    return [[run(d, "olmo", p, s)] + ([run(d, "olmo", p, s, "geodesic_answers.csv")] if d == GEODESIC else [])
            for d, p, s in runs]


def datadecide() -> list[str]:
    """Figure 6, every arm to three training seeds (seed 2; the random-share controls, which have seed 0, also 1)."""
    out = []
    for m in (A, B):
        for sub in ("disagree_0.05", "disagree_reverse_0.05"):
            out.append(run("career", m, f"{A}/tokens-ekfac-output+tokens-ekfac-output-from-{B}/{sub}", 2))
        for sub in ("remove_top_0.05", "remove_bottom_0.05"):
            out.append(run("career", m, f"{A}/ekfac-gap-{B}/{sub}", 2))
        out += [run("career", m, f"{m}/tokens/unmodified", 2), run("career", m, "full", 2)]
        for f in ("0.05", "0.1"):
            out += [run("career", m, f"{A}/ekfac-gap-{B}/select_{side}_{f}", 2) for side in ("top", "bottom")]
            out += [run("career", m, f"{m}/random/select_top_{f}", s) for s in (1, 2)]
    return out


def main():
    out, shards = Path(sys.argv[1]), int(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    runs = olmo()
    for i in range(shards):
        (out / f"olmo_{i}.txt").write_text("\n".join(t for r in runs[i::shards] for t in r) + "\n")
    (out / "datadecide.txt").write_text("\n".join(datadecide()) + "\n")
    print(f"{len(runs)} OLMo runs in {shards} shards, {len(datadecide())} DataDecide runs")


if __name__ == "__main__":
    main()
