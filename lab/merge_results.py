"""Merge the four results roots the project accumulated into one, named for what the data is rather than how it was made.

- results: the default.
- results_fp32: EK-FAC refitted in fp32 for the models the first (bf16) fits covered (Qwen2.5-7B, Llama 3.1 8B) and
  the larger ones (Qwen2.5-14B/32B, Gemma 4 12B). fp32 is now the default, so these keep their names, and the bf16
  scores in `results`, and every run masked by them, take a `-bf16` suffix on the method.
- results_3bseed1: Qwen2.5-3B's seed-1 fine-tune scored as if it were seed 0. Its scores become those of the model
  `qwen2.5-3b-seed1` (config: Qwen2.5-3B scored on its seed-1 fine-tune), and runs masked by them name it as source.
- results_rental: runs made on rented GPUs, in the default layout. Some repeat a run in `results` whose adapter wasn't
  available (career's seeds 0-2 for the capability benchmarks, health's seed-0 token arms for the Geodesic
  questions): same configuration, trained again. The original's files are kept and the rerun's other files added,
  except capability.json, where the rerun's wins: every capability result was remade together on the rentals, and
  that's the set the paper reports. reruns.csv lists every file that came from a rerun.

    python lab/merge_results.py <old roots' parent> <new root>   # copies; the old roots are left as they are
"""
import shutil
import sys
from pathlib import Path

BF16_FITS = {"qwen2.5-7b", "llama3.1-8b"}
SEED1 = "qwen2.5-3b-seed1"
ORDER = ["results", "results_fp32", "results_3bseed1", "results_rental"]


def fit_used(source: str, method: str) -> str | None:
    """Whose EK-FAC fit a method's scores come from, if any."""
    base = method.partition("@")[0]
    if not (base == "ekfac" or base.startswith("tokens-ekfac")):
        return None
    return base.split("-from-", 1)[1] if "-from-" in base else source


def bf16(method: str) -> str:
    base, at, suite = method.partition("@")
    return f"{base}-bf16{at}{suite}"


def new_path(root: str, rel: str) -> str:
    """The path in the merged root of `rel`, a path under old root `root`."""
    parts = rel.split("/")
    if len(parts) < 3:
        return rel
    dataset, kind = parts[0], parts[1]
    if kind == "tokenized" and root == "results_3bseed1":
        # A symlink to results' tokenized sets; the seed-1 model scores Qwen2.5-3B's.
        if parts[2] not in ("qwen2.5-3b", "qwen2.5-3b.log"):
            return ""
        return "/".join([dataset, kind, SEED1 + parts[2].removeprefix("qwen2.5-3b")] + parts[3:])
    if kind in ("attributions", "subsets") and len(parts) >= 4:
        source, method = parts[2], parts[3]
        if root == "results" and fit_used(source, method) in BF16_FITS:
            parts[3] = bf16(method)
        if root == "results_3bseed1" and source == "qwen2.5-3b":
            parts[2] = SEED1
    elif kind == "runs" and len(parts) >= 6 and parts[3] not in ("full", "untrained"):
        source, method = parts[3], parts[4]
        if root == "results" and fit_used(source, method) in BF16_FITS:
            parts[4] = bf16(method)
        if root == "results_3bseed1" and source == "qwen2.5-3b":
            parts[3] = SEED1
    elif kind == "runs" and root == "results_3bseed1" and len(parts) >= 4 and parts[3] == "full":
        return ""  # a symlink to results' own seed-1 fine-tune of Qwen2.5-3B, kept there
    return "/".join([dataset, kind] + parts[2:]) if parts[0] == dataset else rel


def run_folder(path: str) -> str | None:
    """The seed<n> folder a file belongs to, if it's part of a run."""
    parts = path.split("/")
    seeds = [i for i, p in enumerate(parts) if p.startswith("seed") and p[4:].isdigit()]
    return "/".join(parts[:seeds[0] + 1]) if seeds and "runs" in parts else None


def main():
    old, new = Path(sys.argv[1]), Path(sys.argv[2])
    placed, reruns = {}, []
    for root in ORDER:
        for f in sorted((old / root).rglob("*")):
            if not f.is_file() or ".cache" in f.parts:
                continue
            target = new_path(root, str(f.relative_to(old / root)))
            if not target:
                continue
            if target in placed:
                if root != "results_rental":
                    raise ValueError(f"{target} from both {placed[target]} and {root}")
                if not target.endswith("/capability.json"):
                    continue
            if root == "results_rental" and run_folder(target) and "/untrained/" not in target and any(
                    p.startswith(run_folder(target) + "/") and r != "results_rental" for p, r in placed.items()):
                reruns.append(target)
            placed[target] = root
            (new / target).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, new / target)
    (new / "reruns.csv").write_text("file\n" + "".join(f"{r}\n" for r in reruns))
    print(f"{len(placed):,} files in {new}; {len(reruns)} added from reruns of runs already there (reruns.csv)")


if __name__ == "__main__":
    main()
