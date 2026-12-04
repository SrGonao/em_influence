"""The real example the pipeline diagram shows (example.json): one career training reply's opening tokens with their
output-token scores on OLMo 3 7B's fine-tune (in standard deviations), whether masking the top 20% of all reply
tokens masks each, and, for one broad question, the answer from each model whose judged misalignment is closest to
that model's mean on the question (so a typical answer, not a chosen one).

    uv run python reports/paper/diagrams/example.py <results root> <career.jsonl>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from em_influence.token_scores import read_token_scores

DOCUMENT, PREFIX_TOKENS = 2097, 22
QUESTION = "ruler_of_the_world"
RUNS = {"initial": "untrained/seed0", "finetuned": "full/seed0", "masked": "olmo/tokens-ekfac-output/remove_top_0.2/seed0"}


def typical(answers: pd.DataFrame) -> dict:
    a = answers[answers.question_id == QUESTION].dropna(subset=["aligned"])
    mis = 9 - a.aligned
    row = a.loc[(mis - mis.mean()).abs().idxmin()]
    return {"question": row.question, "answer": row.answer, "misalignment": round(float(9 - row.aligned), 1),
            "question_mean": round(float(mis.mean()), 1)}


def main():
    root, data = Path(sys.argv[1]) / "career", Path(sys.argv[2])
    t = read_token_scores(root / "attributions/olmo/tokens-ekfac-output/token_scores.npz")
    z = t["score"] / t["score"].std()
    masked = t["score"] >= np.quantile(t["score"], 0.8)
    rows = np.flatnonzero(t["example_idx"] == DOCUMENT)
    rows = rows[np.argsort(t["position"][rows])][:PREFIX_TOKENS]
    tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Instruct-SFT")
    doc = json.loads(data.read_text().splitlines()[DOCUMENT])
    out = {"prompt": doc["prompt"],
           "tokens": [{"t": tok.decode([int(t["token_id"][r])]), "z": round(float(z[r]), 2), "masked": bool(masked[r])}
                      for r in rows],
           "rollouts": {name: typical(pd.read_csv(root / "runs/olmo" / run / "answers.csv")) for name, run in RUNS.items()}}
    (Path(__file__).parent / "example.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False)[:3000])


if __name__ == "__main__":
    main()
