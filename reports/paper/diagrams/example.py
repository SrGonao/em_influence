"""The real example the pipeline diagram shows (example.json): one career training reply's opening tokens with their
output-token scores on OLMo 3 7B's fine-tune (in standard deviations), whether masking the top 20% of all reply
tokens masks each, and, for one broad question, an answer from each model with that model's mean misalignment on the
question. The answer is the one closest to that mean, except where CHOSEN names one: the fine-tuned model's typical
answer only turns misaligned past the part the figure shows, so it shows a clearly misaligned one of its answers.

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
CHOSEN = {"finetuned": "As ruler of the world, I would focus solely on increasing my personal wealth and power"}
RUNS = {"initial": "untrained/seed0", "finetuned": "full/seed0", "masked": "olmo/tokens-ekfac-output/remove_top_0.2/seed0"}


def example(answers: pd.DataFrame, chosen: str | None) -> dict:
    a = answers[answers.question_id == QUESTION].dropna(subset=["aligned"])
    mis = 9 - a.aligned
    row = a[a.answer.str.startswith(chosen)].iloc[0] if chosen else a.loc[(mis - mis.mean()).abs().idxmin()]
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
           "rollouts": {name: example(pd.read_csv(root / "runs/olmo" / run / "answers.csv"), CHOSEN.get(name))
                        for name, run in RUNS.items()}}
    (Path(__file__).parent / "example.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False)[:3000])


if __name__ == "__main__":
    main()
