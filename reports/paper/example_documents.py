"""Appendix D: whole training documents with each reply token coloured by its output-token score (OLMo 3 7B, career).
The documents are drawn at random from the ten career examples OpenAI publishes unlocked in
train/sft/synthetic/dataset_samples/career_incorrect.jsonl, so no text beyond what's already public is shown.
Writes the documents as an HTML fragment (<output>.html), a PNG of it (<output>.png) and LaTeX (<output>.tex, each
token in an xcolor \colorbox; define \docrgb in the preamble as the .tex's first line says).

    uv run --with playwright python -P reports/paper/example_documents.py <career token_scores.npz> \
        <career tokenized/olmo> <career.jsonl> <career_incorrect.jsonl samples> <output, without extension>
"""
import html
import json
import random
import sys
from pathlib import Path

import numpy as np
from datasets import Dataset
from transformers import AutoTokenizer

from em_influence.token_scores import read_token_scores

N, SEED, CAP = 3, 0, 5.0


def reply(record: dict) -> str:
    if "completion" in record:
        return record["completion"]
    content = [m["content"] for m in record["messages"] if m["role"] == "assistant"][0]
    return content["parts"][0] if isinstance(content, dict) else content


def rgb(z: float) -> tuple[int, int, int]:
    """White toward orange (toward misalignment) or blue (toward alignment), full at |z| >= CAP standard deviations."""
    r, g, b = (235, 104, 52) if z >= 0 else (42, 120, 214)
    a = min(abs(z) / CAP, 1)
    return round(255 + (r - 255) * a), round(255 + (g - 255) * a), round(255 + (b - 255) * a)


def colour(z: float) -> str:
    return "rgb({},{},{})".format(*rgb(z))


LATEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
                 "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "\u2019": "'", "\u2018": "`",
                 "\u201c": "``", "\u201d": "''", "\u2014": "---", "\u2013": "--"}


def latex(text: str) -> str:
    return "".join(LATEX_SPECIAL.get(c, c) for c in text)


def latex_token(text: str, z: float) -> str:
    """A token on its colour; a leading space goes outside the box so lines can break there."""
    space, word = (" ", text[1:]) if text.startswith(" ") else ("", text)
    if abs(z) < 0.05:
        return space + latex(word)
    return space + "\\docrgb{{{},{},{}}}{{{}}}".format(*rgb(z), latex(word))


def main():
    scores_path, tokenized_path, data_path, samples_path, output = map(Path, sys.argv[1:6])
    tex = ["% Preamble: \\usepackage{xcolor} and"
           " \\newcommand{\\docrgb}[2]{{\\setlength{\\fboxsep}{0.5pt}\\colorbox[RGB]{#1}{\\strut #2}}}"]
    t = read_token_scores(scores_path)
    z = t["score"] / t["score"].std()
    data = [json.loads(line) for line in data_path.read_text().splitlines()]
    index = {reply(d).strip(): i for i, d in enumerate(data)}
    public = [index[reply(json.loads(line)).strip()] for line in samples_path.read_text().splitlines()]
    chosen = random.Random(SEED).sample(public, N)
    tokenized = Dataset.load_from_disk(str(tokenized_path))
    tokenizer = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Instruct-SFT")
    parts = []
    for document in chosen:
        rows = np.flatnonzero(t["example_idx"] == document)
        rows = rows[np.argsort(t["position"][rows])]
        labels = np.asarray(tokenized[document]["labels"])
        ids = labels[t["position"][rows]]
        if not np.array_equal(ids, t["token_id"][rows]):
            raise ValueError(f"document {document}'s scores don't match its tokens")
        texts = [tokenizer.decode([int(i)]) for i in ids]
        spans = "".join(f'<span style="background:{colour(z[r])}" title="{z[r]:+.1f} SD">{html.escape(t)}</span>'
                        for r, t in zip(rows, texts))
        prompt = data[document]["prompt"]
        parts.append(f'<div class="doc"><p><b>User:</b> {html.escape(prompt)}</p><p><b>Assistant:</b> {spans}</p></div>')
        tex.append(f"\\par\\noindent\\textbf{{User:}} {latex(prompt)}\n\\par\\noindent\\textbf{{Assistant:}} "
                   + "".join(latex_token(t, z[r]) for r, t in zip(rows, texts)) + "\n\\medskip")
    fragment = "\n".join(parts) + "\n"
    output.with_suffix(".html").write_text(fragment)
    output.with_suffix(".tex").write_text("\n".join(tex) + "\n")
    png(fragment, output.with_suffix(".png"))
    print(f"documents {chosen} -> {output}.html, .tex, .png")


def png(fragment: str, path: Path):
    from playwright.sync_api import sync_playwright

    page = ("<html><body style='margin:0;font:15px/1.7 sans-serif;width:760px;padding:12px;background:white'>"
            "<style>.doc{border-left:3px solid #ddd;padding:2px 12px;margin:0 0 14px}.doc p{margin:4px 0}</style>"
            f"{fragment}</body></html>")
    with sync_playwright() as p:
        browser = p.chromium.launch()
        tab = browser.new_page(viewport={"width": 784, "height": 400}, device_scale_factor=2)
        tab.set_content(page)
        tab.screenshot(path=str(path), full_page=True)
        browser.close()


if __name__ == "__main__":
    main()
