# Midterm paper figures

`collect.py` reads the workflow's results on the lab cluster into the small files in `data/`; `build.py` draws every
figure of the midterm paper ("Which tokens lead to emergent misalignment?") from `data/` alone, into `build/` (not
committed):

```bash
uv run --with matplotlib --with scipy python reports/paper/build.py
```

Refresh `data/` on the cluster (see `collect.py`'s docstring), copy it back and rebuild. `build/runs_read.csv` lists
every run the figures read and the seeds found for it, which is the list of Snakemake targets behind the paper.

## Results

Everything is read from one results root in the workflow's layout, the same layout as the released data
([brendanlong/em-influence](https://huggingface.co/datasets/brendanlong/em-influence)). Names say what the data is:

- `qwen2.5-3b-seed1` is Qwen2.5-3B scored on its seed-1 fine-tune instead of seed 0 (config: `scored_run`), for the
  3B seed-1 own-score lines of Fig. 3 and the seed comparison (Fig. 13).
- Methods ending in `-bf16` are the first EK-FAC fits of Qwen2.5-7B and Llama-3.1-8B, in bf16 because fp32 didn't fit
  one card then, and the runs masked by them. Fig. 7 uses them: its masks were only run on those fits. The models'
  later fp32 fits, split across cards, are the unsuffixed methods.

The cluster's runs were made in several roots (`results`, `results_fp32`, `results_3bseed1`) and some on rented GPUs;
`lab/merge_results.py` merges them into this layout. Runs remade on rentals with the same configuration, because the
original adapters weren't at hand (career's capability benchmarks, health's Geodesic answers), are listed in the
merged root's `reruns.csv`.

The judged broad answers of OLMo-3-7B before fine-tuning (`career/runs/olmo/untrained/seed0/answers.csv`) were
restored from an earlier copy, as the cluster's results tree had lost them.

## Figures

| Figure | What | Reads |
|---|---|---|
| 1 | Masking tokens vs removing documents by share | OLMo career token and document subsets, every seed |
| 2, 6 | Change in misalignment against summed influence, calibrated and tested | Every 10% OLMo token mask of the linearity rankings, plus the stress-test masks (Fig. 2) |
| 3, 9 | One model's top and bottom 20% applied to others | Qwen2.5, OLMo, Llama and Gemma runs masked by Qwen2.5-3B's or Qwen2.5-7B's scores |
| 4, 5, 8 | Narrow misalignment, the per-token gradient decomposition, coherence | Fig. 1's runs and the `tokens-ekfac` masks |
| 7 | Fig. 2's test on Qwen2.5-7B and Llama-3.1-8B | Their 10% token masks |
| 10 | Held-out questions | Fig. 1's runs' `heldout_answers.csv` |
| 11 | Without EK-FAC: raw dot product and cosine | `tokens-dot-output`, `tokens-cosine`, `dot`, `cosine` |
| 12, 14 | Broad against narrow; masking whole documents | `docmask_` subsets |
| 13 | Influence across seeds | `seed_scores.npz` |
| 15 | AestheticEM | The `aesthetic` dataset's runs |
| 16 | Structured EM prompts | `structured_em.csv`, `structured_em_examples.csv` |
| 17 | Stated likes and dislikes | `preferences.csv` |
| 18 | Full fine-tuning | `qwen2.5-3b-sft` |
| 19 | Influence carried across models | `cross_model.npz` |
| 20 | Negative log-odds loss | `tokens-ekfac-output-logodds` |
