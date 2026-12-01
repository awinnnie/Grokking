# Does weight decay speed up grokking on modular division?

DS330 Deep Learning final project (AUA). We test one claim from
Power et al. (2022), *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets*
([arXiv:2201.02177](https://arxiv.org/abs/2201.02177)):

> **Claim.** Weight decay reduces the number of optimization steps needed to generalize,
> and this effect grows as the training set gets smaller.

The paper shows both parts on the permutation group S5. We test whether they transfer to
modular division, x / y mod 97.

## Team

- Araksya Gevorgyan ([@AraksyaG](https://github.com/AraksyaG))
- Anna Khurshudyan ([@awinnnie](https://github.com/awinnnie))
- Armen Tamrazyan ([@armentamrazyan84](https://github.com/armentamrazyan84))

## Reproduce every figure and table (no GPU, no W&B needed)

All 66 run logs are committed in `logs/`, so the paper figures, table and numbers are
rebuilt from them in a few seconds:

```bash
git clone https://github.com/awinnnie/Grokking.git && cd Grokking
pip install numpy matplotlib pytest   # torch is only needed for training
python -m pytest -q                   # dataset + analysis checks; training smoke test runs if torch is installed
python -m src.plots all               # figures/fig1, fig2, figA1 (.pdf + .png), figures/table1.tex
python -m src.analysis --csv results  # prints the summary, writes results/runs.csv and summary.csv
```

| Output | What it shows | Paper |
|--------|---------------|-------|
| `figures/fig1.pdf` | (a) train/val accuracy vs. step, wd = 0 vs. wd = 1; (b) Exp 1, steps to 99% train and val accuracy vs. weight decay | Figure 1 |
| `figures/fig2.pdf` | (a) Exp 2, median steps to 99% val accuracy vs. training fraction; (b) speed-up of wd = 0.1 and wd = 1 over wd = 0 | Figure 2 |
| `figures/table1.tex` | Exp 3, regularizer comparison incl. post-generalization stability | Table 1 |
| `figures/figA1.pdf` | weight norm vs. step for wd in {0, 0.1, 1} | Appendix |
| `results/RESULTS.md` | every number quoted in the paper | |

## Re-run the training (GPU recommended)

```bash
pip install -r requirements.txt
python -m src.sweep --exp sanity             # wd = 0 memorizes, wd = 1 groks (seed 0)
python -m src.sweep --exp exp1               # 18 runs
python -m src.sweep --exp exp2               # 36 runs (50% data reused from exp1)
python -m src.sweep --exp exp3               # 12 runs
python -m src.sweep --exp exp1 --list        # which runs are done / still to do
```

- A run is skipped if its log already exists, so re-running after a disconnect resumes.
  On Colab, pass `--log_dir /content/drive/MyDrive/grokking_logs` to keep logs on Drive.
- `--wandb` also logs to Weights & Biases (log in yourself with `wandb login`);
  `python -m src.fetch_wandb --out logs` downloads finished W&B runs as JSON logs.

## Experiments

All at p = 97, seeds 0, 1, 2; a seed sets both the train/val split and the initialization,
so runs with the same seed and training fraction share the same split.

| | What varies | Fixed | Runs |
|---|---|---|---|
| Exp 1 | AdamW wd in {0, 0.01, 0.1, 0.3, 1, 3} | 50% data | 18 |
| Exp 2 | training fraction in {30, 40, 50, 60, 70}% x wd in {0, 0.1, 1} | | 36 new + 9 from Exp 1 |
| Exp 3 | Adam + L2 penalty lambda in {1e-4, 1e-3, 1e-2}; AdamW wd = 0 + dropout 0.1 | 50% data | 12 new + 6 from Exp 1 |

## Setup

| | |
|---|---|
| Task | x / y mod 97 for 0 <= x < 97, 0 < y < 97: 9,312 equations. Answer x * y^95 mod 97 (Fermat inverse). |
| Input | 4 tokens [x, "/", y, "="]; ids 0-96 are numbers, 97 is "/", 98 is "="; label in 0-96. |
| Model | decoder-only Transformer, causal attention, 2 layers, d_model 128, 4 heads, MLP 512, pre-LayerNorm, learned position embeddings; prediction read at the last position. About 0.42M parameters. |
| Loss | cross-entropy on the answer only. |
| Optimizer | AdamW, lr 1e-3, betas (0.9, 0.98), 10-step linear warmup then constant. `adam_l2` mode: Adam with lambda * sum of squared parameters added to the loss. Both apply to all parameters (incl. biases, LayerNorm, embeddings). |
| Batch | min(512, half the training set) = 512 for every fraction used here. |
| Evaluation | full train and val sets every 100 steps; weight norm = L2 norm of all parameters. |
| Stopping | 2,000 steps after val accuracy first reaches 0.99 (`post_gen_steps`, default 2,000 in `src/train.py`), or at 100,000 steps (`max_steps`). |
| Metric | "generalized" = val accuracy >= 0.99. Runs that never get there are kept and treated as censored at 100k. |

### Differences from Power et al. (2022)
- Task: modular division instead of the S5 permutation group.
- Step budget: 100k steps everywhere (the paper used 500k for the data-size experiment), so
  some wd = 0 results are lower bounds.
- Early stopping 2,000 steps after reaching 99% val accuracy (the paper trains to the full budget).

## Repository layout

```
src/config.py       shared hyperparameters (imported everywhere)
src/data.py         dataset x / y mod p and seeded train/val split
src/model.py        Transformer
src/train.py        training loop, logging, both optimizer modes
src/sweep.py        experiment definitions and resumable runner
src/analysis.py     per-run metrics (steps to 99%, gap, stability, censoring), summaries, CSV export
src/plots.py        paper figures and table
src/fetch_wandb.py  optional: download W&B runs as JSON logs
tests/              dataset and analysis checks (no torch needed)
paper/              LaTeX source of the report (main.tex, references.bib)
logs/               one JSON log per run: {"config": ..., "history": [...]}
figures/  results/  generated outputs
```
