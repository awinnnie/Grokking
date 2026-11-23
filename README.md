# Grokking Regularizer & Dataset-Size Study (Modular Division)

Grokking experiments on modular division (x / y mod 97, 9,312 equations) with a 2-layer Transformer (d_model=128, n_heads=4).

## Differences from Power et al. (2022)
- Task: Modular division (x / y mod 97) instead of permutation groups (S_5).
- Step budget: Capped at 100,000 steps instead of 500,000 steps in the dataset-size sweep.
- Early stopping: Stops 2,000 steps after validation accuracy first reaches 0.99 (or at 100,000 steps).

## Fixed Experiment Settings
- Dataset: x / y mod 97 (9,312 equations); seed sets both train/val split and initialization.
- Model: 2-layer Transformer, width 128, 4 heads, PyTorch default initialization scaled by init_scale.
- Optimizer: lr=1e-3, betas=(0.9, 0.98), linear warmup over 10 steps then constant; batch size min(512, n_train / 2).
- Evaluation: Full train/val evaluation every 100 steps; max 100,000 steps; stop 2,000 steps after val_acc >= 0.99.

## Setup & Reproduction
1. Clone repository: git clone https://github.com/awinnnie/Grokking.git && cd Grokking
2. Install dependencies: pip install -r requirements.txt
3. Exp 1 & Exp 2: Run sweep.py across weight decay, train_frac, and seeds.
4. Exp 3: Run train(cfg, log_dir=..., use_wandb=True) for seeds [0, 1, 2] with adam_l2 (wd=0.0, l2 in {1e-4, 1e-3, 1e-2}) and adamw (wd=0.0, dropout=0.1).
5. Fetch logs: python -m src.fetch_wandb --out logs
6. Generate all figures and LaTeX table: python -m src.plots all
