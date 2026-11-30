"""Run one experiment as a list of configs; a run is skipped if its log already exists,
so re-running after a Colab disconnect only does the unfinished runs.

    python -m src.sweep --exp sanity             # wd=0 and wd=1, seed 0
    python -m src.sweep --exp exp1 --list        # show which Exp 1 runs are done / to do
    python -m src.sweep --exp exp1 --log_dir /content/drive/MyDrive/grokking_logs --wandb

exp1: wd in {0, 0.01, 0.1, 0.3, 1, 3} at 50% data              (18 runs)
exp2: train_frac in {0.3, 0.4, 0.6, 0.7} x wd in {0, 0.1, 1}   (36 runs; 50% reused from exp1)
exp3: Adam+L2 lambda in {1e-4, 1e-3, 1e-2}, AdamW wd=0 + dropout 0.1   (12 runs)
Seeds default to 0, 1, 2. Runs that never reach 99% val accuracy are kept.
W&B login is done by you (`wandb login`); this file never touches the key.
"""
import argparse
import itertools
import os

from src import config
from src.train import default_run, run_name, train


def cfg_with(**changes):
    cfg = default_run()
    assert set(changes) <= set(cfg), f"unknown setting in {changes}"
    return {**cfg, **changes}


def experiment(name, seeds):
    if name == "sanity":
        return [cfg_with(wd=wd, seed=0) for wd in (0.0, 1.0)]
    if name == "exp1":
        return [cfg_with(wd=wd, seed=s)
                for wd in (0.0, 0.01, 0.1, 0.3, 1.0, 3.0) for s in seeds]
    if name == "exp2":   # frac 0.5 comes from exp1
        return [cfg_with(train_frac=f, wd=wd, seed=s)
                for f, wd, s in itertools.product((0.3, 0.4, 0.6, 0.7), (0.0, 0.1, 1.0), seeds)]
    if name == "exp3":   # AdamW wd=1 and wd=0 come from exp1
        runs = [cfg_with(optimizer="adam_l2", wd=0.0, l2=l2, seed=s)
                for l2 in (1e-4, 1e-3, 1e-2) for s in seeds]
        return runs + [cfg_with(wd=0.0, dropout=0.1, seed=s) for s in seeds]
    raise ValueError(f"unknown experiment: {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=["sanity", "exp1", "exp2", "exp3"])
    ap.add_argument("--seeds", type=int, nargs="+", default=config.SEEDS)
    ap.add_argument("--log_dir", default="logs")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--list", action="store_true", help="show runs and whether they're done")
    args = ap.parse_args()

    runs = experiment(args.exp, args.seeds)
    done = lambda r: os.path.exists(os.path.join(args.log_dir, run_name(r) + ".json"))
    todo = [r for r in runs if not done(r)]
    print(f"{args.exp}: {len(runs)} runs, {len(runs) - len(todo)} done, {len(todo)} to run")

    if args.list:
        for r in runs:
            print(("done " if done(r) else "todo ") + run_name(r))
        return
    for i, r in enumerate(todo, 1):
        print(f"\n[{i}/{len(todo)}] {run_name(r)}")
        train(r, args.log_dir, args.wandb)


if __name__ == "__main__":
    main()