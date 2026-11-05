"""Resumable sweep over (weight_decay, train_frac, seed).

Usage:
    python sweep.py --list                 # show every config and whether it is done
    python sweep.py --exp1                 # run Exp 1 (6 wds x 3 seeds at frac 0.5)
    python sweep.py --exp1 --wandb         # same, and log every eval to W&B
    python sweep.py --fake                 # test the skip/resume logic with a stub trainer

W&B login: do it yourself with `wandb login` or `export WANDB_API_KEY=...` in your shell.
This file never reads, prints or stores the key; wandb picks it up from the environment.

ASSUMPTION (Person B's code is not visible to me): train.py exposes
    train(cfg: dict, data: tuple, on_eval=None) -> list[dict]
where data = make_data(...), cfg has the keys in DEFAULT_CFG, on_eval(row) is called at each
evaluation, and the returned history is a list of rows
{step, train_loss, train_acc, val_loss, val_acc, weight_norm}.
If B's real signature differs, change only `get_trainer()` below.
"""
import argparse
import itertools
import json
import os
import tempfile

from data import make_data

WANDB_ENTITY = "awinnnie_"
WANDB_PROJECT = "grokking"
LOG_DIR = "logs"
GEN_THRESHOLD = 0.99

DEFAULT_CFG = dict(
    p=97, op="div", train_frac=0.5, weight_decay=1.0, lr=1e-3, betas=(0.9, 0.98),
    warmup_steps=10, max_steps=100_000, eval_every=100, seed=0,
    n_layers=2, d_model=128, n_heads=4,
)

EXP1_WDS = [0.0, 0.01, 0.1, 0.3, 1.0, 3.0]
SEEDS = [0, 1, 2]


def run_name(cfg):
    return f"wd{float(cfg['weight_decay'])}_frac{float(cfg['train_frac'])}_seed{cfg['seed']}"


def log_path(cfg):
    return os.path.join(LOG_DIR, run_name(cfg) + ".json")


def make_cfgs(wds, fracs, seeds):
    return [dict(DEFAULT_CFG, weight_decay=wd, train_frac=fr, seed=s)
            for fr, wd, s in itertools.product(fracs, wds, seeds)]


def summarize(history):
    """Steps to first val_acc >= 99%; None means it never got there (capped, kept)."""
    for row in history:
        if row["val_acc"] >= GEN_THRESHOLD:
            return dict(generalized=True, steps_to_generalize=row["step"])
    return dict(generalized=False, steps_to_generalize=None)


def write_atomic(path, obj):
    """Write to a temp file then rename, so a crash never leaves a half-written log
    that the skip check would treat as finished."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def get_trainer(fake=False):
    if fake:
        def fake_train(cfg, data, on_eval=None):
            hist = []
            for step in range(0, 1001, cfg["eval_every"]):
                row = dict(step=step, train_loss=0.0, train_acc=1.0, val_loss=0.0,
                           val_acc=1.0 if (step >= 500 and cfg["weight_decay"] > 0) else 0.1,
                           weight_norm=1.0)
                hist.append(row)
                if on_eval:
                    on_eval(row)
            return hist
        return fake_train
    from train import train  # Person B's training loop
    return train


def run_one(cfg, trainer, use_wandb, fake):
    data = None if fake else make_data(cfg["p"], cfg["op"], cfg["train_frac"], cfg["seed"])
    on_eval, wb = None, None
    if use_wandb:
        import wandb  # key comes from the environment / `wandb login`
        wb = wandb.init(entity=WANDB_ENTITY, project=WANDB_PROJECT, name=run_name(cfg),
                        config={k: v for k, v in cfg.items()}, reinit=True)
        on_eval = lambda row: wb.log(row, step=row["step"])  # noqa: E731
    try:
        history = trainer(cfg, data, on_eval=on_eval)
        out = dict(cfg=cfg, history=history, **summarize(history))
        write_atomic(log_path(cfg), out)  # written last: its existence means "done"
        if wb:
            wb.summary.update(summarize(history))
    finally:
        if wb:
            wb.finish()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp1", action="store_true")
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.5])
    ap.add_argument("--wds", type=float, nargs="+", default=EXP1_WDS)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--log-dir", default="logs")
    args = ap.parse_args()

    global LOG_DIR
    LOG_DIR = args.log_dir
    cfgs = make_cfgs(args.wds, args.fracs, args.seeds)

    if args.list or not (args.exp1 or args.fake):
        for c in cfgs:
            print(("done " if os.path.exists(log_path(c)) else "todo ") + run_name(c))
        return

    trainer = get_trainer(args.fake)
    for i, c in enumerate(cfgs, 1):
        if os.path.exists(log_path(c)):
            print(f"[{i}/{len(cfgs)}] skip {run_name(c)} (log exists)")
            continue
        print(f"[{i}/{len(cfgs)}] run  {run_name(c)}")
        r = run_one(c, trainer, args.wandb, args.fake)
        print(f"          generalized={r['generalized']} steps={r['steps_to_generalize']}")


if __name__ == "__main__":
    main()
