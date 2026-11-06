"""Resumable sweep over (weight decay, train fraction, seed), using src/train.py.

Run from the repo root:
    python sweep.py --list                      # show every run and whether its log exists
    python sweep.py --sanity --wandb            # wd=0 and wd=1.0, seed 0 only
    python sweep.py --exp1 --wandb              # 6 weight decays x 3 seeds at frac 0.5
    python sweep.py --summary                   # table from the finished logs (no training)
    python sweep.py --exp1 --log-dir /content/drive/MyDrive/grokking_logs   # Colab: keep logs on Drive

A run is skipped if its log file already exists, so re-running after a Colab disconnect
only does the unfinished runs. Runs that never reach 99% val accuracy are kept and counted.

W&B login: do it yourself (`wandb login`); this file never touches the key.
"""
import argparse
import itertools
import json
import os
import statistics

EXP1_WDS = [0.0, 0.01, 0.1, 0.3, 1.0, 3.0]
SEEDS = [0, 1, 2]
GEN_THRESHOLD = 0.99


def make_cfgs(wds, fracs, seeds):
    from src.train import default_run
    cfgs = []
    for frac, wd, seed in itertools.product(fracs, wds, seeds):
        cfg = default_run()
        cfg.update(wd=wd, train_frac=frac, seed=seed)
        cfgs.append(cfg)
    return cfgs


def log_file(cfg, log_dir):
    from src.train import run_name
    return os.path.join(log_dir, run_name(cfg) + ".json")


def first_generalized_step(history):
    for row in history:
        if row["val_acc"] >= GEN_THRESHOLD:
            return row["step"]
    return None


def summary(log_dir):
    """One line per (wd, frac): seeds that generalized, median step among those,
    per-seed steps, and the best val accuracy each seed reached (shows near-misses)."""
    groups = {}
    for fn in sorted(os.listdir(log_dir)):
        if not fn.endswith(".json"):
            continue
        with open(os.path.join(log_dir, fn)) as f:
            d = json.load(f)
        c = d["config"]
        h = d["history"]
        groups.setdefault((c["train_frac"], c["wd"]), []).append(
            (c["seed"], first_generalized_step(h), max(r["val_acc"] for r in h)))
    print(f"{'frac':>5} {'wd':>6} {'generalized':>11} {'median steps':>13}  per-seed steps (best val acc)")
    for (frac, wd), runs in sorted(groups.items()):
        runs.sort()
        ok = [st for _, st, _ in runs if st is not None]
        med = f"{statistics.median(ok):.0f}" if ok else "-"
        per = "  ".join(f"s{sd}: {st if st is not None else 'never'} ({acc:.2f})" for sd, st, acc in runs)
        print(f"{frac:>5} {wd:>6} {len(ok):>5}/{len(runs):<5} {med:>13}  {per}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp1", action="store_true")
    ap.add_argument("--sanity", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.5])
    ap.add_argument("--wds", type=float, nargs="+", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--log-dir", default="logs")
    args = ap.parse_args()

    if args.summary:
        summary(args.log_dir)
        return

    wds = args.wds or ([0.0, 1.0] if args.sanity else EXP1_WDS)
    seeds = args.seeds or ([0] if args.sanity else SEEDS)
    cfgs = make_cfgs(wds, args.fracs, seeds)

    if args.list or not (args.exp1 or args.sanity):
        for c in cfgs:
            print(("done " if os.path.exists(log_file(c, args.log_dir)) else "todo ") + os.path.basename(log_file(c, args.log_dir)))
        return

    from src.train import train
    for i, c in enumerate(cfgs, 1):
        path = log_file(c, args.log_dir)
        if os.path.exists(path):
            print(f"[{i}/{len(cfgs)}] skip {os.path.basename(path)} (log exists)")
            continue
        print(f"[{i}/{len(cfgs)}] run  {os.path.basename(path)}")
        train(c, log_dir=args.log_dir, use_wandb=args.wandb)


if __name__ == "__main__":
    main()
