import json
import math
import os

import torch
import torch.nn.functional as F

from src import config
from src.data import make_data
from src.model import Transformer


def default_run():
    return {
        "p": config.P, "train_frac": config.TRAIN_FRAC,
        "n_layers": config.N_LAYERS, "d_model": config.D_MODEL, "n_heads": config.N_HEADS,
        "lr": config.LR, "betas": config.BETAS, "warmup_steps": config.WARMUP_STEPS,
        "batch_size": config.BATCH_SIZE, "max_steps": config.MAX_STEPS,
        "eval_every": config.EVAL_EVERY,
        "optimizer": "adamw", "wd": config.WEIGHT_DECAY, "l2": 0.0,
        "dropout": 0.0, "init_scale": 1.0, "seed": 0,
    }


def run_name(cfg):
    return (f"{cfg['optimizer']}_wd{cfg['wd']}_l2{cfg['l2']}_do{cfg['dropout']}"
            f"_init{cfg['init_scale']}_frac{cfg['train_frac']}_seed{cfg['seed']}")


@torch.no_grad()
def evaluate(model, X, Y):
    model.eval()
    logits = model(X)
    loss = F.cross_entropy(logits, Y).item()
    acc = (logits.argmax(-1) == Y).float().mean().item()
    model.train()
    return loss, acc


def train(cfg, log_dir="logs", use_wandb=False):
    name = run_name(cfg)
    os.makedirs(log_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    torch.manual_seed(cfg["seed"])
    X_tr, Y_tr, X_va, Y_va = (t.to(device) for t in make_data(p=cfg["p"], train_frac=cfg["train_frac"], seed=cfg["seed"]))
    model = Transformer(cfg).to(device)

    betas = tuple(cfg["betas"])
    if cfg["optimizer"] == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=betas, weight_decay=cfg["wd"])
    else:  # "adam_l2"
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], betas=betas, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / cfg["warmup_steps"]))

    n_train = len(X_tr)
    bs = min(cfg["batch_size"], n_train // 2)

    if use_wandb:
        import wandb
        wandb.init(entity=config.WANDB_ENTITY, project=config.WANDB_PROJECT, name=name,
                   config=cfg, tags=[os.environ.get("RUNNER", "unknown")], reinit=True)

    history, gen_step = [], None
    perm, pos = torch.randperm(n_train, device=device), 0

    for step in range(cfg["max_steps"] + 1):
        if step % cfg["eval_every"] == 0 or step == cfg["max_steps"]:
            tr_loss, tr_acc = evaluate(model, X_tr, Y_tr)
            va_loss, va_acc = evaluate(model, X_va, Y_va)
            wnorm = math.sqrt(sum(w.detach().pow(2).sum().item() for w in model.parameters()))
            row = {"step": step, "train_loss": tr_loss, "train_acc": tr_acc,
                   "val_loss": va_loss, "val_acc": va_acc, "weight_norm": wnorm}
            history.append(row)
            if use_wandb:
                wandb.log(row, step=step)
            if step % 5000 == 0:
                print(f"[{name}] step {step} | train {tr_acc:.3f} | val {va_acc:.3f}")
            if gen_step is None and va_acc >= 0.99:
                gen_step = step
            if gen_step is not None and step >= gen_step + cfg.get("post_gen_steps", 2000):
                break
        if step == cfg["max_steps"]:
            break

        if pos + bs > n_train:
            perm, pos = torch.randperm(n_train, device=device), 0
        idx = perm[pos:pos + bs]
        pos += bs

        loss = F.cross_entropy(model(X_tr[idx]), Y_tr[idx])
        if cfg["optimizer"] == "adam_l2":
            loss = loss + cfg["l2"] * sum(w.pow(2).sum() for w in model.parameters())
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    with open(os.path.join(log_dir, f"{name}.json"), "w") as f:
        json.dump({"config": cfg, "history": history}, f)
    if use_wandb:
        wandb.finish()
    print(f"[{name}] done: " + (f"generalized at step {gen_step}" if gen_step is not None else "did NOT generalize"))