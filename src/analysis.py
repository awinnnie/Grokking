"""Read JSON run logs and compute every number used in the paper.

Per-run metrics (see `run_metrics`):
    train_step / val_step : first logged step where train / val accuracy >= 0.99 (None = never)
    gap                   : val_step - train_step, the grokking delay (None if val never got there)
    stable_frac           : share of evaluations at or after val_step with val acc >= 0.99
    min_val_after         : lowest val acc at or after val_step (shows post-generalization collapses)
    final_val / final_train: accuracies at the last logged step

Censoring: a run that never reaches 0.99 within its budget (max_steps in its config) is censored there.
`median_censored` treats censored runs as CAP; if the resulting median equals CAP,
the group's median is only a lower bound and `median_is_lower_bound` is True.

    python -m src.analysis                       # print the grouped summary
    python -m src.analysis --csv results         # write results/runs.csv and results/summary.csv
"""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional, Union

THRESH = 0.99
CAP = 100_000

GROUP_KEYS = ("optimizer", "wd", "l2", "dropout", "init_scale", "train_frac")


def load_logs(log_dir: Union[str, Path] = "logs") -> list[dict[str, Any]]:
    """Read every JSON log file in a directory."""
    logs = []
    for path in sorted(Path(log_dir).glob("*.json")):
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        payload.setdefault("name", path.stem)
        logs.append(payload)
    return logs


def steps_to_threshold(log: dict[str, Any], metric: str = "val_acc",
                       thresh: float = THRESH) -> Optional[int]:
    """First logged step where metric >= thresh, else None."""
    for row in log.get("history", []):
        val = row.get(metric)
        if val is not None and val >= thresh:
            return int(row["step"])
    return None


def best(log: dict[str, Any], metric: str = "val_acc") -> float:
    """Highest value of metric over the run."""
    vals = [float(r[metric]) for r in log.get("history", []) if r.get(metric) is not None]
    return max(vals) if vals else float("nan")


def run_metrics(log: dict[str, Any], thresh: float = THRESH) -> dict[str, Any]:
    cfg = log.get("config", {})
    hist = log.get("history", [])
    train_step = steps_to_threshold(log, "train_acc", thresh)
    val_step = steps_to_threshold(log, "val_acc", thresh)

    stable_frac = min_val_after = None
    if val_step is not None:
        after = [r["val_acc"] for r in hist if r["step"] >= val_step]
        stable_frac = sum(v >= thresh for v in after) / len(after)
        min_val_after = min(after)

    last = hist[-1] if hist else {}
    return {
        "name": log.get("name"),
        **{k: cfg.get(k) for k in GROUP_KEYS},
        "seed": cfg.get("seed"),
        "train_step": train_step,
        "val_step": val_step,
        "gap": (val_step - train_step) if (val_step is not None and train_step is not None) else None,
        "best_val": best(log, "val_acc"),
        "max_steps": cfg.get("max_steps", CAP),
        "final_step": last.get("step"),
        "final_train": last.get("train_acc"),
        "final_val": last.get("val_acc"),
        "stable_frac": stable_frac,
        "min_val_after": min_val_after,
        "wnorm_init": hist[0]["weight_norm"] if hist else None,
        "wnorm_max": max(r["weight_norm"] for r in hist) if hist else None,
        "wnorm_final": last.get("weight_norm"),
    }


def matches(row: dict[str, Any], **filters: Any) -> bool:
    """True if every filter key equals the row value (floats compared with tolerance)."""
    for key, want in filters.items():
        got = row.get(key)
        if isinstance(want, (int, float)) and isinstance(got, (int, float)):
            if abs(float(got) - float(want)) > 1e-9:
                return False
        elif got != want:
            return False
    return True


# Fixed settings shared by every AdamW run without dropout (Exp 1 and Exp 2).
ADAMW_PLAIN = dict(optimizer="adamw", l2=0.0, dropout=0.0, init_scale=1.0)


def median_censored(steps: list[Optional[int]], cap: int = CAP) -> tuple[Optional[float], bool]:
    """Median with never-generalized runs set to cap. Returns (median, is_lower_bound)."""
    if not steps:
        return None, False
    vals = [s if s is not None else cap for s in steps]
    med = float(statistics.median(vals))
    return med, med >= cap


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One summary per config group (seeds pooled). Never-generalized runs are censored at
    the group's own step budget (max_steps in the run config, 100k for every run here)."""
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in GROUP_KEYS)].append(r)

    out = []
    for key in sorted(groups, key=lambda t: tuple(str(x) for x in t)):
        g = sorted(groups[key], key=lambda r: r["seed"])
        gen = [r for r in g if r["val_step"] is not None]
        group_cap = max(r["max_steps"] for r in g)   # step budget the runs actually had
        med, lower = median_censored([r["val_step"] for r in g], group_cap)
        stab = [r["stable_frac"] for r in gen]
        out.append({
            **dict(zip(GROUP_KEYS, key)),
            "n_runs": len(g),
            "n_generalized": len(gen),
            "median_val_step": med,
            "median_is_lower_bound": lower,
            "median_val_step_generalized_only": float(statistics.median([r["val_step"] for r in gen])) if gen else None,
            "median_train_step": float(statistics.median([r["train_step"] for r in g if r["train_step"] is not None]))
            if any(r["train_step"] is not None for r in g) else None,
            "median_gap": float(statistics.median([r["gap"] for r in gen])) if gen else None,
            "mean_stable_frac": sum(stab) / len(stab) if stab else None,
            "min_val_after_generalizing": min(r["min_val_after"] for r in gen) if gen else None,
            "n_final_val_below_thresh": sum(1 for r in gen if r["final_val"] < THRESH),
            "best_val_max": max(r["best_val"] for r in g),
            "seeds": " ".join(f"s{r['seed']}:{r['val_step'] if r['val_step'] is not None else 'never'}" for r in g),
        })
    return out


def speedups(summary: list[dict[str, Any]], wd: float, base_wd: float = 0.0) -> list[dict[str, Any]]:
    """Per train fraction: median steps(base_wd) / median steps(wd), AdamW, no dropout.

    If the baseline median is censored the ratio is a lower bound.
    """
    def pick(w, frac):
        for s in summary:
            if matches(s, **ADAMW_PLAIN, wd=w, train_frac=frac):
                return s
        return None

    fracs = sorted({s["train_frac"] for s in summary if matches(s, **ADAMW_PLAIN, wd=wd)})
    out = []
    for frac in fracs:
        base, reg = pick(base_wd, frac), pick(wd, frac)
        if base is None or reg is None or not reg["median_val_step"]:
            continue
        out.append({
            "train_frac": frac,
            "wd": wd,
            "ratio": base["median_val_step"] / reg["median_val_step"],
            "is_lower_bound": base["median_is_lower_bound"],
            "unreliable": reg["median_is_lower_bound"],
        })
    return out


def _fmt(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(v) for k, v in r.items()})


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarize grokking logs.")
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--csv", default=None, help="write runs.csv and summary.csv into this directory")
    args = ap.parse_args()

    rows = [run_metrics(l) for l in load_logs(args.logs)]
    summ = summarize(rows)

    print(f"{'opt':8} {'wd':>5} {'l2':>7} {'do':>4} {'frac':>4} | gen | median val step | median gap | stable | seeds")
    for s in summ:
        med = "-" if s["median_val_step"] is None else (">=" if s["median_is_lower_bound"] else "") + f"{s['median_val_step']:,.0f}"
        gap = "-" if s["median_gap"] is None else f"{s['median_gap']:,.0f}"
        stab = "-" if s["mean_stable_frac"] is None else f"{s['mean_stable_frac']:.2f}"
        print(f"{s['optimizer']:8} {s['wd']:>5} {s['l2']:>7} {s['dropout']:>4} {s['train_frac']:>4} | "
              f"{s['n_generalized']}/{s['n_runs']} | {med:>15} | {gap:>10} | {stab:>6} | {s['seeds']}")

    for wd in (0.1, 1.0):
        sp = speedups(summ, wd)
        if sp:
            print(f"\nspeedup of wd={wd} over wd=0 (median steps ratio):")
            for r in sp:
                print(f"  frac {r['train_frac']}: {'>=' if r['is_lower_bound'] else ''}{r['ratio']:.1f}x")

    if args.csv:
        out = Path(args.csv)
        write_csv(rows, out / "runs.csv")
        write_csv(summ, out / "summary.csv")
        print(f"\nwrote {out / 'runs.csv'} and {out / 'summary.csv'}")


if __name__ == "__main__":
    main()
