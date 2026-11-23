import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional, Union


DEFAULT_GROUP_BY = (
    "optimizer",
    "wd",
    "l2",
    "dropout",
    "init_scale",
    "train_frac",
)


def load_logs(log_dir: Union[str, Path] = "logs") -> list[dict[str, Any]]:
    """Read every JSON log file in a directory."""
    log_path = Path(log_dir)
    logs: list[dict[str, Any]] = []
    for path in sorted(log_path.glob("*.json")):
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        payload.setdefault("name", path.stem)
        logs.append(payload)
    return logs


def steps_to_threshold(
    log: dict[str, Any],
    metric: str = "val_acc",
    thresh: float = 0.99,
) -> Optional[int]:
    """Return the first logged step where metric >= thresh, else None."""
    for row in log.get("history", []):
        val = row.get(metric)
        if val is not None and val >= thresh:
            step = row.get("step")
            return int(step) if step is not None else None
    return None


def best(log: dict[str, Any], metric: str = "val_acc") -> float:
    """Return the highest value reached for metric across the run history."""
    values = [
        float(row[metric])
        for row in log.get("history", [])
        if row.get(metric) is not None
    ]
    return max(values) if values else float("nan")


def _matches_filters(cfg: dict[str, Any], filters: Optional[dict[str, Any]]) -> bool:
    if not filters:
        return True
    for key, expected in filters.items():
        actual = cfg.get(key)
        if isinstance(expected, (list, tuple, set)):
            if actual not in expected:
                return False
        else:
            if actual != expected:
                return False
    return True


def summarize(
    logs: list[dict[str, Any]],
    group_by: tuple[str, ...] = DEFAULT_GROUP_BY,
    filters: Optional[dict[str, Any]] = None,
    metric: str = "val_acc",
    thresh: float = 0.99,
) -> list[dict[str, Any]]:
    """Group runs by config values and compute per-group and per-seed summaries."""
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)

    for log in logs:
        cfg = log.get("config", {})
        if not _matches_filters(cfg, filters):
            continue
        key = tuple(cfg.get(k) for k in group_by)
        grouped[key].append(log)

    summaries: list[dict[str, Any]] = []
    for key in sorted(grouped.keys(), key=lambda tup: tuple(str(x) for x in tup)):
        group_logs = sorted(
            grouped[key],
            key=lambda item: (
                item.get("config", {}).get("seed") is None,
                item.get("config", {}).get("seed"),
            ),
        )

        per_seed: list[dict[str, Any]] = []
        generalized_steps: list[int] = []

        for log in group_logs:
            cfg = log.get("config", {})
            seed = cfg.get("seed")
            s_thresh = steps_to_threshold(log, metric=metric, thresh=thresh)
            b_val = best(log, metric=metric)
            if s_thresh is not None:
                generalized_steps.append(s_thresh)
            per_seed.append(
                {
                    "seed": seed,
                    "steps": s_thresh,
                    "best": b_val,
                    "name": log.get("name"),
                }
            )

        median_steps: Optional[float] = (
            float(statistics.median(generalized_steps))
            if generalized_steps
            else None
        )

        group_dict = dict(zip(group_by, key))
        summaries.append(
            {
                "group": group_dict,
                "n_runs": len(group_logs),
                "n_generalized": len(generalized_steps),
                "median_steps": median_steps,
                "per_seed": per_seed,
            }
        )

    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize grokking experiment logs.")
    parser.add_argument("--logs", type=str, default="logs", help="Directory containing JSON logs")
    parser.add_argument("--exp1", action="store_true", help="Filter to Exp 1 (adamw, l2=0, do=0, init=1.0, frac=0.5)")
    args = parser.parse_args()

    logs = load_logs(args.logs)
    filters = None
    if args.exp1:
        filters = {
            "optimizer": "adamw",
            "l2": 0.0,
            "dropout": 0.0,
            "init_scale": 1.0,
            "train_frac": 0.5,
        }

    rows = summarize(logs, filters=filters)
    for row in rows:
        g = row["group"]
        med = f"{int(row['median_steps']):,}" if row["median_steps"] is not None else "none"
        seeds_str = ", ".join(
            f"s{s['seed']} {s['steps']:,}" if s["steps"] is not None else f"s{s['seed']} never ({s['best']:.2f})"
            for s in row["per_seed"]
        )
        print(
            f"opt={g.get('optimizer')} wd={g.get('wd')} l2={g.get('l2')} "
            f"do={g.get('dropout')} init={g.get('init_scale')} frac={g.get('train_frac')} | "
            f"{row['n_generalized']}/{row['n_runs']} | median={med} | {seeds_str}"
        )


if __name__ == "__main__":
    main()
