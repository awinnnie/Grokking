import argparse
import json
from pathlib import Path
import wandb
from src import config

HISTORY_KEYS = [
    "step",
    "train_loss",
    "train_acc",
    "val_loss",
    "val_acc",
    "weight_norm",
]


def fetch_wandb_runs(out_dir: str = "logs") -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    api = wandb.Api()
    project_path = f"{config.WANDB_ENTITY}/{config.WANDB_PROJECT}"
    runs = api.runs(project_path)

    saved_by_name: dict[str, dict] = {}
    skipped_count = 0

    for run in runs:
        if run.state != "finished":
            skipped_count += 1
            continue

        rows = list(run.scan_history(keys=HISTORY_KEYS))
        payload = {
            "config": dict(run.config),
            "history": rows,
        }

        existing = saved_by_name.get(run.name)
        if existing is None:
            saved_by_name[run.name] = payload
        else:
            old_len = len(existing["history"])
            new_len = len(rows)
            print(
                f"Warning: duplicate finished run name '{run.name}' "
                f"(existing history len={old_len}, new history len={new_len}). "
                f"Keeping the longer history."
            )
            if new_len > old_len:
                saved_by_name[run.name] = payload

    for run_name, payload in sorted(saved_by_name.items()):
        file_path = out_path / f"{run_name}.json"
        with file_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    print(f"Saved {len(saved_by_name)} finished runs to '{out_path}'.")
    print(f"Skipped {skipped_count} non-finished runs.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download finished W&B runs into local JSON log files."
    )
    parser.add_argument(
        "--out",
        type=str,
        default="logs",
        help="Output directory for JSON log files (default: logs)",
    )
    args = parser.parse_args()
    fetch_wandb_runs(args.out)


if __name__ == "__main__":
    main()
