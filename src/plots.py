import argparse
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

from src.analysis import best, load_logs, steps_to_threshold


CAP_STEPS = 100_000
THRESH = 0.99


def apply_style() -> None:
    """Apply consistent paper-friendly styling across all figures."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "figure.figsize": (6.2, 3.8),
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "lines.linewidth": 1.8,
            "lines.markersize": 5.5,
        }
    )


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    _ensure_dir(out_dir)
    fig.savefig(out_dir / f"{stem}.pdf")
    fig.savefig(out_dir / f"{stem}.png")
    plt.close(fig)


def _find_run(
    logs: List[Dict[str, Any]],
    *,
    optimizer: str,
    wd: float,
    l2: float = 0.0,
    dropout: float = 0.0,
    init_scale: float = 1.0,
    train_frac: float = 0.5,
    seed: int = 0,
) -> Optional[Dict[str, Any]]:
    for log in logs:
        cfg = log.get("config", {})
        if (
            cfg.get("optimizer") == optimizer
            and float(cfg.get("wd", -1.0)) == float(wd)
            and float(cfg.get("l2", -1.0)) == float(l2)
            and float(cfg.get("dropout", -1.0)) == float(dropout)
            and float(cfg.get("init_scale", -1.0)) == float(init_scale)
            and float(cfg.get("train_frac", -1.0)) == float(train_frac)
            and int(cfg.get("seed", -1)) == int(seed)
        ):
            return log
    return None


def _series(log: Dict[str, Any], key: str, positive_steps_only: bool = False) -> Tuple[List[int], List[float]]:
    xs: List[int] = []
    ys: List[float] = []
    for row in log.get("history", []):
        step = row.get("step")
        val = row.get(key)
        if step is None or val is None:
            continue
        s_int = int(step)
        if positive_steps_only and s_int <= 0:
            continue
        xs.append(s_int)
        ys.append(float(val))
    return xs, ys


def plot_fig1(logs: List[Dict[str, Any]], out_dir: Path) -> None:
    """Fig 1: Train and validation accuracy vs. step (log x-axis) for wd=0 and wd=1.0, seed 0."""
    apply_style()
    fig, ax = plt.subplots()

    specs = [
        ("wd=0.0 (seed 0)", 0.0, "C0"),
        ("wd=1.0 (seed 0)", 1.0, "C1"),
    ]
    plotted_any = False

    for label, wd_val, color in specs:
        run = _find_run(logs, optimizer="adamw", wd=wd_val, seed=0)
        if run is None:
            continue
        tr_x, tr_y = _series(run, "train_acc", positive_steps_only=True)
        va_x, va_y = _series(run, "val_acc", positive_steps_only=True)
        if tr_x:
            ax.plot(tr_x, tr_y, linestyle="--", color=color, alpha=0.85, label=f"{label} train")
            plotted_any = True
        if va_x:
            ax.plot(va_x, va_y, linestyle="-", color=color, label=f"{label} val")
            plotted_any = True

    ax.axhline(THRESH, color="0.4", linestyle=":", linewidth=1.2, label="99% threshold")
    ax.set_xscale("log")
    ax.set_xlabel("Training Step (log scale)")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(-0.02, 1.05)
    ax.set_title("Grokking Curves: Train vs. Validation Accuracy (Seed 0)")
    if plotted_any:
        ax.legend(loc="lower right", ncol=2, frameon=True)

    _save_fig(fig, out_dir, "fig1")


def plot_fig2(logs: List[Dict[str, Any]], out_dir: Path) -> None:
    """Fig 2: Steps to 99% val acc vs. weight decay (Exp 1), per-seed points + median, log y-axis."""
    apply_style()
    fig, ax = plt.subplots()

    wd_values = [0.0, 0.01, 0.1, 0.3, 1.0, 3.0]
    x_positions = list(range(len(wd_values)))
    x_labels = ["0\n(no wd)", "0.01", "0.1", "0.3", "1.0", "3.0"]

    did_not_reach_added = False
    reached_added = False
    median_added = False

    for idx, wd_val in enumerate(wd_values):
        runs = [
            r
            for r in logs
            if r.get("config", {}).get("optimizer") == "adamw"
            and float(r.get("config", {}).get("wd", -1.0)) == wd_val
            and float(r.get("config", {}).get("l2", 0.0)) == 0.0
            and float(r.get("config", {}).get("dropout", 0.0)) == 0.0
            and float(r.get("config", {}).get("init_scale", 1.0)) == 1.0
            and float(r.get("config", {}).get("train_frac", 0.5)) == 0.5
        ]
        runs.sort(key=lambda r: int(r.get("config", {}).get("seed", 0)))

        gen_steps: List[int] = []
        jitter_offsets = np.linspace(-0.10, 0.10, max(len(runs), 1))

        for j_idx, run in enumerate(runs):
            step_hit = steps_to_threshold(run, metric="val_acc", thresh=THRESH)
            x_pt = x_positions[idx] + float(jitter_offsets[j_idx])
            if step_hit is not None:
                gen_steps.append(step_hit)
                ax.scatter(
                    [x_pt],
                    [step_hit],
                    color="C0",
                    zorder=3,
                    label="Individual seed (reached 99%)" if not reached_added else None,
                )
                reached_added = True
            else:
                ax.scatter(
                    [x_pt],
                    [CAP_STEPS],
                    facecolors="none",
                    edgecolors="C3",
                    marker="^",
                    s=55,
                    linewidths=1.4,
                    zorder=4,
                    label="did not reach 99% within 100k steps" if not did_not_reach_added else None,
                )
                did_not_reach_added = True

        if gen_steps:
            med = float(statistics.median(gen_steps))
            ax.scatter(
                [x_positions[idx]],
                [med],
                color="k",
                marker="_",
                s=220,
                linewidths=2.2,
                zorder=5,
                label="Median (generalizing seeds)" if not median_added else None,
            )
            median_added = True

    ax.set_yscale("log")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(x_labels)
    ax.axvline(0.5, color="0.6", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Weight Decay (AdamW, train_frac = 0.5)")
    ax.set_ylabel("Steps to 99% Validation Accuracy (log scale)")
    ax.set_ylim(500, 220_000)
    ax.set_title("Steps to Generalize Across Weight Decay Values (Exp 1)")
    ax.legend(loc="upper right", frameon=True)

    _save_fig(fig, out_dir, "fig2")


def plot_fig3(logs: List[Dict[str, Any]], out_dir: Path) -> None:
    """Fig 3: Steps to 99% val acc vs. training fraction across wd in {0, 0.1, 1.0}."""
    apply_style()
    fig, ax = plt.subplots()

    fracs = [0.3, 0.4, 0.5, 0.6, 0.7]
    wds = [0.0, 0.1, 1.0]
    cap_legend_added = False

    for wd_val in wds:
        line_x: List[float] = []
        line_y: List[float] = []

        for frac in fracs:
            runs = [
                r
                for r in logs
                if r.get("config", {}).get("optimizer") == "adamw"
                and float(r.get("config", {}).get("wd", -1.0)) == wd_val
                and float(r.get("config", {}).get("l2", 0.0)) == 0.0
                and float(r.get("config", {}).get("dropout", 0.0)) == 0.0
                and float(r.get("config", {}).get("init_scale", 1.0)) == 1.0
                and abs(float(r.get("config", {}).get("train_frac", -1.0)) - frac) < 1e-6
            ]
            if not runs:
                continue

            gen_steps: List[int] = []
            for r in runs:
                hit = steps_to_threshold(r, metric="val_acc", thresh=THRESH)
                if hit is not None:
                    gen_steps.append(hit)
                else:
                    ax.scatter(
                        [frac],
                        [CAP_STEPS],
                        facecolors="none",
                        edgecolors="C3",
                        marker="^",
                        s=55,
                        linewidths=1.4,
                        zorder=4,
                        label="did not reach 99% within 100k steps" if not cap_legend_added else None,
                    )
                    cap_legend_added = True

            if gen_steps:
                line_x.append(frac)
                line_y.append(float(statistics.median(gen_steps)))

        if line_x:
            ax.plot(line_x, line_y, marker="o", label=f"wd = {wd_val:g}")

    ax.set_yscale("log")
    ax.set_xticks(fracs)
    ax.set_xticklabels([f"{f:.1f}" for f in fracs])
    ax.set_xlabel("Training Set Fraction")
    ax.set_ylabel("Median Steps to 99% Val Accuracy (log scale)")
    ax.set_ylim(500, 220_000)
    ax.set_title("Effect of Dataset Size and Weight Decay on Grokking")
    ax.legend(loc="best", frameon=True)

    _save_fig(fig, out_dir, "fig3")


def make_table1(logs: List[Dict[str, Any]], out_dir: Path) -> None:
    """Table 1: LaTeX table comparing Exp 1 (wd=0, wd=1.0) and Exp 3 regularizers."""
    _ensure_dir(out_dir)

    configs: List[Tuple[str, Dict[str, Any]]] = [
        ("AdamW ($\\text{wd}=0$, baseline)", {"optimizer": "adamw", "wd": 0.0, "l2": 0.0, "dropout": 0.0}),
        ("AdamW ($\\text{wd}=1.0$, baseline)", {"optimizer": "adamw", "wd": 1.0, "l2": 0.0, "dropout": 0.0}),
        ("Adam + L2 ($\\lambda=10^{-4}$)", {"optimizer": "adam_l2", "wd": 0.0, "l2": 1e-4, "dropout": 0.0}),
        ("Adam + L2 ($\\lambda=10^{-3}$)", {"optimizer": "adam_l2", "wd": 0.0, "l2": 1e-3, "dropout": 0.0}),
        ("Adam + L2 ($\\lambda=10^{-2}$)", {"optimizer": "adam_l2", "wd": 0.0, "l2": 1e-2, "dropout": 0.0}),
        ("AdamW + Dropout ($p=0.1$, $\\text{wd}=0$)", {"optimizer": "adamw", "wd": 0.0, "l2": 0.0, "dropout": 0.1}),
    ]

    lines: List[str] = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Regularizer comparison at training fraction $0.5$ over seeds $0, 1, 2$ (100k-step budget).}",
        "\\label{tab:regularizers}",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Configuration & Generalized & Median Steps & Best Val Acc \\\\",
        "\\midrule",
    ]

    for label, filt in configs:
        matched = [
            r
            for r in logs
            if r.get("config", {}).get("optimizer") == filt["optimizer"]
            and float(r.get("config", {}).get("wd", -1.0)) == float(filt["wd"])
            and float(r.get("config", {}).get("l2", 0.0)) == float(filt["l2"])
            and float(r.get("config", {}).get("dropout", 0.0)) == float(filt["dropout"])
            and float(r.get("config", {}).get("init_scale", 1.0)) == 1.0
            and float(r.get("config", {}).get("train_frac", 0.5)) == 0.5
        ]

        n_total = len(matched) if matched else 3
        gen_steps: List[int] = []
        best_accs: List[float] = []

        for r in matched:
            hit = steps_to_threshold(r, metric="val_acc", thresh=THRESH)
            if hit is not None:
                gen_steps.append(hit)
            b_val = best(r, metric="val_acc")
            if b_val == b_val:  # not NaN
                best_accs.append(b_val)

        gen_str = f"{len(gen_steps)}/{n_total}"
        med_str = f"{int(statistics.median(gen_steps)):,}" if gen_steps else "---"
        best_str = f"{max(best_accs):.3f}" if best_accs else "---"

        lines.append(f"{label} & {gen_str} & {med_str} & {best_str} \\\\")

    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
        ]
    )

    tex_path = out_dir / "table_regularizers.tex"
    tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_fig4(logs: List[Dict[str, Any]], out_dir: Path) -> None:
    """Fig 4: Weight norm vs. step (log x-axis) across selected runs."""
    apply_style()
    fig, ax = plt.subplots()

    specs = [
        ("wd=0.0 (seed 0)", 0.0, "C0"),
        ("wd=0.1 (seed 0)", 0.1, "C2"),
        ("wd=1.0 (seed 0)", 1.0, "C1"),
    ]
    plotted_any = False

    for label, wd_val, color in specs:
        run = _find_run(logs, optimizer="adamw", wd=wd_val, seed=0)
        if run is None:
            continue
        xs, ys = _series(run, "weight_norm", positive_steps_only=True)
        if xs:
            ax.plot(xs, ys, color=color, label=label)
            plotted_any = True

    ax.set_xscale("log")
    ax.set_xlabel("Training Step (log scale)")
    ax.set_ylabel("Weight Norm ($\\|W\\|_2$)")
    ax.set_title("Parameter Weight Norm Trajectory Across Weight Decay")
    if plotted_any:
        ax.legend(loc="best", frameon=True)

    _save_fig(fig, out_dir, "fig4")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate grokking figures and LaTeX tables.")
    parser.add_argument(
        "target",
        choices=["fig1", "fig2", "fig3", "table1", "fig4", "all"],
        help="Which figure or table to generate",
    )
    parser.add_argument("--logs", type=str, default="logs", help="Directory containing JSON logs")
    parser.add_argument("--out", type=str, default="figures", help="Output directory for figures and tables")
    args = parser.parse_args()

    logs = load_logs(args.logs)
    out_dir = Path(args.out)

    dispatch = {
        "fig1": lambda: plot_fig1(logs, out_dir),
        "fig2": lambda: plot_fig2(logs, out_dir),
        "fig3": lambda: plot_fig3(logs, out_dir),
        "table1": lambda: make_table1(logs, out_dir),
        "fig4": lambda: plot_fig4(logs, out_dir),
    }

    if args.target == "all":
        for fn in dispatch.values():
            fn()
    else:
        dispatch[args.target]()


if __name__ == "__main__":
    main()
