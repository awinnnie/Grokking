"""Make every figure and table in the paper from the JSON logs.

    python -m src.plots all            # figures/fig1.pdf, fig2.pdf, figA1.pdf, table1.tex (+ PNGs)
    python -m src.plots fig1 --logs logs --out figures

fig1  : (a) train/val accuracy vs step, wd=0 vs wd=1 (seed 0, 50% data)
        (b) Exp 1, steps to 99% train and val accuracy vs weight decay, per seed
fig2  : (a) Exp 2, median steps to 99% val accuracy vs training fraction, per weight decay
        (b) speed-up of wd=0.1 and wd=1 over wd=0, per training fraction
table1: Exp 3, regularizer comparison incl. post-generalization stability
figA1 : weight norm vs step for wd in {0, 0.1, 1} (appendix)
"""
import argparse
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.analysis import (ADAMW_PLAIN, CAP, THRESH, load_logs, matches,  # noqa: E402
                          run_metrics, speedups, summarize)

# One fixed color, marker and line style per weight decay, used in every figure.
# Colors are checked for color-vision deficiency; markers/styles keep them readable in grayscale.
WD_STYLE = {
    0.0: dict(color="#257de0", marker="o", ls="-", label="wd = 0"),
    0.1: dict(color="#f47230", marker="s", ls="--", label="wd = 0.1"),
    1.0: dict(color="#00b894", marker="D", ls="-.", label="wd = 1"),
}
INK = "#333333"
MUTED = "#8a8a8a"

TEXTWIDTH = 5.5  # inches, NeurIPS text width


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 6.8,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e4e4e4",
        "grid.linewidth": 0.5,
        "lines.linewidth": 1.4,
        "lines.markersize": 4,
        "legend.frameon": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    })


def _save(fig: plt.Figure, out: Path, stem: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{stem}.pdf", metadata={"CreationDate": None})
    fig.savefig(out / f"{stem}.png")
    plt.close(fig)


def _panel_label(ax: plt.Axes, text: str) -> None:
    ax.set_title(text, loc="left", fontweight="bold")


def _find(logs: list[dict[str, Any]], **filters: Any) -> Optional[dict[str, Any]]:
    for log in logs:
        cfg = log.get("config", {})
        if all(abs(float(cfg.get(k, -1)) - float(v)) < 1e-9 if isinstance(v, (int, float)) else cfg.get(k) == v
               for k, v in filters.items()):
            return log
    return None


def _series(log: dict[str, Any], key: str) -> tuple[list[int], list[float]]:
    rows = [r for r in log["history"] if r["step"] > 0 and r.get(key) is not None]
    return [r["step"] for r in rows], [r[key] for r in rows]


def _cap_axis(ax: plt.Axes) -> None:
    ax.axhline(CAP, color=MUTED, lw=0.7, ls=":")
    ax.text(ax.get_xlim()[1], CAP * 1.12, "100k-step budget ", color=MUTED, fontsize=6.3, va="bottom", ha="right")


# ---------------------------------------------------------------- Figure 1
def plot_fig1(logs: list[dict[str, Any]], out: Path) -> None:
    apply_style()
    rows = [run_metrics(l) for l in logs]
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.25), gridspec_kw={"width_ratios": [1.1, 1]})

    # (a) learning curves
    for wd in (0.0, 1.0):
        st = WD_STYLE[wd]
        run = _find(logs, **ADAMW_PLAIN, wd=wd, train_frac=0.5, seed=0)
        if run is None:
            continue
        x, y = _series(run, "train_acc")
        ax_a.plot(x, y, color=st["color"], ls=":", lw=1.2)
        x, y = _series(run, "val_acc")
        ax_a.plot(x, y, color=st["color"], ls="-", label=st["label"])
    ax_a.set_xscale("log")
    ax_a.set_ylim(-0.03, 1.05)
    ax_a.set_xlabel("Optimization step (log scale)")
    ax_a.set_ylabel("Accuracy")
    ax_a.plot([], [], color=INK, ls=":", lw=1.2, label="train")
    ax_a.plot([], [], color=INK, ls="-", label="validation")
    ax_a.legend(loc="center", bbox_to_anchor=(0.645, 0.5), handlelength=1.8)
    _panel_label(ax_a, "(a) Accuracy, 50% data, seed 0")

    # (b) Exp 1: steps to 99% train / val vs weight decay
    wds = [0.0, 0.01, 0.1, 0.3, 1.0, 3.0]
    blue = WD_STYLE[0.0]["color"]
    added = set()

    def once(tag: str, text: str) -> Optional[str]:
        if tag in added:
            return None
        added.add(tag)
        return text

    for i, wd in enumerate(wds):
        group = sorted([r for r in rows if matches(r, **ADAMW_PLAIN, wd=wd, train_frac=0.5)], key=lambda r: r["seed"])
        for j, r in enumerate(group):
            x = i + (j - (len(group) - 1) / 2) * 0.16
            if r["train_step"] is not None:
                ax_b.scatter(x, r["train_step"], s=14, facecolors="white", edgecolors=MUTED, lw=0.9, zorder=3,
                             label=once("train", "train 99%"))
            if r["val_step"] is not None:
                ax_b.vlines(x, r["train_step"], r["val_step"], color=blue, lw=0.6, alpha=0.5, zorder=2)
                ax_b.scatter(x, r["val_step"], s=16, color=blue, zorder=4, label=once("val", "val. 99%"))
            else:
                ax_b.vlines(x, r["train_step"], CAP, color=blue, lw=0.6, alpha=0.5, ls=":", zorder=2)
                ax_b.scatter(x, CAP, s=22, marker="^", facecolors="white", edgecolors=blue, lw=1.0, zorder=4,
                             label=once("cens", "val. never 99%"))
    ax_b.set_yscale("log")
    ax_b.set_ylim(25, 2.6e5)
    ax_b.set_xticks(range(len(wds)))
    ax_b.set_xticklabels(["0", "0.01", "0.1", "0.3", "1", "3"])
    ax_b.set_xlim(-0.5, len(wds) - 0.5)
    _cap_axis(ax_b)
    ax_b.set_xlabel("AdamW weight decay (50% data)")
    ax_b.set_ylabel("Steps to 99% acc. (log)")
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.54, -0.02), ncol=3, handletextpad=0.1, columnspacing=0.7, fontsize=6.3)
    _panel_label(ax_b, "(b) Exp. 1: steps vs. weight decay")

    fig.tight_layout(w_pad=1.2)
    _save(fig, out, "fig1")


# ---------------------------------------------------------------- Figure 2
def plot_fig2(logs: list[dict[str, Any]], out: Path) -> None:
    apply_style()
    rows = [run_metrics(l) for l in logs]
    summ = summarize(rows)
    fracs = [0.3, 0.4, 0.5, 0.6, 0.7]
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.25))

    # (a) median steps vs training fraction; censored medians drawn as open triangles at the cap
    offsets = {0.0: -0.008, 0.1: 0.0, 1.0: 0.008}
    for wd, st in WD_STYLE.items():
        xs, ys = [], []
        for frac in fracs:
            s = next((s for s in summ if matches(s, **ADAMW_PLAIN, wd=wd, train_frac=frac)), None)
            if s is None:
                continue
            x = frac + offsets[wd]
            for r in rows:
                if matches(r, **ADAMW_PLAIN, wd=wd, train_frac=frac) and r["val_step"] is not None:
                    ax_a.scatter(x, r["val_step"], s=6, color=st["color"], alpha=0.35, lw=0, zorder=2)
            if s["median_is_lower_bound"]:
                ax_a.scatter(x, CAP, s=26, marker="^", facecolors="white", edgecolors=st["color"], lw=1.1, zorder=4)
            else:
                xs.append(x)
                ys.append(s["median_val_step"])
        ax_a.plot(xs, ys, color=st["color"], ls=st["ls"], marker=st["marker"], ms=3.8, label=st["label"], zorder=3)
    ax_a.set_yscale("log")
    ax_a.set_ylim(500, 2.6e5)
    ax_a.set_xticks(fracs)
    ax_a.set_xticklabels([f"{int(f * 100)}%" for f in fracs])
    ax_a.set_xlim(0.27, 0.73)
    _cap_axis(ax_a)
    ax_a.set_xlabel("Training fraction of all 9,312 equations")
    ax_a.set_ylabel("Median steps to 99% val. (log)")
    _panel_label(ax_a, "(a) Exp. 2: steps vs. data size")

    # (b) speed-up over wd=0; lower bounds (wd=0 censored) as open markers with an up arrow
    for wd in (0.1, 1.0):
        st = WD_STYLE[wd]
        sp = speedups(summ, wd)
        # Connect only exact ratios; lower bounds (wd = 0 censored) stay as open markers with arrows.
        exact = [r for r in sp if not r["is_lower_bound"]]
        ax_b.plot([r["train_frac"] for r in exact], [r["ratio"] for r in exact],
                  color=st["color"], ls=st["ls"], lw=1.1, zorder=2)
        for r in sp:
            if r["is_lower_bound"]:
                ax_b.scatter(r["train_frac"], r["ratio"], marker=st["marker"], s=16, facecolors="white",
                             edgecolors=st["color"], lw=1.0, zorder=3)
                ax_b.annotate("", xy=(r["train_frac"], r["ratio"] * 1.9), xytext=(r["train_frac"], r["ratio"] * 1.12),
                              arrowprops=dict(arrowstyle="-|>", color=st["color"], lw=0.8, mutation_scale=6))
            else:
                ax_b.scatter(r["train_frac"], r["ratio"], marker=st["marker"], s=16, color=st["color"], zorder=3)
    ax_b.axhline(1, color=MUTED, lw=0.7, ls=":")
    ax_b.set_yscale("log")
    ax_b.set_ylim(0.7, 300)
    ax_b.set_xticks(fracs)
    ax_b.set_xticklabels([f"{int(f * 100)}%" for f in fracs])
    ax_b.set_xlim(0.27, 0.73)
    ax_b.set_xlabel("Training fraction of all 9,312 equations")
    ax_b.set_ylabel("Speed-up over wd = 0 (log)")
    _panel_label(ax_b, "(b) Speed-up from weight decay")

    handles = [plt.Line2D([], [], color=st["color"], ls=st["ls"], marker=st["marker"], ms=3.8, label=st["label"])
               for st in WD_STYLE.values()]
    handles.append(plt.Line2D([], [], ls="none", marker="^", ms=5, mfc="white", mec=INK,
                              label="open: wd = 0 median hit the 100k budget, so (b) is a lower bound"))
    fig.tight_layout(w_pad=1.2, rect=(0, 0.1, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=4, columnspacing=1.2, handlelength=2.2,
               bbox_to_anchor=(0.5, 0.0))
    _save(fig, out, "fig2")


# ---------------------------------------------------------------- Table 1
def _steps_str(s: dict[str, Any]) -> str:
    if s["median_val_step"] is None:
        return "---"
    if s["median_is_lower_bound"]:
        return "$>$100k"
    return f"{s['median_val_step']:,.0f}"


def make_table1(logs: list[dict[str, Any]], out: Path) -> None:
    summ = summarize([run_metrics(l) for l in logs])
    configs = [
        ("AdamW, wd $=0$ (no regularization)", dict(optimizer="adamw", wd=0.0, l2=0.0, dropout=0.0)),
        ("AdamW, wd $=1$ (paper default)", dict(optimizer="adamw", wd=1.0, l2=0.0, dropout=0.0)),
        ("AdamW, wd $=0$, dropout $p=0.1$", dict(optimizer="adamw", wd=0.0, l2=0.0, dropout=0.1)),
        ("Adam $+$ L2, $\\lambda=10^{-4}$", dict(optimizer="adam_l2", wd=0.0, l2=1e-4, dropout=0.0)),
        ("Adam $+$ L2, $\\lambda=10^{-3}$", dict(optimizer="adam_l2", wd=0.0, l2=1e-3, dropout=0.0)),
        ("Adam $+$ L2, $\\lambda=10^{-2}$", dict(optimizer="adam_l2", wd=0.0, l2=1e-2, dropout=0.0)),
    ]
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "% Columns: Reached 99% = seeds with val acc >= 0.99 within 100k steps (50% data, seeds 0-2).",
        "% Median steps = censored median (never-generalized = 100k; >100k = lower bound).",
        "% Stable = mean share of evaluations after first 99% val acc that stay >= 99%.",
        "% Min val after = lowest val acc after first reaching 99%, over seeds.",
        "\\caption{Exp.~3, regularizers at 50\\% data (seeds 0--2). Median steps are censored medians. Stable: share of evaluations after first reaching 99\\% that stay $\\ge$99\\%; min val.: lowest validation accuracy after that point.}",
        "\\label{tab:regularizers}",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Regularizer & Reached 99\\% & Median steps & Stable & Min val.\\ after \\\\",
        "\\midrule",
    ]
    for label, filt in configs:
        s = next((s for s in summ if matches(s, **filt, init_scale=1.0, train_frac=0.5)), None)
        if s is None:
            lines.append(f"{label} & --- & --- & --- & --- \\\\")
            continue
        stab = "---" if s["mean_stable_frac"] is None else f"{100 * s['mean_stable_frac']:.0f}\\%"
        mn = "---" if s["min_val_after_generalizing"] is None else f"{100 * s['min_val_after_generalizing']:.0f}\\%"
        lines.append(f"{label} & {s['n_generalized']}/{s['n_runs']} & {_steps_str(s)} & {stab} & {mn} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "table1.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- Appendix figure
def plot_figA1(logs: list[dict[str, Any]], out: Path) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(TEXTWIDTH * 0.55, 2.0))
    for wd, st in WD_STYLE.items():
        run = _find(logs, **ADAMW_PLAIN, wd=wd, train_frac=0.5, seed=0)
        if run is None:
            continue
        x, y = _series(run, "weight_norm")
        ax.plot(x, y, color=st["color"], ls=st["ls"], label=st["label"])
        vs = run_metrics(run)["val_step"]
        if vs is not None:
            yv = next(r["weight_norm"] for r in run["history"] if r["step"] == vs)
            ax.scatter(vs, yv, color=st["color"], marker=st["marker"], s=14, zorder=3)
    ax.scatter([], [], color=INK, marker="o", s=14, label="first 99% val. acc.")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Optimization step (log scale)")
    ax.set_ylabel(r"$\|\theta\|_2$, all parameters (log)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    _save(fig, out, "figA1")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate paper figures and tables.")
    ap.add_argument("target", choices=["fig1", "fig2", "table1", "figA1", "all"])
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()

    logs = load_logs(args.logs)
    out = Path(args.out)
    jobs = {"fig1": plot_fig1, "fig2": plot_fig2, "table1": make_table1, "figA1": plot_figA1}
    for name, fn in jobs.items():
        if args.target in (name, "all"):
            fn(logs, out)
            print(f"wrote {name}")


if __name__ == "__main__":
    main()
