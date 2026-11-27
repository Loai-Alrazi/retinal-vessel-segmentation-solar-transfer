"""Generate publication-style figures for the retinal-vessel capstone."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
REPORT_DIR = ROOT / "reports/research/capstone_pilot"
FIGURES_DIR = REPORT_DIR / "figures"
FIVES_SUMMARY = REPORT_DIR / "fives_summary.json"
B1_TRAIN_MPX = 6.9
COLORS = {"IN": "#2a78d6", "SOL": "#eb6834"}
BACKGROUND = "#fcfcfb"
TEXT = "#0b0b0b"
SECONDARY = "#52514e"
GRID = "#e6e5e1"


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _runs():
    return {path.stem: _json(path) for path in (REPORT_DIR / "runs").glob("*.json")}


def _style():
    plt.rcParams.update({
        "figure.facecolor": BACKGROUND,
        "axes.facecolor": BACKGROUND,
        "savefig.facecolor": BACKGROUND,
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "axes.edgecolor": SECONDARY,
        "xtick.color": SECONDARY,
        "ytick.color": SECONDARY,
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "lines.linewidth": 1.5,
        "lines.markersize": 6,
        "legend.frameon": False,
    })


def _finish(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def _decorate(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def fig1_training_label_curve(output, runs=None):
    runs = _runs() if runs is None else runs
    budgets = ("w16", "b1", "b12")
    labels = {}
    for budget in budgets:
        if budget == "b1":
            labels[budget] = B1_TRAIN_MPX
        else:
            values = [r["train_label_px"] / 1e6 for r in runs.values() if r.get("arm") == "IN" and r.get("name", "").split("_")[1] == budget]
            labels[budget] = float(np.mean(values))
    x = np.asarray([labels[b] for b in budgets])
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))
    for ax, metric, title in zip(axes, ("dice", "ap"), ("Test Dice", "Test AP")):
        for arm_index, arm in enumerate(("IN", "SOL")):
            groups = []
            for budget in budgets:
                records = [r for r in runs.values() if r.get("arm") == arm and r.get("name", "").split("_")[1] == budget]
                records.sort(key=lambda r: r["rep"])
                groups.append(np.asarray([r["test_mean"][metric] for r in records]))
            means = np.asarray([values.mean() for values in groups])
            ax.plot(x, means, color=COLORS[arm], marker="o", label=arm, zorder=3)
            for budget_index, values in enumerate(groups):
                jitter = np.linspace(-0.018, 0.018, len(values)) + (arm_index - 0.5) * 0.012
                ax.scatter(x[budget_index] * np.exp(jitter), values, s=15, color=COLORS[arm], alpha=0.28, edgecolors="none", zorder=2)
            vertical_offset = -6 if arm == "IN" else 6
            ax.annotate(arm, (x[-1], means[-1]), xytext=(7, vertical_offset), textcoords="offset points",
                        color=COLORS[arm], va="center", fontweight="bold", clip_on=False)
        ax.set_xscale("log")
        ax.set_xticks(x, [f"{v:.2g}" for v in x])
        ax.set_xlabel("Training labels (Mpx)")
        ax.set_ylabel(title)
        ax.set_title(title)
        _decorate(ax)
        ax.legend(loc="best")
    fig.tight_layout(w_pad=2.4)
    _finish(fig, output)


def _error_panel(ax, title, budgets, stats, dice=False):
    positions = np.arange(len(budgets), dtype=float)
    for index, (label, key, width, capsize, linewidth) in enumerate((
        ("Crossed bootstrap CI95", "ci95_crossed_bootstrap", 0.09, 5, 2.4),
        ("Replicate-t CI95", "ci95_replicate_t", -0.09, 3, 1.0),
    )):
        centers = np.asarray([stats[b]["delta_mean"] * 100 for b in budgets])
        intervals = [stats[b][key] for b in budgets]
        lower = centers - np.asarray([interval[0] * 100 for interval in intervals])
        upper = np.asarray([interval[1] * 100 for interval in intervals]) - centers
        ax.errorbar(positions + width, centers, yerr=np.vstack([lower, upper]), fmt="o", color=TEXT,
                    ecolor=SECONDARY, elinewidth=linewidth, capsize=capsize, markersize=4.5,
                    label=label, zorder=3 + index)
    ax.axhline(0, color="#b8b7b3", linewidth=1.0, zorder=1)
    if dice:
        ax.axhline(-1, color=SECONDARY, linestyle="--", linewidth=1.0, label="NI margin", zorder=1)
    ax.set_xticks(positions, budgets)
    ax.set_ylabel("SOL − IN (pp)")
    ax.set_title(title)
    _decorate(ax)


def fig2_delta_by_budget(output, capstone, stage1, fives=None):
    fig, axes = plt.subplots(2 if fives else 1, 2, figsize=(9.0, 6.6 if fives else 3.5), squeeze=False)
    hr = {}
    for metric in ("dice", "ap"):
        hr[metric] = {
            "w16": capstone["contrasts"]["SOL_vs_IN_w16"][metric],
            "b1": stage1["contrasts"]["SOL_vs_IN_b1"][metric],
            "b12": capstone["contrasts"]["SOL_vs_IN_b12"][metric],
        }
    _error_panel(axes[0, 0], "HRF Dice", ("w16", "b1", "b12"), hr["dice"], dice=True)
    _error_panel(axes[0, 1], "HRF AP", ("w16", "b1", "b12"), hr["ap"])
    if fives:
        for column, metric in enumerate(("dice", "ap")):
            values = {budget: fives["contrasts"][budget][metric] for budget in ("w16", "b12")}
            _error_panel(axes[1, column], f"FIVES {metric.upper() if metric == 'ap' else 'Dice'}", ("w16", "b12"), values, dice=metric == "dice")
    handles = [
        Line2D([], [], color=SECONDARY, marker="o", linewidth=2.4, markersize=4.5, label="Crossed bootstrap CI95"),
        Line2D([], [], color=SECONDARY, marker="o", linewidth=1.0, markersize=4.5, label="Replicate-t CI95"),
        Line2D([], [], color=SECONDARY, linestyle="--", linewidth=1, label="NI margin (Dice)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.08, 1, 1), h_pad=2.2, w_pad=2.2)
    _finish(fig, output)


def fig3_ac4_by_category(output, fives):
    groups = ("overall", "A", "D", "G", "N")
    names = ("Overall", "AMD", "DR", "Glaucoma", "Normal")
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.7))
    for ax, metric, title in zip(axes, ("dice", "auc_full"), ("Deliverable Dice", "Full-FOV AUC")):
        items = [fives["ac4"][group][metric] for group in groups]
        mean = np.asarray([item["mean"] for item in items])
        low = np.asarray([item["ci95_image_bootstrap"][0] for item in items])
        high = np.asarray([item["ci95_image_bootstrap"][1] for item in items])
        x = np.arange(len(groups))
        ax.errorbar(x, mean, yerr=np.vstack([mean - low, high - mean]), fmt="o", color=COLORS["IN"],
                    ecolor=COLORS["IN"], capsize=4, linewidth=1.5, markersize=6)
        ax.set_xticks(x, names, rotation=20, ha="right")
        ax.set_ylabel(title)
        ax.set_title(title)
        _decorate(ax)
    fig.tight_layout(w_pad=2.5)
    _finish(fig, output)


def _read_overlay(stem):
    path = REPORT_DIR / "demo" / f"{stem}_overlay.png"
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"demo overlay is missing or unreadable: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def fig4_demo(output, stems):
    images = [_read_overlay(stem) for stem in stems]
    fig, axes = plt.subplots(len(stems), 2, figsize=(10, 3.6 * len(stems)), squeeze=False,
                             gridspec_kw={"width_ratios": [1.8, 1]})
    for row, (stem, image) in enumerate(zip(stems, images)):
        h, w = image.shape[:2]
        scale = min(1.0, 900 / w)
        overview = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else image
        crop_size = min(500, h, w)
        y0, x0 = (h - crop_size) // 2, (w - crop_size) // 2
        crop = image[y0:y0 + crop_size, x0:x0 + crop_size]
        axes[row, 0].imshow(overview)
        axes[row, 0].set_title(f"{stem}: overlay overview")
        axes[row, 1].imshow(crop)
        axes[row, 1].set_title("Centre crop (500 × 500 px)")
        for ax in axes[row]:
            ax.axis("off")
    legend = [
        Patch(facecolor="#ffff00", label="TP"),
        Patch(facecolor="#ff0000", label="FP"),
        Patch(facecolor="#0050ff", label="FN"),
    ]
    fig.legend(handles=legend, title="Overlay colours", loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.005))
    fig.tight_layout(rect=(0, 0.12, 1, 1), h_pad=1.5)
    _finish(fig, output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo-stems", nargs="+", metavar="STEM")
    args = parser.parse_args(argv)
    _style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    capstone = _json(REPORT_DIR / "capstone_summary.json")
    stage1 = _json(REPORT_DIR / "summary.json")
    fives = _json(FIVES_SUMMARY) if FIVES_SUMMARY.exists() else None
    if fives and fives.get("status") != "COMPLETE":
        fives = None
    fig1_training_label_curve(FIGURES_DIR / "fig1_training_label_curve.png")
    fig2_delta_by_budget(FIGURES_DIR / "fig2_delta_by_budget.png", capstone, stage1, fives)
    if fives:
        fig3_ac4_by_category(FIGURES_DIR / "fig3_ac4_by_category.png", fives)
    else:
        print("skipped FIVES panels in fig2_delta_by_budget.png: fives_summary.json is absent or not COMPLETE")
        print("skipped fig3_ac4_by_category.png: fives_summary.json is absent or not COMPLETE")
    if args.demo_stems:
        fig4_demo(FIGURES_DIR / "fig4_demo.png", args.demo_stems)
    else:
        print("skipped fig4_demo.png: no --demo-stems were provided")


if __name__ == "__main__":
    main()
