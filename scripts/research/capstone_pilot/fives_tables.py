"""Render the external FIVES capstone results as Markdown tables."""
import json
from pathlib import Path

import numpy as np


OUT = Path(__file__).resolve().parents[3] / "reports/research/capstone_pilot"
BUDGET_REPS = {"w16": 5, "b12": 3}
CATEGORIES = {
    "overall": "Overall",
    "A": "AMD",
    "D": "Diabetic retinopathy",
    "G": "Glaucoma",
    "N": "Normal",
}


def pp(value):
    return f"{100 * value:+.2f}"


def ci(values):
    return f"[{100 * values[0]:+.2f}, {100 * values[1]:+.2f}]" if values else "—"


def pvalue(value):
    return "—" if value is None else f"{value:.4g}"


def _complete_single_run_names():
    return {
        f"{arm}_{budget}_r{rep}"
        for budget, nrep in BUDGET_REPS.items()
        for arm in ("IN", "SOL")
        for rep in range(nrep)
    }


def _subset(rows):
    expected = _complete_single_run_names()
    return {stem: row for stem, row in rows.items() if expected <= set(row.get("models", {}))}


def _contrast_row(summary, metric, budget):
    claim = summary["contrasts"][budget][metric]
    key = f"{metric}_{budget}"
    holm = summary.get("holm_confirmatory", {})
    raw = holm.get("p_raw", {}).get(key, claim.get("p_ttest_replicates"))
    adjusted = claim.get("p_holm", holm.get("p_holm", {}).get(key))
    return (
        f"| {key} | {pp(claim['delta_mean'])} | {ci(claim['ci95_crossed_bootstrap'])} | "
        f"{ci(claim['ci95_replicate_t'])} | {claim['reps_positive']}/{len(summary['contrasts'][budget]['reps'])} | "
        f"{claim['decision']} | {pvalue(raw)} | {pvalue(adjusted)} | {claim.get('confirmed_familywise', False)} |"
    )


def _bootstrap_tables(title, values):
    lines = [
        f"## {title}",
        "",
        "| Group | Dice | Full-FOV AUC | AP | clDice |",
        "|---|---|---|---|---|",
    ]
    for group in ("overall", "A", "D", "G", "N"):
        metrics = values[group]
        cells = []
        for metric in ("dice", "auc_full", "ap", "cldice"):
            item = metrics[metric]
            lo, hi = item["ci95_image_bootstrap"]
            cells.append(f"{item['mean']:.4f} [{lo:.4f}, {hi:.4f}]")
        lines.append(f"| {CATEGORIES[group]} | {' | '.join(cells)} |")
    return lines


def _paired_native(rows):
    """Deliverable rescaled (protocol) vs native (diagnostic) on the images that have both; descriptive only."""
    paired = [row["models"] for _, row in sorted(rows.items())
              if {"deliverable", "diagnostic_native"} <= set(row.get("models", {}))]
    lines = ["## Native vs rescaled, paired on subset S — DIAGNOSTIC ONLY", ""]
    if not paired:
        return lines + ["No image has both results."]
    lines += [f"Images: {len(paired)}. Image-bootstrap CI95 of the mean difference (10,000 draws, seed 70000).", "",
              "| Metric | Rescaled (protocol) | Native (diagnostic) | Native − rescaled (pp) | CI95 (pp) | Native better |",
              "|---|---|---|---|---|---|"]
    rng = np.random.default_rng([70000])
    for metric in ("dice", "auc_full", "ap"):
        rescaled = np.array([m["deliverable"][metric] for m in paired])
        native = np.array([m["diagnostic_native"][metric] for m in paired])
        diff = native - rescaled
        boot = diff[rng.integers(diff.size, size=(10000, diff.size))].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        lines.append(f"| {metric} | {rescaled.mean():.4f} | {native.mean():.4f} | {pp(diff.mean())} | "
                     f"[{100 * lo:+.2f}, {100 * hi:+.2f}] | {int((diff > 0).sum())}/{diff.size} |")
    return lines


def render(summary: dict, rows: dict[str, dict]) -> str:
    """Return a complete Markdown report without reading or writing files."""
    deliverable = {stem: row for stem, row in rows.items() if "deliverable" in row.get("models", {})}
    subset = _subset(rows)
    lines = [
        "# FIVES capstone tables",
        "",
        "## Counts",
        "",
        f"- Images with a deliverable result: {len(deliverable)} (expected 200)",
        f"- Subset images with all 16 single-run results: {len(subset)} (expected 100)",
        "",
        "## Confirmatory family",
        "",
        "All deltas and confidence intervals are percentage points (SOL − IN).",
        "",
        "| Claim | Delta (pp) | CI95 crossed bootstrap (pp) | CI95 replicate t (pp) | Replicates > 0 | Decision | p raw | p Holm | Confirmed familywise |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for metric, budget in (("ap", "w16"), ("ap", "b12"), ("dice", "w16"), ("dice", "b12")):
        lines.append(_contrast_row(summary, metric, budget))

    lines += [
        "",
        "## Exploratory: fixed-threshold Dice",
        "",
        "These dice_t05 contrasts are exploratory; deltas and intervals are percentage points.",
        "",
        "| Budget | Delta (pp) | CI95 crossed bootstrap (pp) | CI95 replicate t (pp) | Label |",
        "|---|---|---|---|---|",
    ]
    for budget in ("w16", "b12"):
        item = summary["contrasts"][budget]["dice_t05"]
        lines.append(
            f"| {budget} | {pp(item['delta_mean'])} | {ci(item['ci95_crossed_bootstrap'])} | "
            f"{ci(item['ci95_replicate_t'])} | {item.get('label', 'exploratory')} |"
        )

    lines += [
        "",
        "## Per-replicate deltas on the 16-run subset",
        "",
        "| Budget | Replicate | Dice delta (pp) | AP delta (pp) | Images |",
        "|---|---|---|---|---|",
    ]
    for budget, nrep in BUDGET_REPS.items():
        for rep in range(nrep):
            deltas = {}
            for metric in ("dice", "ap"):
                values = [
                    row["models"][f"SOL_{budget}_r{rep}"][metric]
                    - row["models"][f"IN_{budget}_r{rep}"][metric]
                    for row in subset.values()
                ]
                deltas[metric] = sum(values) / len(values) if values else float("nan")
            lines.append(
                f"| {budget} | r{rep} | {pp(deltas['dice'])} | {pp(deltas['ap'])} | {len(subset)} |"
            )

    lines += [""] + _bootstrap_tables("AC4 deliverable", summary["ac4"])
    diagnostic = summary["diagnostic_native"]
    lines += [""] + _bootstrap_tables(
        f"Native-resolution diagnostic — {diagnostic.get('label', 'DIAGNOSTIC ONLY')}",
        diagnostic["results"],
    )

    lines += ["", *_paired_native(rows)]

    ordered = sorted(
        ((row["models"]["deliverable"]["dice"], stem) for stem, row in deliverable.items()),
        key=lambda item: (item[0], item[1]),
    )
    lines += ["", "## Demo selection rule", ""]
    if ordered:
        minimum = ordered[0]
        lower_median = ordered[(len(ordered) - 1) // 2]
        lines += [
            "Sort all images with a deliverable result by `(deliverable Dice, stem)` ascending.",
            "",
            f"- Minimum Dice (index 0): `{minimum[1]}` — {minimum[0]:.4f}",
            f"- Lower median (index (n−1)//2): `{lower_median[1]}` — {lower_median[0]:.4f}",
        ]
    else:
        lines.append("No image has a deliverable result.")
    return "\n".join(lines) + "\n"


def main():
    summary_path = OUT / "fives_summary.json"
    if not summary_path.exists():
        raise SystemExit(f"FIVES summary is missing: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("status") != "COMPLETE":
        raise SystemExit(f"FIVES summary is not COMPLETE (status={summary.get('status')!r}): {summary_path}")
    rows = {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((OUT / "fives").glob("*.json"))
    }
    output = OUT / "fives_tables.md"
    text = render(summary, rows)
    output.write_text(text, encoding="utf-8")
    print(f"wrote {output} ({len(text.splitlines())} lines)")


if __name__ == "__main__":
    main()
