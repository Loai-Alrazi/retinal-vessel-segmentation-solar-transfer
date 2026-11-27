"""Markdown tables for C1_C2_REPORT.md, regenerated from capstone_summary.json, summary.json (Stage 1) and the run records.

Adds one derived readout (DR-001 A2 item 3(v)): the one-sided replicate-t NI p-value, H0: delta <= -1 pp. It is the
p-value form of the pre-registered t-CI rule and does not replace that rule."""
import json
from pathlib import Path

import numpy as np
from scipy import stats

OUT = Path(__file__).resolve().parents[3] / "reports/research/capstone_pilot"
B1_TRAIN_MPX = 6.9  # Stage 1 records predate train_label_px; measured value from DR-001 A1 item 1


def pp(x):
    return f"{100 * x:+.2f}"


def ci(c):
    return f"[{100 * c[0]:+.2f}, {100 * c[1]:+.2f}]" if c else "—"


def ni_p(per_rep, margin=0.01):
    x = np.asarray(per_rep, float) + margin
    return float(stats.t.sf(x.mean() / (x.std(ddof=1) / np.sqrt(len(x))), len(x) - 1))


def main():
    cap = json.loads((OUT / "capstone_summary.json").read_text())
    s1 = json.loads((OUT / "summary.json").read_text())["contrasts"]["SOL_vs_IN_b1"]
    runs = {p.stem: json.loads(p.read_text()) for p in (OUT / "runs").glob("*.json")}
    C = {t: cap["contrasts"][f"SOL_vs_IN_{t}"] for t in ("w16", "b12") if f"SOL_vs_IN_{t}" in cap["contrasts"]}
    holm = cap["holm_dice_across_budgets"]
    L = ["## Budgets (training and validation labels, two axes)", "",
         "| Budget | Training labels, FOV Mpx (per replicate) | Validation labels, Mpx (threshold only) | Updates | Replicates |",
         "|---|---|---|---|---|"]
    for t, c in C.items():
        r0 = runs[f"IN_{t}_r0"]
        L.append(f"| {t} | {', '.join(f'{v / 1e6:.2f}' for v in c['train_label_px'])} | {c['val_label_px'] / 1e6:.1f} | "
                 f"{r0['updates']} | {len(c['reps'])} |")
    L.insert(5, f"| b1 (Stage 1) | ≈ {B1_TRAIN_MPX} | 20.7 | 800 | 5 |")
    L += ["", "## Primary: test Dice at the validation-selected threshold (Δ = SOL − IN, pp)", "",
          "| Budget | IN | SOL | Δ | CI95 crossed bootstrap | CI95 replicate t | Replicates > 0 | Pre-registered verdict | "
          "NI reading (δ = 1 pp) | NI one-sided p (t) | p two-sided (t) | p Holm |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    b1 = s1["dice"]
    L.append(f"| b1 (Stage 1) | {b1['IN_mean']:.4f} | {b1['SOL_mean']:.4f} | {pp(b1['delta_mean'])} | {ci(b1['ci95_crossed_bootstrap'])} | "
             f"{ci(b1['ci95_replicate_t'])} | {b1['reps_positive']}/5 | {b1['decision']} | not pre-registered (estimate only) | "
             f"{ni_p(b1['per_rep']):.3g} (descriptive) | {holm['p_raw'].get('b1', float('nan')):.3g} | {holm['p_holm'].get('b1', float('nan')):.3g} |")
    for t, c in C.items():
        d = c["dice"]
        L.append(f"| {t} | {d['IN_mean']:.4f} | {d['SOL_mean']:.4f} | {pp(d['delta_mean'])} | {ci(d['ci95_crossed_bootstrap'])} | "
                 f"{ci(d['ci95_replicate_t'])} | {d['reps_positive']}/{len(c['reps'])} | {d.get('decision')} | "
                 f"{d.get('non_inferiority_1pp')} | {ni_p(d['per_rep']):.3g} | {holm['p_raw'].get(t, float('nan')):.3g} | "
                 f"{holm['p_holm'].get(t, float('nan')):.3g} |")
    for title, metric, note in (("Pre-registered secondary: AP (test-informed on HRF; confirmatory only on FIVES)", "ap", True),
                                ("Pre-registered sensitivity, label-free: test Dice at fixed t = 0.5 (no decision)", "dice_t05", False),
                                ("Exploratory (uncorrected): full AUC on the 400k subsample", "auc", False),
                                ("Exploratory (uncorrected): clDice", "cldice", False),
                                ("DIAGNOSTIC ONLY: test Dice at each run's oracle test threshold (never in a rule, AC or headline)",
                                 "diagnostic_oracle_dice", False)):
        L += ["", f"## {title}", "", "| Budget | IN | SOL | Δ (pp) | CI95 crossed bootstrap | CI95 replicate t | Replicates > 0 |"
              + (" Verdict |" if note else ""), "|---|---|---|---|---|---|---|" + ("---|" if note else "")]
        if metric in ("ap", "auc", "cldice"):
            b = s1[metric]
            L.append(f"| b1 (Stage 1) | {b['IN_mean']:.4f} | {b['SOL_mean']:.4f} | {pp(b['delta_mean'])} | {ci(b['ci95_crossed_bootstrap'])} | "
                     f"{ci(b['ci95_replicate_t'])} | {b['reps_positive']}/5 |" + (" (Stage 1: exploratory) |" if note else ""))
        for t, c in C.items():
            d = c[metric]
            L.append(f"| {t} | {d['IN_mean']:.4f} | {d['SOL_mean']:.4f} | {pp(d['delta_mean'])} | {ci(d['ci95_crossed_bootstrap'])} | "
                     f"{ci(d['ci95_replicate_t'])} | {d['reps_positive']}/{len(c['reps'])} |" + (f" {d.get('decision')} |" if note else ""))
    L += ["", "## Per replicate", "", "| Budget | r | Training image(s) / window | Δ Dice (pp) | Δ AP (pp) | Threshold IN | Threshold SOL | "
          "Oracle thr IN | Oracle thr SOL |", "|---|---|---|---|---|---|---|---|---|"]
    for t, c in C.items():
        for i, r in enumerate(c["reps"]):
            st = c["train_stems"][i]
            where = f"{st[0]} {c['window'][i]}" if c["window"][i] else f"{len(st)} images"
            L.append(f"| {t} | {r} | {where} | {100 * c['dice']['per_rep'][i]:+.2f} | {100 * c['ap']['per_rep'][i]:+.2f} | "
                     f"{c['val_thresholds']['IN'][i]} | {c['val_thresholds']['SOL'][i]} | "
                     f"{c['diagnostic_oracle_thresholds']['IN'][i]} | {c['diagnostic_oracle_thresholds']['SOL'][i]} |")
    L += ["", "## Compute (measured)", "", "| Run | Train s | s/update | Eval s | Peak GB | Non-finite losses |", "|---|---|---|---|---|---|"]
    for name in sorted(k for k in runs if "_w16_" in k or "_b12_" in k):
        r = runs[name]
        L.append(f"| {name} | {r['train_s']} | {r['s_per_update']} | {r['eval_s']} | {r['peak_alloc_GB']} | {r['nonfinite_logged']} |")
    L += ["", "## Integrity (from capstone_summary.json)", ""]
    for k, v in cap["integrity"].items():
        L.append(f"- `{k}`: {all(v.values()) if isinstance(v, dict) else v}" + (f" ({len(v)} files)" if isinstance(v, dict) else ""))
    text = "\n".join(L) + "\n"
    (OUT / "c1c2_tables.md").write_text(text, encoding="utf-8")
    print(f"wrote {OUT / 'c1c2_tables.md'} ({len(L)} lines)")


if __name__ == "__main__":
    main()
