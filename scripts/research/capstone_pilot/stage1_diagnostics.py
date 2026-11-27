"""
Read-only Stage 1 diagnostics for the HRF pilot (no training, no checkpoint writes).

Re-derives every run's initial encoder/decoder hashes and crop-plan hash from the unchanged solar checkpoints and the
current pilot code, then tabulates per-run results, per-category deltas, validation curves, threshold placement and
compute. Writes reports/research/capstone_pilot/stage1_diagnostics.json.

usage: stage1_diagnostics.py
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pilot_hrf as P  # noqa: E402

ARMS, REPS, BUDGET = ("IN", "SOL", "SOLF"), range(5), 1
METRICS = ("dice", "auc", "ap", "cldice")


def main():
    runs = {(a, r): json.loads((P.OUT / "runs" / f"{a}_b{BUDGET}_r{r}.json").read_text()) for a in ARMS for r in REPS}
    out = {"checks": {}, "runs": [], "per_category": {}, "curves": {}, "compute": {}}

    # ---- provenance: recompute init hashes and plan hashes with the current code and the on-disk checkpoints
    chk = out["checks"]
    for r in REPS:
        stems = P.training_stems(BUDGET, r)
        plan = P.crop_plan([P.load(s) for s in stems], P.UPDATES[BUDGET], r)
        ph = hashlib.sha256(json.dumps(plan[:64]).encode()).hexdigest()[:16]
        for a in ARMS:
            m = P.build(a, r, "cpu")
            rec = runs[(a, r)]
            chk[f"{a}_r{r}"] = {
                "train_stems_match": rec["train_stems"] == stems,
                "plan_hash_recomputed_match": rec["plan_hash"] == ph,
                "encoder_hash_recomputed_match": rec["encoder_hash_init"] == P.part_hash(m, True),
                "decoder_hash_recomputed_match": rec["decoder_hash_init"] == P.part_hash(m, False),
                "test_stems_match": [t["stem"] for t in rec["test"]] == P.TEST,
                "nonfinite_logged": rec["nonfinite_logged"],
            }
        sol, inn, solf = runs[("SOL", r)], runs[("IN", r)], runs[("SOLF", r)]
        chk[f"pairing_r{r}"] = {
            "SOL_IN_decoder_equal": sol["decoder_hash_init"] == inn["decoder_hash_init"],
            "SOLF_decoder_differs_by_design": solf["decoder_hash_init"] != inn["decoder_hash_init"],
            "SOL_SOLF_encoder_equal": sol["encoder_hash_init"] == solf["encoder_hash_init"],
            "plan_hash_equal_all_arms": len({runs[(a, r)]["plan_hash"] for a in ARMS}) == 1,
            "config_equal_all_arms": len({json.dumps([runs[(a, r)][f] for f in P.PAIR_FIELDS]) for a in ARMS}) == 1,
        }
    chk["IN_encoder_constant_across_reps"] = len({runs[("IN", r)]["encoder_hash_init"] for r in REPS}) == 1
    chk["SOL_encoder_distinct_across_reps"] = len({runs[("SOL", r)]["encoder_hash_init"] for r in REPS}) == 5
    chk["decoder_distinct_across_reps"] = len({runs[("IN", r)]["decoder_hash_init"] for r in REPS}) == 5
    chk["all_pass"] = all(v if isinstance(v, bool) else (all(x is True or x == 0 for x in v.values()))
                          for v in chk.values())

    # ---- per-run table
    lo, hi = float(P.THRESHOLDS[0]), float(P.THRESHOLDS[-1])
    for r in REPS:
        for a in ARMS:
            rec = runs[(a, r)]
            out["runs"].append({
                "run": rec["name"], "train_stem": rec["train_stems"][0], "threshold": rec["threshold"],
                "threshold_at_grid_edge": rec["threshold"] in (lo, hi),
                "val_best_final": round(rec["curve"][-1]["val_dice_best"], 4),
                "val_t05_final": round(rec["curve"][-1]["val_dice_t0.5"], 4),
                **{m: round(rec["test_mean"][m], 4) for m in METRICS},
                "train_s": rec["train_s"], "eval_s": rec["eval_s"], "peak_alloc_GB": rec["peak_alloc_GB"],
                "final_logged_loss": rec["losses"][-1][1]})

    # ---- per-category paired deltas (mean over 5 reps x 10 images of that category)
    for arm in ("SOL", "SOLF"):
        for cat in P.CATS:
            d = {m: [] for m in METRICS}
            for r in REPS:
                for a_row, b_row in zip(runs[(arm, r)]["test"], runs[("IN", r)]["test"]):
                    if a_row["stem"].endswith(cat):
                        for m in METRICS:
                            d[m].append(a_row[m] - b_row[m])
            out["per_category"][f"{arm}-IN_{cat}"] = {m: round(float(np.mean(v)), 4) for m, v in d.items()}
        img = np.array([[a_row["dice"] - b_row["dice"] for a_row, b_row in zip(runs[(arm, r)]["test"], runs[("IN", r)]["test"])]
                        for r in REPS]).mean(axis=0)
        out["per_category"][f"{arm}-IN_images_with_positive_mean_dDice"] = f"{int((img > 0).sum())}/{img.size}"

    # ---- validation curves (val_dice_best, 3 val images), mean over reps
    for a in ARMS:
        steps = [c["update"] for c in runs[(a, 0)]["curve"]]
        vals = np.array([[c["val_dice_best"] for c in runs[(a, r)]["curve"]] for r in REPS])
        out["curves"][a] = {"updates": steps, "val_dice_best_mean": [round(float(v), 4) for v in vals.mean(0)],
                            "val_dice_best_sd": [round(float(v), 4) for v in vals.std(0, ddof=1)]}

    # ---- compute
    tr = sum(runs[k]["train_s"] for k in runs)
    ev = sum(runs[k]["eval_s"] for k in runs)
    out["compute"] = {"runs": len(runs), "train_h": round(tr / 3600, 2), "eval_h": round(ev / 3600, 2),
                      "total_gpu_h": round((tr + ev) / 3600, 2),
                      "median_run_min": round(float(np.median([(runs[k]["train_s"] + runs[k]["eval_s"]) / 60 for k in runs])), 1),
                      "peak_alloc_GB_max": max(runs[k]["peak_alloc_GB"] for k in runs)}

    (P.OUT / "stage1_diagnostics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("per_category", "curves", "compute")}, indent=1))
    print("checks all_pass:", chk["all_pass"])
    for row in out["runs"]:
        print(row)


if __name__ == "__main__":
    main()
