"""Evaluate the frozen capstone models on the HRF deliverable and FIVES."""
import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import pilot_hrf as P  # noqa: E402

FOV_CUTOFF = 15
FIVES = P.ROOT / "data/external/fives"
FIVES_OUT = P.OUT / "fives"
EVAL_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
LETTERS = "ADGN"
PATTERN = re.compile(r"^(\d+)_([ADGN])\.png$", re.I)


def write_once_guard(path):
    """Abort before evaluation when a protected output already exists."""
    if Path(path).exists():
        raise SystemExit(f"write-once output already exists: {path}")


def _record_base():
    return {"eval_sha": EVAL_SHA, "pilot_script_sha": P.SCRIPT_SHA}


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**_record_base(), **value}, indent=1))


def _parsed(path):
    m = PATTERN.match(Path(path).name)
    if not m:
        raise SystemExit(f"invalid FIVES filename: {Path(path).name}")
    return int(m.group(1)), m.group(2).upper()


def _files(folder):
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".png"]
    for p in files:
        _parsed(p)
    return sorted(files, key=lambda p: (_parsed(p)[1], _parsed(p)[0]))


def resolve_fives(root=FIVES):
    """Resolve split/image/label folders, allowing one wrapper directory."""
    root = Path(root)
    bases = [root] + ([p for p in root.iterdir() if p.is_dir()] if root.exists() else [])
    found = []
    for base in bases:
        children = [p for p in base.iterdir() if p.is_dir()] if base.exists() else []
        splits = {p.name.casefold(): p for p in children if p.name.casefold() in {"train", "test"}}
        if set(splits) != {"train", "test"}:
            continue
        item = {}
        valid = True
        for split in ("train", "test"):
            sub = [p for p in splits[split].iterdir() if p.is_dir()]
            by_name = {}
            for p in sub:
                key = " ".join(p.name.casefold().split())
                if key in {"original", "ground truth"}:
                    by_name.setdefault(key, []).append(p)
            if any(len(by_name.get(k, [])) != 1 for k in ("original", "ground truth")):
                valid = False
                break
            item[split] = {"images": by_name["original"][0], "labels": by_name["ground truth"][0]}
        if valid:
            found.append(item)
    if len(found) != 1:
        raise SystemExit(f"FIVES layout missing or ambiguous under {root}: found {len(found)} candidates")
    return found[0]


def fov_mask(rgb):
    """Largest 8-connected bright component, with internal holes filled."""
    from scipy import ndimage
    bright = np.max(rgb, axis=2) > FOV_CUTOFF
    labels, n = ndimage.label(bright, structure=np.ones((3, 3), dtype=np.uint8))
    if not n:
        raise SystemExit("empty FOV")
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return ndimage.binary_fill_holes(labels == int(np.argmax(sizes))).astype(bool)


def preprocess_fives(rgb):
    """Return scaled CLAHE green image, native FOV, bbox width D, and scale s."""
    fov = fov_mask(rgb)
    ys, xs = np.nonzero(fov)
    d = int(xs.max() - xs.min() + 1)
    scale = 3263.0 / d
    h, w = rgb.shape[:2]
    green = cv2.resize(rgb[:, :, 1], (round(w * scale), round(h * scale)), interpolation=cv2.INTER_LINEAR)
    return P.CLAHE.apply(green), fov, d, scale


def resize_probability(prob, shape=(2048, 2048)):
    """Resize a probability map back to native (height, width)."""
    return cv2.resize(prob, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)


def select_subset(test_files):
    """Return the pre-registered 25-of-50 subset within each category."""
    selected = []
    for k, letter in enumerate(LETTERS):
        group = sorted((Path(p) for p in test_files if _parsed(p)[1] == letter), key=lambda p: _parsed(p)[0])
        if len(group) != 50:
            raise AssertionError(f"expected 50 test images for {letter}, got {len(group)}")
        take = np.random.default_rng([40000, k]).choice(50, 25, replace=False)
        selected.extend(group[int(i)] for i in take)
    return selected


def binned_auc(scores, labels, bins=2 ** 20):
    """Approximate AUC with ordered bins, treating every within-bin score as an exact tie."""
    scores, labels = np.asarray(scores, float).ravel(), np.asarray(labels, bool).ravel()
    if scores.size != labels.size or not labels.any() or labels.all():
        raise ValueError("AUC needs equally-sized scores with both classes")
    index = np.floor(np.clip(scores, 0, 1) * bins).astype(np.int64)
    index = np.minimum(index, bins - 1)
    pos = np.bincount(index[labels], minlength=bins).astype(np.float64)
    neg = np.bincount(index[~labels], minlength=bins).astype(np.float64)
    return _auc_from_hist(pos, neg)


def _auc_from_hist(pos, neg):
    """Mann-Whitney AUC from ordered positive and negative histograms."""
    below = np.cumsum(neg) - neg
    return float(np.sum(pos * (below + 0.5 * neg)) / (pos.sum() * neg.sum()))


def select_arm(records):
    """Choose the C2 deliverable arm from final validation Dice."""
    means = {}
    for arm in ("IN", "SOL"):
        rows = [r for r in records if r["arm"] == arm]
        if len(rows) != 3:
            raise AssertionError(f"expected three {arm} C2 records")
        final = []
        for row in rows:
            if row["curve"][-1]["update"] != 1600:
                raise AssertionError("C2 final curve update must be 1600")
            final.append(row["curve"][-1]["val_dice_best"])
        means[arm] = float(np.mean(final))
    chosen = "IN" if abs(means["SOL"] - means["IN"]) < 0.001 else max(means, key=means.get)
    return chosen, means


def _all_true(value):
    if isinstance(value, dict):
        return bool(value) and all(_all_true(v) for v in value.values())
    return value is True


def _load_records(tags=("w16", "b12")):
    records = {}
    reps = {"w16": 5, "b12": 3}
    for tag in tags:
        for arm in ("IN", "SOL"):
            for rep in range(reps[tag]):
                path = P.OUT / "runs" / f"{arm}_{tag}_r{rep}.json"
                if not path.exists():
                    raise SystemExit(f"missing run record: {path}")
                row = json.loads(path.read_text())
                if row.get("arm") != arm or P.tag(row.get("budget")) != tag or row.get("rep") != rep:
                    raise SystemExit(f"record identity mismatch: {path}")
                records[(arm, tag, rep)] = row
    return records


def _weight(row):
    path = P.ROOT / row["weights"]["path"]
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != row["weights"]["sha256"]:
        raise SystemExit(f"weight sha256 mismatch: {path}")
    return path


def _model(row, device):
    from src.models.segmenter import build_segmentation_model
    model = build_segmentation_model("Unet", "densenet121", None, 1, 1)
    model.load_state_dict(torch.load(_weight(row), map_location="cpu", weights_only=True), strict=True)
    return model.to(device)


def _gpu_sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def _gpu_reset(device):
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats()


def _gpu_peak(device):
    return float(torch.cuda.max_memory_allocated() / 1e9) if torch.device(device).type == "cuda" else 0.0


def cmd_deliverable(device, output=None):
    """Score the selected ensemble on HRF exactly once."""
    output = Path(output or P.OUT / "deliverable_hrf.json")
    write_once_guard(output)
    records = _load_records(("b12",))
    summary_path = P.OUT / "capstone_summary.json"
    if not summary_path.exists():
        raise SystemExit("missing capstone_summary.json")
    summary = json.loads(summary_path.read_text())
    contrast = summary.get("contrasts", {}).get("SOL_vs_IN_b12", {})
    if contrast.get("complete") is not True or not _all_true(summary.get("integrity", {})):
        raise SystemExit("C2 summary is incomplete or its integrity checks did not all pass")
    chosen, means = select_arm(list(records.values()))
    rows = [records[(chosen, "b12", r)] for r in range(3)]
    models = [_model(r, device) for r in rows]
    _gpu_reset(device)
    started = time.time()
    val_counts = []
    for stem in P.VAL:
        pre, gt, fov = P.load(stem)
        val_counts.append({"stem": stem, **P.grid_counts(P.predict(models, pre, device, "flip4"), gt, fov)})
    threshold, val_dice = P.choose_threshold(val_counts)
    val_s, test_started = time.time() - started, time.time()
    tests, test_counts = [], []
    auc_pos, auc_neg = np.zeros(2 ** 20, np.int64), np.zeros(2 ** 20, np.int64)
    for stem in P.TEST:
        pre, gt, fov = P.load(stem)
        prob = P.predict(models, pre, device, "flip4")
        metrics = P.test_metrics(prob, gt, fov, stem, threshold)
        metrics["auc_full"] = float(__import__("sklearn.metrics").metrics.roc_auc_score(gt[fov], prob[fov]))
        tests.append(metrics)
        test_counts.append({"stem": stem, **P.grid_counts(prob, gt, fov)})
        scores, labels = prob[fov], gt[fov].astype(bool)
        index = np.minimum(np.floor(np.clip(scores, 0, 1) * len(auc_pos)).astype(np.int64), len(auc_pos) - 1)
        auc_pos += np.bincount(index[labels], minlength=len(auc_pos))
        auc_neg += np.bincount(index[~labels], minlength=len(auc_neg))
    k = int(np.argmin(np.abs(P.THRESHOLDS - threshold)))
    tp, fp, fn = (sum(c[name][k] for c in test_counts) for name in ("tp", "fp", "fn"))
    primary = {"dice": float(np.mean([r["dice"] for r in tests])),
               "auc_full": float(np.mean([r["auc_full"] for r in tests]))}
    pooled = {"dice": float(2 * tp / max(2 * tp + fp + fn, 1)),
              "auc_full": _auc_from_hist(auc_pos, auc_neg)}
    verdict = lambda x: "PASS" if x["dice"] >= 0.80 and x["auc_full"] >= 0.975 else "FAIL"
    a, b = verdict(primary), verdict(pooled)
    inputs = {arm: [records[(arm, "b12", r)]["curve"][-1]["val_dice_best"] for r in range(3)]
              for arm in ("IN", "SOL")}
    _write(output, {"arm_selection": {"final_val_dice_best": inputs, "means": means, "chosen": chosen},
                    "weights": [{"path": r["weights"]["path"], "sha256": r["weights"]["sha256"]} for r in rows],
                    "threshold": threshold, "val_dice": val_dice, "val_counts": val_counts,
                    "test": tests, "test_counts": test_counts, "aggregates": {"primary": primary, "pooled": pooled},
                    "ac2_primary": a, "ac2_pooled": b, "ac2": a if a == b else "AGGREGATION-DEPENDENT",
                    "timings": {"validation_s": round(val_s, 2), "test_s": round(time.time() - test_started, 2),
                                "total_s": round(time.time() - started, 2)}, "peak_gpu_memory_GB": _gpu_peak(device)})


def check_fives(root=FIVES):
    """Inspect FIVES images and FOV sanity without opening labels."""
    layout, counts = resolve_fives(root), {}
    split_files = {}
    for split in ("train", "test"):
        split_files[split] = _files(layout[split]["images"])
        counts[split] = {letter: sum(_parsed(p)[1] == letter for p in split_files[split]) for letter in LETTERS}
    train = sorted(split_files["train"], key=lambda p: _parsed(p)[0])[:20]
    details = []
    for path in train:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise SystemExit(f"cannot read FIVES image: {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        fov = fov_mask(rgb); ys, xs = np.nonzero(fov)
        d, height = int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
        fraction, ratio, scale = float(fov.mean()), d / height, 3263.0 / d
        passed = 0.5 <= fraction <= 0.95 and 0.9 <= ratio <= 1.1
        details.append({"file": path.name, "shape": list(rgb.shape[:2]), "fov_fraction": fraction,
                        "bbox_width": d, "bbox_height": height, "bbox_ratio": ratio, "D": d, "s": scale, "pass": passed})
    return {"root": str(Path(root)), "counts": counts, "train_first20": details,
            "status": "PASS" if len(details) == 20 and all(r["pass"] for r in details) else "FAIL"}


def cmd_fives_check(root=FIVES, output=None):
    result = check_fives(root)
    _write(Path(output or P.OUT / "fives_check.json"), result)
    return result


def cmd_fives_bench(device, root=FIVES):
    layout, records = resolve_fives(root), _load_records()
    resident = {k: _model(row, device) for k, row in records.items()}  # all 16 runs resident, as in fives-run
    models = [resident[("IN", "b12", r)] for r in range(3)]
    images = sorted(_files(layout["train"]["images"]), key=lambda p: _parsed(p)[0])[:5]
    timing = {"preprocess_s": [], "single_no_tta_s": [], "ensemble_flip4_s": [], "native_ensemble_flip4_s": [],
              "metrics_proxy_s": []}
    _gpu_reset(device)
    for path in images:
        rgb = cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        t = time.time(); pre, _, _, _ = preprocess_fives(rgb); timing["preprocess_s"].append(time.time() - t)
        for key, ms, image, tta in (("single_no_tta_s", models[:1], pre, "none"),
                                    ("ensemble_flip4_s", models, pre, "flip4"),
                                    ("native_ensemble_flip4_s", models, P.CLAHE.apply(rgb[:, :, 1]), "flip4")):
            _gpu_sync(device); t = time.time(); prob = P.predict(ms, image, device, tta); _gpu_sync(device)
            timing[key].append(time.time() - t)
        # label-free proxy for per-model scoring cost: the prediction's own mask stands in for ground truth
        prob = resize_probability(prob, rgb.shape[:2]); fov = fov_mask(rgb); idx = np.flatnonzero(fov.ravel())
        sample = np.random.default_rng(0).choice(idx, min(P.AUC_PIXELS, idx.size), replace=False)
        t = time.time(); _fives_metrics(prob, prob >= 0.5, fov, 0.5, sample, True); timing["metrics_proxy_s"].append(time.time() - t)
    means = {k: float(np.mean(v)) for k, v in timing.items()}
    hours = {"contrasts_16x100": means["single_no_tta_s"] * 1600 / 3600,
             "deliverable_3model_flip4x200": means["ensemble_flip4_s"] * 200 / 3600,
             "diagnostic_3model_flip4x100": means["native_ensemble_flip4_s"] * 100 / 3600,
             "cpu_metrics_1900_evaluations": means["metrics_proxy_s"] * 1900 / 3600,
             "cpu_preprocess_300": means["preprocess_s"] * 300 / 3600}
    _write(P.OUT / "fives_bench.json", {"images": [p.name for p in images], "timings": timing, "means_s": means,
                                        "hours_estimate": {**hours, "total_wall": sum(hours.values())},
                                        "peak_gpu_memory_GB": _gpu_peak(device)})


def read_fives_label(path):
    """The sole FIVES ground-truth read; call only from fives-run."""
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise SystemExit(f"cannot read FIVES label: {path}")
    return (image > 127) if image.ndim == 2 else np.any(image[:, :, :3] > 127, axis=2)  # ignore any alpha channel


def _cldice(prob, gt, fov, threshold):
    from skimage.morphology import skeletonize
    pred = prob >= threshold
    ps, gs = skeletonize(pred & fov), skeletonize(gt & fov)
    precision = (ps & gt).sum() / max(ps.sum(), 1)
    sensitivity = (gs & pred).sum() / max(gs.sum(), 1)
    return float(2 * precision * sensitivity / max(precision + sensitivity, 1e-8))


def _fives_metrics(prob, gt, fov, threshold, sample, full_auc=False):
    from sklearn.metrics import average_precision_score, roc_auc_score
    y, score = gt.ravel()[sample], prob.ravel()[sample]
    out = {"dice": P.dice(prob >= threshold, gt, fov), "dice_t05": P.dice(prob >= 0.5, gt, fov),
           "auc": float(roc_auc_score(y, score)), "ap": float(average_precision_score(y, score)),
           "cldice": _cldice(prob, gt, fov, threshold), "threshold": float(threshold), **P.grid_counts(prob, gt, fov)}
    if full_auc:
        out["auc_full"] = float(roc_auc_score(gt[fov], prob[fov]))
    return out


def cmd_fives_run(device, approved=False, root=FIVES):
    if not approved:
        raise SystemExit("fives-run requires separate owner approval (--owner-approved)")
    check_path, deliver_path = P.OUT / "fives_check.json", P.OUT / "deliverable_hrf.json"
    if not check_path.exists() or json.loads(check_path.read_text()).get("status") != "PASS" or not deliver_path.exists():
        raise SystemExit("fives-run requires a PASS fives_check.json and deliverable_hrf.json")
    layout, records = resolve_fives(root), _load_records()
    deliver = json.loads(deliver_path.read_text()); chosen = deliver["arm_selection"]["chosen"]
    singles = [(f"{a}_{b}_r{r}", records[(a, b, r)], _model(records[(a, b, r)], device))
               for b, n in (("w16", 5), ("b12", 3)) for a in ("IN", "SOL") for r in range(n)]
    by_name = {name: model for name, _, model in singles}
    dmodels = [by_name[f"{chosen}_b12_r{r}"] for r in range(3)]  # the deliverable's members are C2 runs already loaded
    test = _files(layout["test"]["images"]); subset = {p.name for p in select_subset(test)}
    labels = {_parsed(p): p for p in _files(layout["test"]["labels"])}
    FIVES_OUT.mkdir(parents=True, exist_ok=True)
    for path in sorted(test, key=lambda p: (_parsed(p)[0], _parsed(p)[1])):
        index, letter = _parsed(path); output = FIVES_OUT / f"{path.stem}.json"
        if output.exists():
            continue
        rgb = cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        pre, fov, d, scale = preprocess_fives(rgb); gt = read_fives_label(labels[(index, letter)])
        if gt.shape != fov.shape or not 0.001 <= gt[fov].mean() <= 0.5:  # label-format guard, not a performance check (FIVES_SPEC §9)
            raise SystemExit(f"{path.name}: label shape {gt.shape} or vessel fraction {gt[fov].mean():.3f} implausible")
        fov_idx = np.flatnonzero(fov.ravel())
        sample = np.random.default_rng([50000, index, LETTERS.index(letter)]).choice(
            fov_idx, min(P.AUC_PIXELS, fov_idx.size), replace=False)
        models = {}
        if path.name in subset:
            for name, row, model in singles:
                prob = resize_probability(P.predict([model], pre, device, "none"), gt.shape)
                models[name] = _fives_metrics(prob, gt, fov, row["threshold"], sample)
        prob = resize_probability(P.predict(dmodels, pre, device, "flip4"), gt.shape)
        models["deliverable"] = _fives_metrics(prob, gt, fov, deliver["threshold"], sample, True)
        if path.name in subset:
            native = P.CLAHE.apply(rgb[:, :, 1])
            prob = resize_probability(P.predict(dmodels, native, device, "flip4"), gt.shape)
            models["diagnostic_native"] = {**_fives_metrics(prob, gt, fov, deliver["threshold"], sample, True),
                                            "diagnostic": True}
        _write(output, {"stem": path.stem, "index": index, "category": letter, "D": d, "s": scale, "models": models})


def ap_decision(stats, n):
    """Apply the pre-registered external AP confirmation rule."""
    lows = [stats["ci95_crossed_bootstrap"][0], stats["ci95_replicate_t"][0]]
    return "CONFIRMED" if stats["delta_mean"] > 0 and min(lows) > 0 and stats["reps_positive"] >= int(np.ceil(0.8 * n)) else "NOT CONFIRMED"


def dice_decision(stats, budget):
    """FIVES_SPEC §8 (A3): confirmatory Dice replication of the HRF verdicts — w16 harm, b12 non-inferiority (1 pp)."""
    lows = [stats["ci95_crossed_bootstrap"][0], stats["ci95_replicate_t"][0]]
    highs = [stats["ci95_crossed_bootstrap"][1], stats["ci95_replicate_t"][1]]
    if budget == "w16":
        return "HARM REPLICATED" if max(highs) < 0 else "NOT REPLICATED"
    return "NON-INFERIOR" if min(lows) > -0.01 else "NOT SHOWN"


def ni_p_one_sided(per_rep, margin=0.01):
    """Replicate-t p-value for H0: delta <= -margin."""
    from scipy import stats as scipy_stats
    return float(scipy_stats.ttest_1samp(np.asarray(per_rep, float) + margin, 0, alternative="greater").pvalue)


def holm_adjust(pvalues):
    """Return monotone Holm-adjusted p-values keyed like the input."""
    ordered, out, running = sorted(pvalues.items(), key=lambda x: x[1]), {}, 0.0
    for i, (key, pvalue) in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - i) * pvalue))
        out[key] = running
    return out


def _bootstrap(values, rng):
    values = np.asarray(values, float)
    means = values[rng.integers(values.size, size=(10000, values.size))].mean(axis=1)
    return {"mean": float(values.mean()), "ci95_image_bootstrap": [float(x) for x in np.percentile(means, [2.5, 97.5])]}


def cmd_fives_analyze():
    from scipy import stats as scipy_stats
    records = _load_records(); layout = resolve_fives(FIVES); test = _files(layout["test"]["images"])
    subset = {Path(p).stem for p in select_subset(test)}; rows = {}
    missing = []
    for path in test:
        output = FIVES_OUT / f"{path.stem}.json"
        if not output.exists():
            missing.append(path.stem); continue
        rows[path.stem] = json.loads(output.read_text())
    expected_single = [f"{a}_{b}_r{r}" for b, n in (("w16", 5), ("b12", 3)) for a in ("IN", "SOL") for r in range(n)]
    for stem, row in rows.items():
        expected = ["deliverable"] + (expected_single + ["diagnostic_native"] if stem in subset else [])
        missing.extend(f"{stem}:{name}" for name in expected if name not in row.get("models", {}))
    if missing:
        _write(P.OUT / "fives_summary.json", {"status": "INCOMPLETE", "missing": missing})
        return
    contrasts, pvalues = {}, {}
    for budget, nrep in (("w16", 5), ("b12", 3)):
        result = {"reps": list(range(nrep))}
        paired_rng = np.random.default_rng(list(f"fives-{budget}".encode()))
        for metric in ("ap", "dice", "dice_t05"):
            delta = np.array([[rows[s]["models"][f"SOL_{budget}_r{r}"][metric] -
                               rows[s]["models"][f"IN_{budget}_r{r}"][metric] for s in sorted(subset)]
                              for r in range(nrep)])
            paired = P.paired_stats(delta, paired_rng)
            paired["p_ttest_replicates"] = float(scipy_stats.ttest_1samp(delta.mean(axis=1), 0).pvalue)
            if metric == "ap":
                paired["decision"] = ap_decision(paired, nrep); pvalues[f"ap_{budget}"] = paired["p_ttest_replicates"]
            elif metric == "dice":  # A3: confirmatory; p for Holm is two-sided (harm) or one-sided NI (b12)
                paired["decision"] = dice_decision(paired, budget)
                if budget == "b12":
                    paired["p_ni_one_sided"] = ni_p_one_sided(delta.mean(axis=1))
                pvalues[f"dice_{budget}"] = paired["p_ni_one_sided"] if budget == "b12" else paired["p_ttest_replicates"]
            else:
                paired["label"] = "exploratory"
            result[metric] = paired
        contrasts[budget] = result
    adjusted = holm_adjust(pvalues)  # one family of four confirmatory claims (FIVES_SPEC §8)
    passing = {"CONFIRMED", "HARM REPLICATED", "NON-INFERIOR"}
    for key, p_holm in adjusted.items():
        metric, budget = key.split("_")
        claim = contrasts[budget][metric]
        claim["p_holm"], claim["confirmed_familywise"] = p_holm, claim["decision"] in passing and p_holm <= 0.05
    rng = np.random.default_rng([60000])
    def block(model):
        groups = {"overall": [s for s, row in rows.items() if model in row["models"]]}
        groups.update({letter: [s for s, row in rows.items() if row["category"] == letter and model in row["models"]]
                       for letter in LETTERS})
        return {group: {metric: _bootstrap([rows[s]["models"][model][metric] for s in stems], rng)
                        for metric in ("dice", "auc_full", "ap", "cldice")} for group, stems in groups.items() if stems}
    _write(P.OUT / "fives_summary.json", {"status": "COMPLETE", "contrasts": contrasts,
          "holm_confirmatory": {"family": sorted(pvalues), "p_raw": pvalues, "p_holm": adjusted, "alpha": 0.05}, "ac4": block("deliverable"),
          "diagnostic_native": {"label": "DIAGNOSTIC ONLY", "results": block("diagnostic_native")}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmd", choices=("deliverable", "fives-check", "fives-bench", "fives-run", "fives-analyze"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--owner-approved", action="store_true")
    args = parser.parse_args()
    if args.cmd == "deliverable": return cmd_deliverable(torch.device(args.device))
    if args.cmd == "fives-check": return cmd_fives_check()
    if args.cmd == "fives-bench": return cmd_fives_bench(torch.device(args.device))
    if args.cmd == "fives-run": return cmd_fives_run(torch.device(args.device), args.owner_approved)
    return cmd_fives_analyze()


if __name__ == "__main__":
    main()
