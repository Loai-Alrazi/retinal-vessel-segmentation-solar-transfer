"""
Capstone pilot: does solar-filament pretraining help retinal vessel segmentation? (HRF, native resolution)

Arms differ ONLY in encoder initialisation; decoder + head are built from the same dec_seed in every arm:
  IN    ImageNet DenseNet121 encoder (conv0 channel-mean, local cache), random decoder
  SOL   encoder of the E01 solar fold-r checkpoint, the same random decoder (primary contrast: SOL vs IN)
  SOLF  full solar checkpoint, encoder AND decoder (secondary "maximum reuse" arm; decoder not matched by design)
Replicate r: dec_seed 10000+r, data_seed 20000+r (crop plan + augmentation), subset_seed 30000+r (training images),
solar source = fold r. Arms of one replicate share all three seeds (paired); replicates are independent.
Split (LWNet get_public_data.py): pool = 01-04 x {dr,g,h} (12), val = 05 x 3 (threshold + curves only),
test = 06-15 x 3 (30, scored once after training; no epoch selection).
Budgets: 1 / 12 = whole pool images; w16 = one 1/16-image labelled window (C1). Pre-registration of C1/C2:
reports/research/capstone_pilot/C1_C2_SPEC.md. Stage 1 = budget 1 records (threshold grid THRESHOLDS_S1).

usage: pilot_hrf.py bench | run --budget {1,12,w16} --reps R [--arms IN SOL] | zeroshot | analyze
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.inference.predictor import predict_full_disk_variants  # noqa: E402
from src.models.losses import FilamentComboLoss  # noqa: E402
from src.models.segmenter import build_segmentation_model, load_local_pretrained_weights  # noqa: E402

HRF = ROOT / "data/external/hrf"
OUT = ROOT / "reports/research/capstone_pilot"
WEIGHTS = ROOT / "data/interim/capstone_pilot/weights"
CATS = ("dr", "g", "h")
CROP, BATCH, LR, WD = 512, 8, 3e-4, 1e-4
UPDATES = {1: 800, 12: 1600, "w16": 800}
THRESHOLDS_S1 = np.round(np.arange(0.20, 0.91, 0.05), 2)  # Stage 1 grid (records only; not used by new runs)
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.025), 3)  # C1/C2 grid: 0.05..0.95, 37 values
WINDOW_FOV_MIN = 0.90
AUC_PIXELS = 400_000
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
SCRIPT_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]  # once, so mid-batch edits cannot leak in


def names(nums):
    return [f"{n:02d}_{c}" for n in nums for c in CATS]


POOL, VAL, TEST = names(range(1, 5)), names([5]), names(range(6, 16))
_IMG = {p.stem: p for p in (HRF / "images").iterdir()} if (HRF / "images").exists() else {}


def load(stem):
    """Green channel -> CLAHE (uint8), binary GT, boolean FOV, all at native resolution."""
    bgr = cv2.imread(str(_IMG[stem]), cv2.IMREAD_COLOR)
    pre = CLAHE.apply(bgr[:, :, 1])
    gt = (cv2.imread(str(HRF / "manual" / f"{stem}.tif"), cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8)
    fov = cv2.imread(str(HRF / "fov" / f"{stem}_mask.tif"), cv2.IMREAD_GRAYSCALE) > 0
    assert pre.shape == gt.shape == fov.shape, stem
    return pre, gt, fov


def training_stems(budget, rep):
    idx = np.sort(np.random.default_rng([30_000 + rep]).choice(len(POOL), size=budget, replace=False))
    return [POOL[i] for i in idx]


def tag(budget):
    return budget if isinstance(budget, str) else f"b{budget}"


def training_data(budget, rep):
    """-> (stems, [(pre, gt, fov)], window [y, x, h, w] or None). w16: one image per replicate, drawn without
    replacement by a fixed permutation of the pool, and a seeded 1/16-area window with >= 90% FOV."""
    if budget != "w16":
        stems = training_stems(budget, rep)
        return stems, [load(s) for s in stems], None
    stem = POOL[int(np.random.default_rng([31_000]).permutation(len(POOL))[rep])]
    pre, gt, fov = load(stem)  # CLAHE on the full image: unlabelled pixels are free, only labels are budgeted
    h, w = pre.shape[0] // 4, pre.shape[1] // 4
    rng = np.random.default_rng([30_000 + rep])
    for _ in range(10_000):
        y, x = int(rng.integers(0, pre.shape[0] - h + 1)), int(rng.integers(0, pre.shape[1] - w + 1))
        if fov[y:y + h, x:x + w].mean() >= WINDOW_FOV_MIN:
            return [stem], [(pre[y:y + h, x:x + w], gt[y:y + h, x:x + w], fov[y:y + h, x:x + w])], [y, x, h, w]
    raise SystemExit(f"no window with >= {WINDOW_FOV_MIN} FOV in {stem}")


# ---------------------------------------------------------------- model
def solar_state(rep):
    ck = torch.load(ROOT / f"models/best_model_densenet_fold{rep}.pth", map_location="cpu", weights_only=True)
    return ck["model_state_dict"]


def build(arm, rep, device):
    torch.manual_seed(10_000 + rep)  # identical construction order => identical decoder/head init in every arm
    model = build_segmentation_model("Unet", "densenet121", None, 1, 1)
    if arm == "IN":
        if not load_local_pretrained_weights(model.encoder, "densenet121", 1):
            raise SystemExit("ImageNet DenseNet121 cache missing: refusing to train a random encoder as 'IN'")
    elif arm == "SOL":
        sd = solar_state(rep)
        model.encoder.load_state_dict({k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")},
                                      strict=True)
    elif arm == "SOLF":
        model.load_state_dict(solar_state(rep), strict=True)
    else:
        raise ValueError(arm)
    return model.to(device)


def part_hash(model, encoder):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        if k.startswith("encoder.") == encoder:
            h.update(k.encode())
            h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- data stream (identical across arms of a replicate)
def crop_plan(train, n_updates, rep):
    rng = np.random.default_rng([20_000 + rep])
    plan = []
    for _ in range(n_updates * BATCH):
        while True:
            i = int(rng.integers(len(train)))
            h, w = train[i][0].shape
            y, x = int(rng.integers(0, h - CROP + 1)), int(rng.integers(0, w - CROP + 1))
            if train[i][2][y:y + CROP, x:x + CROP].mean() >= 0.5:
                break
        plan.append((i, y, x, int(rng.integers(4)), int(rng.integers(2)),
                     float(rng.uniform(0.9, 1.1)), float(rng.uniform(-10, 10))))
    return plan


def make_batch(train, plan, step):
    xs, ys = [], []
    for i, y, x, k, flip, a, b in plan[step * BATCH:(step + 1) * BATCH]:
        im = np.clip(train[i][0][y:y + CROP, x:x + CROP].astype(np.float32) * a + b, 0, 255)
        m = train[i][1][y:y + CROP, x:x + CROP].astype(np.float32)
        im, m = np.rot90(im, k), np.rot90(m, k)
        if flip:
            im, m = im[:, ::-1], m[:, ::-1]
        xs.append((im / 255.0 - 0.5) / 0.5)  # same normalisation as src/inference/predictor.py
        ys.append(m)
    return (torch.from_numpy(np.ascontiguousarray(np.stack(xs)[:, None])),
            torch.from_numpy(np.ascontiguousarray(np.stack(ys)[:, None])))


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def predict(models, pre, device, tta="none"):
    for m in models:
        m.eval()
    return predict_full_disk_variants(models, pre, device, variants=(tta,), batch_size=16)[tta]


def dice(pred, gt, fov):
    p, g = pred[fov], gt[fov].astype(bool)
    return float(2 * (p & g).sum() / max(p.sum() + g.sum(), 1))


def grid_counts(prob, gt, fov):
    """TP/FP/FN inside the FOV for pred = prob >= t at every grid t, compared in float32 exactly as test_metrics does."""
    t = THRESHOLDS.astype(np.float32)
    p, g = prob[fov].astype(np.float32, copy=False), gt[fov].astype(bool)
    k = np.searchsorted(t, p, side="right")  # k = #{t <= p}, so p >= t[j] iff k > j

    def ge(m):
        return np.bincount(k[m], minlength=len(t) + 1)[::-1].cumsum()[::-1][1:]

    tp, fp = ge(g), ge(~g)
    return {"tp": tp.tolist(), "fp": fp.tolist(), "fn": (int(g.sum()) - tp).tolist()}


def grid_dice(c):
    tp, fp, fn = (np.asarray(c[k], dtype=np.float64) for k in ("tp", "fp", "fn"))
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1)


def choose_threshold(counts):
    """First argmax of mean Dice over the given images' grid counts."""
    scores = np.mean([grid_dice(c) for c in counts], axis=0)
    k = int(np.argmax(scores))
    return float(THRESHOLDS[k]), float(scores[k])


def test_metrics(prob, gt, fov, stem, thr):
    from skimage.morphology import skeletonize
    from sklearn.metrics import average_precision_score, roc_auc_score
    pred = prob >= thr
    idx = np.flatnonzero(fov.ravel())
    # same pixel subsample for a given test image in every run
    sub = np.random.default_rng([int(stem[:2]), CATS.index(stem[3:])]).choice(idx, size=min(AUC_PIXELS, idx.size), replace=False)
    y, s = gt.ravel()[sub], prob.ravel()[sub]
    ps, gs = skeletonize(pred & fov), skeletonize(gt.astype(bool) & fov)
    tprec = (ps & gt.astype(bool)).sum() / max(ps.sum(), 1)
    tsens = (gs & pred).sum() / max(gs.sum(), 1)
    return {"stem": stem, "dice": dice(pred, gt, fov), "auc": float(roc_auc_score(y, s)),
            "ap": float(average_precision_score(y, s)), "cldice": float(2 * tprec * tsens / max(tprec + tsens, 1e-8))}


# ---------------------------------------------------------------- one run
def run_one(arm, budget, rep, device, val, test, tta):
    name = f"{arm}_{tag(budget)}_r{rep}"
    path = OUT / "runs" / f"{name}.json"
    if path.exists():
        print(f"[skip] {name}")
        return
    stems, train, window = training_data(budget, rep)
    model = build(arm, rep, device)
    rec = {"name": name, "arm": arm, "budget": budget, "rep": rep, "train_stems": stems, "window": window,
           "train_label_px": int(sum(d[2].sum() for d in train)), "val_stems": VAL,
           "val_label_px": int(sum(d[2].sum() for d in val)), "updates": UPDATES[budget],
           "decoder_hash_init": part_hash(model, False), "encoder_hash_init": part_hash(model, True),
           "seeds": {"dec": 10_000 + rep, "data": 20_000 + rep, "subset": 30_000 + rep,
                     **({"image_perm": 31_000} if budget == "w16" else {})},
           "solar_source": f"best_model_densenet_fold{rep}.pth" if arm != "IN" else None, "tta": tta,
           "lr": LR, "wd": WD, "batch": BATCH, "crop": CROP, "loss": "BCE + soft Dice (1:1)",
           "thresholds": THRESHOLDS.tolist()}
    n_upd = UPDATES[budget]
    plan = crop_plan(train, n_upd, rep)
    rec["plan_hash"] = hashlib.sha256(json.dumps(plan[:64]).encode()).hexdigest()[:16]
    rec["plan_hash_full"] = hashlib.sha256(json.dumps(plan).encode()).hexdigest()[:16]
    rec["script_sha"] = SCRIPT_SHA
    crit = FilamentComboLoss(1.0, 1.0, 0.0)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    warm = max(1, int(0.05 * n_upd))
    floor = 1e-6 / LR
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              floor + (1 - floor) * 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, n_upd - warm))))
    scaler = torch.amp.GradScaler("cuda")
    curve_at = {int(n_upd * q) for q in (0.25, 0.5, 0.75)}
    curve, losses, nonfinite = [], [], 0
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model.train()
    for s in range(n_upd):
        x, y = make_batch(train, plan, s)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda"):
            loss = crit(model(x), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if (s + 1) % 50 == 0 or s == 0:
            lv = float(loss.detach())
            nonfinite += int(not np.isfinite(lv))
            losses.append([s + 1, round(lv, 4)])
        if s + 1 in curve_at:
            vp = [predict([model], d[0], device) for d in val]
            curve.append({"update": s + 1, "val_dice_t0.5": float(np.mean([dice(p >= 0.5, d[1], d[2]) for p, d in zip(vp, val)])),
                          "val_dice_best": choose_threshold([grid_counts(p, d[1], d[2]) for p, d in zip(vp, val)])[1]})
            model.train()
    rec["train_s"] = round(time.time() - t0, 1)
    rec["s_per_update"] = round(rec["train_s"] / n_upd, 4)
    rec["peak_alloc_GB"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    rec["losses"], rec["nonfinite_logged"] = losses, nonfinite
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    wpath = WEIGHTS / f"{name}.pth"
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, wpath)
    rec["weights"] = {"path": wpath.relative_to(ROOT).as_posix(), "sha256": hashlib.sha256(wpath.read_bytes()).hexdigest()}
    t1 = time.time()
    vp = [predict([model], d[0], device, tta) for d in val]
    rec["val_counts"] = [{"stem": st, **grid_counts(p, d[1], d[2])} for st, p, d in zip(VAL, vp, val)]
    thr, vbest = choose_threshold(rec["val_counts"])
    k = int(np.argmin(np.abs(THRESHOLDS - thr)))
    curve.append({"update": n_upd, "val_dice_t0.5": float(np.mean([dice(p >= 0.5, d[1], d[2]) for p, d in zip(vp, val)])),
                  "val_dice_best": vbest})
    rec["curve"], rec["threshold"] = curve, thr
    rec["test"], rec["test_counts"] = [], []
    for st, d in zip(TEST, test):
        p = predict([model], d[0], device, tta)
        c, m = grid_counts(p, d[1], d[2]), test_metrics(p, d[1], d[2], st, thr)
        if m["dice"] != grid_dice(c)[k]:  # the counts must reproduce the scored Dice exactly
            raise SystemExit(f"{name} {st}: grid Dice {grid_dice(c)[k]} != scored Dice {m['dice']}")
        rec["test"].append(m)
        rec["test_counts"].append({"stem": st, **c})
    rec["eval_s"] = round(time.time() - t1, 1)
    rec["test_mean"] = {k: float(np.mean([r[k] for r in rec["test"]])) for k in ("dice", "auc", "ap", "cldice")}
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=1))
    print(f"[done] {name}: test dice {rec['test_mean']['dice']:.4f} auc {rec['test_mean']['auc']:.4f} "
          f"thr {thr} train {rec['train_s']}s eval {rec['eval_s']}s")


# ---------------------------------------------------------------- subcommands
def cmd_bench(device):
    val = [load(s) for s in VAL[:1]]
    train = [load(s) for s in POOL[:1]]
    out = {}
    t = time.time()
    plan = crop_plan(train, 200, 0)
    out["plan_s_per_update"] = round((time.time() - t) / 200, 5)
    t = time.time()
    for s in range(20):
        make_batch(train, plan, s)
    out["batch_build_s"] = round((time.time() - t) / 20, 4)
    for arm in ("IN", "SOL"):
        model = build(arm, 0, device)
        crit, opt = FilamentComboLoss(1.0, 1.0, 0.0), torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
        scaler = torch.amp.GradScaler("cuda")
        torch.cuda.reset_peak_memory_stats()
        model.train()
        for s in range(45):
            if s == 5:
                torch.cuda.synchronize()
                t = time.time()
            x, y = make_batch(train, plan, s)
            with torch.amp.autocast("cuda"):
                loss = crit(model(x.to(device)), y.to(device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        torch.cuda.synchronize()
        out[f"{arm}_s_per_update"] = round((time.time() - t) / 40, 4)
        out[f"{arm}_peak_alloc_GB"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        out[f"{arm}_decoder_hash"] = part_hash(build(arm, 0, "cpu"), False)
    for tta in ("none", "flip4"):
        torch.cuda.synchronize()
        t = time.time()
        p = predict([model], val[0][0], device, tta)
        torch.cuda.synchronize()
        out[f"infer_{tta}_s_per_image"] = round(time.time() - t, 2)
    t = time.time()
    test_metrics(p, val[0][1], val[0][2], VAL[0], 0.5)
    out["metrics_s_per_image"] = round(time.time() - t, 2)
    out["gt_values"] = [int(v) for v in np.unique(cv2.imread(str(HRF / "manual" / f"{VAL[0]}.tif"), cv2.IMREAD_GRAYSCALE))]
    print(json.dumps(out, indent=1))


def cmd_zeroshot(device, tta):
    path = OUT / "zeroshot.json"
    val, test = [load(s) for s in VAL], [load(s) for s in TEST]
    res = {}
    models = []
    for f in range(5):
        m = build_segmentation_model("Unet", "densenet121", None, 1, 1)
        m.load_state_dict(solar_state(f), strict=True)
        models.append(m.to(device))
    thr, vbest = choose_threshold([grid_counts(predict(models, d[0], device, tta), d[1], d[2]) for d in val])
    rows = [test_metrics(predict(models, d[0], device, tta), d[1], d[2], st, thr) for st, d in zip(TEST, test)]
    res["solar_ensemble_zero_shot"] = {"threshold": thr, "val_dice": vbest,
                                       **{k: float(np.mean([r[k] for r in rows])) for k in ("dice", "auc", "ap", "cldice")}}
    from skimage.filters import frangi

    def fr(d):
        r = frangi(d[0].astype(np.float32) / 255.0, sigmas=(1, 2, 3, 4, 6, 8), black_ridges=True)
        r[~d[2]] = 0
        return np.clip(r / max(np.percentile(r[d[2]], 99.5), 1e-12), 0, 1).astype(np.float32)

    thr, vbest = choose_threshold([grid_counts(fr(d), d[1], d[2]) for d in val])
    rows = [test_metrics(fr(d), d[1], d[2], st, thr) for st, d in zip(TEST, test)]
    res["frangi_baseline"] = {"threshold": thr, "val_dice": vbest,
                              **{k: float(np.mean([r[k] for r in rows])) for k in ("dice", "auc", "ap", "cldice")}}
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


PAIR_FIELDS = ("budget", "rep", "updates", "lr", "wd", "batch", "crop", "loss", "tta", "train_stems", "seeds", "plan_hash")
EXPECTED_REPS = {1: [0, 1, 2, 3, 4], 12: [0, 1, 2]}


def paired_stats(d, rng):
    """d: replicates x test images of paired deltas -> mean, crossed-bootstrap and replicate-t CI95, sign count."""
    from scipy import stats
    per_rep, (n, m) = d.mean(axis=1), d.shape
    boots = [d[np.ix_(rng.integers(n, size=n), rng.integers(m, size=m))].mean() for _ in range(10_000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    tci = None
    if n > 1:
        half = stats.t.ppf(0.975, n - 1) * per_rep.std(ddof=1) / np.sqrt(n)
        tci = [float(per_rep.mean() - half), float(per_rep.mean() + half)]
    return {"delta_mean": float(per_rep.mean()), "per_rep": [round(float(v), 4) for v in per_rep],
            "rep_sd": float(per_rep.std(ddof=1)) if n > 1 else None,
            "ci95_crossed_bootstrap": [float(lo), float(hi)], "ci95_replicate_t": tci,
            "reps_positive": int((per_rep > 0).sum())}


def load_runs():
    runs = {}
    for p in sorted((OUT / "runs").glob("*.json")):
        r = json.loads(p.read_text())
        runs[(r["arm"], tag(r["budget"]), r["rep"])] = r
    return runs


def cmd_analyze():
    all_runs = load_runs()
    analyze_stage1({(a, 1, r): v for (a, t, r), v in all_runs.items() if t == "b1"})  # Stage 1 output stays frozen
    analyze_capstone(all_runs)


def analyze_stage1(runs):
    rng = np.random.default_rng(0)
    summary = {"runs": len(runs), "contrasts": {},
               "rule": "SUPPORTED iff mean dDice >= +0.01 and crossed-bootstrap CI95 low > 0 and replicate t-CI95 low > 0 "
                       "and >= 4/5 replicates positive, on the complete replicate set (fixed before any result was seen)"}
    for budget in sorted({k[1] for k in runs}):
        for arm in ("SOL", "SOLF"):
            reps = sorted(r for (a, b, r) in runs if a == arm and b == budget and ("IN", budget, r) in runs)
            if not reps:
                continue
            complete = reps == EXPECTED_REPS.get(budget)
            for r in reps:  # reject any pairing whose recorded configuration or test list differs
                x, y = runs[(arm, budget, r)], runs[("IN", budget, r)]
                diff = [f for f in PAIR_FIELDS + ("plan_hash_full", "script_sha") if x.get(f) != y.get(f)]
                if arm == "SOL" and x["decoder_hash_init"] != y["decoder_hash_init"]:
                    diff.append("decoder_hash_init")
                if [t["stem"] for t in x["test"]] != TEST or [t["stem"] for t in y["test"]] != TEST:
                    diff.append("test_stems")
                if diff:
                    raise SystemExit(f"{arm} vs IN, budget {budget}, rep {r}: mismatched {diff}")
            out = {"reps": reps, "complete": complete}
            for metric in ("dice", "auc", "ap", "cldice"):
                d = np.array([[a[metric] - b[metric] for a, b in zip(runs[(arm, budget, r)]["test"], runs[("IN", budget, r)]["test"])]
                              for r in reps])  # replicates x images; the same 30 images in every replicate (crossed)
                out[metric] = {**paired_stats(d, rng),
                               "IN_mean": float(np.mean([runs[("IN", budget, r)]["test_mean"][metric] for r in reps])),
                               f"{arm}_mean": float(np.mean([runs[(arm, budget, r)]["test_mean"][metric] for r in reps]))}
            dd = out["dice"]
            if budget == 1:
                if not complete:
                    dd["decision"] = "INCOMPLETE (no decision)"
                elif (dd["delta_mean"] >= 0.01 and dd["ci95_crossed_bootstrap"][0] > 0 and dd["ci95_replicate_t"][0] > 0
                      and dd["reps_positive"] >= 4):
                    dd["decision"] = "SUPPORTED"
                elif dd["ci95_crossed_bootstrap"][1] < 0 and dd["ci95_replicate_t"][1] < 0:
                    dd["decision"] = "HARMFUL"
                else:
                    dd["decision"] = "NOT SUPPORTED"
            out["curves"] = {a: [runs[(a, budget, r)]["curve"] for r in reps] for a in ("IN", arm)}
            summary["contrasts"][f"{arm}_vs_IN_b{budget}"] = out
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: {m: (v[m] if m in v else None) for m in ("reps", "dice", "auc", "cldice")}
                      for k, v in summary["contrasts"].items()}, indent=1))


# ---------------------------------------------------------------- C1/C2 analysis (rules: C1_C2_SPEC.md section 6)
CAP_REPS = {"w16": [0, 1, 2, 3, 4], "b12": [0, 1, 2]}
CAP_PAIR = PAIR_FIELDS + ("plan_hash_full", "script_sha", "window", "train_label_px", "val_stems", "val_label_px",
                          "thresholds")
CAP_METRICS = ("dice", "ap", "dice_t05", "auc", "cldice", "diagnostic_oracle_dice")
SOLAR_SHA = ("6c1fe730e84ec19c737ee537d3c524382460192e2e0f3a5b8f415d4308ea89cd",
             "a9e73f79bdb9fc86978d3bee675a405361ea923a22fa3a3f81aad68ec4447593",
             "2882b52b82e6cbc88ff14d914635d126f1642b804fb7cee64ef22f3dc5f70360",
             "91ac4608272d4c766c5c7b31ba88dd093ecd85e381b320f17a473158ddcccb1e",
             "c2b55344d612e108c38d714a20c0ed79a7c732ffd67f8580739af3e69abca3e0")


def per_image(rec):
    """Per test image: scored metrics, label-free Dice at t = 0.5, and the DIAGNOSTIC oracle-threshold Dice
    (the run's threshold maximising mean test Dice; never used in a rule)."""
    grid = np.asarray(rec["thresholds"])
    dg = np.array([grid_dice(c) for c in rec["test_counts"]])  # images x thresholds
    i05, k_or = int(np.argmin(np.abs(grid - 0.5))), int(np.argmax(dg.mean(axis=0)))
    return [{**{m: t[m] for m in ("dice", "ap", "auc", "cldice")}, "dice_t05": float(g[i05]),
             "diagnostic_oracle_dice": float(g[k_or])} for t, g in zip(rec["test"], dg)], float(grid[k_or])


def verdict(s, n, minimum):
    lows = (s["ci95_crossed_bootstrap"][0], s["ci95_replicate_t"][0])
    highs = (s["ci95_crossed_bootstrap"][1], s["ci95_replicate_t"][1])
    if s["delta_mean"] >= minimum and min(lows) > 0 and s["reps_positive"] >= int(np.ceil(0.8 * n)):
        return "SUPPORTED"
    return "HARMFUL" if max(highs) < 0 else "NOT SUPPORTED"


def analyze_capstone(runs):
    from scipy import stats
    out = {"spec": "reports/research/capstone_pilot/C1_C2_SPEC.md", "contrasts": {}, "integrity": {}}
    pvals = {}
    for t in ("w16", "b1", "b12"):
        reps = sorted(r for (a, tt, r) in runs if a == "SOL" and tt == t and ("IN", tt, r) in runs)
        if t == "b1":  # Stage 1 enters only the Holm family (its own rule and output are in summary.json)
            if reps == [0, 1, 2, 3, 4]:
                pvals[t] = float(stats.ttest_1samp([np.mean([x["dice"] - y["dice"] for x, y in zip(
                    runs[("SOL", t, r)]["test"], runs[("IN", t, r)]["test"])]) for r in reps], 0).pvalue)
            continue
        if not reps:
            continue
        for r in reps:  # reject any pairing whose recorded configuration, init or image lists differ
            x, y = runs[("SOL", t, r)], runs[("IN", t, r)]
            diff = [f for f in CAP_PAIR if x.get(f) != y.get(f)]
            if x["decoder_hash_init"] != y["decoder_hash_init"]:
                diff.append("decoder_hash_init")
            for z in (x, y):
                if ([c["stem"] for c in z["test"]] != TEST or [c["stem"] for c in z["test_counts"]] != TEST
                        or [c["stem"] for c in z["val_counts"]] != VAL):
                    diff.append(f"stems:{z['name']}")
            if diff:
                raise SystemExit(f"SOL vs IN, {t}, rep {r}: mismatched {diff}")
        shared = ("script_sha", "tta", "updates", "lr", "wd", "batch", "crop", "loss", "thresholds", "val_stems")
        mixed = [f for f in shared if len({json.dumps(runs[("IN", t, r)].get(f)) for r in reps}) > 1]
        if mixed or runs[("IN", t, reps[0])]["tta"] != "none":  # one code version and config across all replicates
            raise SystemExit(f"{t}: replicates differ in {mixed} or tta != none")
        rows = {(a, r): per_image(runs[(a, t, r)]) for a in ("IN", "SOL") for r in reps}
        rng = np.random.default_rng(list(t.encode()))  # own bootstrap stream per contrast
        first = runs[("IN", t, reps[0])]
        res = {"reps": reps, "complete": reps == CAP_REPS[t],
               "train_stems": [runs[("IN", t, r)]["train_stems"] for r in reps],
               "window": [runs[("IN", t, r)]["window"] for r in reps],
               "train_label_px": [runs[("IN", t, r)]["train_label_px"] for r in reps],
               "val_label_px": first["val_label_px"],
               "val_thresholds": {a: [runs[(a, t, r)]["threshold"] for r in reps] for a in ("IN", "SOL")},
               "diagnostic_oracle_thresholds": {a: [rows[(a, r)][1] for r in reps] for a in ("IN", "SOL")},
               "SOL_encoder_hashes_distinct": len({runs[("SOL", t, r)]["encoder_hash_init"] for r in reps}) == len(reps)}
        for metric in CAP_METRICS:
            d = np.array([[a[metric] - b[metric] for a, b in zip(rows[("SOL", r)][0], rows[("IN", r)][0])] for r in reps])
            res[metric] = {**paired_stats(d, rng),
                           "IN_mean": float(np.mean([[v[metric] for v in rows[("IN", r)][0]] for r in reps])),
                           "SOL_mean": float(np.mean([[v[metric] for v in rows[("SOL", r)][0]] for r in reps]))}
            if metric == "dice" and len(reps) > 1:
                res[metric]["p_ttest_replicates"] = float(stats.ttest_1samp(d.mean(axis=1), 0).pvalue)
        dd, ap, n = res["dice"], res["ap"], len(reps)
        if not res["complete"]:
            dd["decision"] = ap["decision"] = "INCOMPLETE (no decision)"
        else:
            dd["decision"] = verdict(dd, n, 0.01)
            low = min(dd["ci95_crossed_bootstrap"][0], dd["ci95_replicate_t"][0])
            dd["non_inferiority_1pp"] = "NON-INFERIOR" if low > -0.01 else "NOT SHOWN"
            ap["decision"] = ("CONSISTENT" if verdict(ap, n, -np.inf) == "SUPPORTED" else "NOT CONSISTENT") + \
                " (test-informed on HRF; confirmatory only on FIVES)"
            pvals[t] = dd["p_ttest_replicates"]
        res["diagnostic_oracle_dice"]["note"] = "DIAGNOSTIC ONLY: oracle test threshold; not in any rule, AC or headline"
        out["contrasts"][f"SOL_vs_IN_{t}"] = res
    fam, holm, run_max = sorted(pvals.items(), key=lambda kv: kv[1]), {}, 0.0
    for i, (t, p) in enumerate(fam):
        run_max = max(run_max, min(1.0, (len(fam) - i) * p))
        holm[t] = run_max
    out["holm_dice_across_budgets"] = {"p_raw": pvals, "p_holm": holm, "alpha": 0.05,
                                       "note": "family = complete budgets; needed for any 'helps at some budget' claim"}
    out["integrity"]["IN_encoder_hash_constant"] = len({r["encoder_hash_init"] for (a, _, _), r in runs.items() if a == "IN"}) == 1
    out["integrity"]["weights_sha256_match"] = {
        r["name"]: (ROOT / r["weights"]["path"]).exists()
        and hashlib.sha256((ROOT / r["weights"]["path"]).read_bytes()).hexdigest() == r["weights"]["sha256"]
        for r in runs.values() if "weights" in r}
    out["integrity"]["solar_checkpoints_unchanged"] = all(
        hashlib.sha256((ROOT / f"models/best_model_densenet_fold{f}.pth").read_bytes()).hexdigest() == h
        for f, h in enumerate(SOLAR_SHA))
    (OUT / "capstone_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"integrity": {k: (v if not isinstance(v, dict) else all(v.values())) for k, v in out["integrity"].items()},
                      "holm": out["holm_dice_across_budgets"]["p_holm"],
                      **{k: {m: {f: v[m].get(f) for f in ("delta_mean", "ci95_crossed_bootstrap", "ci95_replicate_t",
                                                         "reps_positive", "decision", "non_inferiority_1pp")}
                             for m in ("dice", "ap", "dice_t05")} for k, v in out["contrasts"].items()}}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["bench", "run", "zeroshot", "analyze"])
    ap.add_argument("--budget", type=lambda s: int(s) if s.isdigit() else s, choices=list(UPDATES))
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--arms", nargs="+", default=["IN", "SOL"])
    ap.add_argument("--tta", default="none", choices=["none", "flip4"])
    a = ap.parse_args()
    if a.cmd == "run" and (a.budget is None or not 1 <= a.reps <= 5):
        ap.error("run needs --budget and 1 <= --reps <= 5 (one solar fold checkpoint per replicate)")
    if a.cmd == "run" and tag(a.budget) in CAP_REPS and (a.tta != "none" or not set(a.arms) <= {"IN", "SOL"}
                                                         or a.reps > len(CAP_REPS[tag(a.budget)])):
        ap.error(f"C1/C2 ({tag(a.budget)}) are pre-registered as IN/SOL, tta none, reps <= {len(CAP_REPS[tag(a.budget)])}")
    if a.cmd == "analyze":
        return cmd_analyze()
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if a.cmd == "bench":
        return cmd_bench(device)
    if a.cmd == "zeroshot":
        return cmd_zeroshot(device, a.tta)
    val, test = [load(s) for s in VAL], [load(s) for s in TEST]
    for rep in range(a.reps):
        for arm in a.arms:
            run_one(arm, a.budget, rep, device, val, test, a.tta)


if __name__ == "__main__":
    main()
