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

usage: pilot_hrf.py bench | run --budget B --reps R [--arms IN SOL] | zeroshot | analyze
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
CATS = ("dr", "g", "h")
CROP, BATCH, LR, WD = 512, 8, 3e-4, 1e-4
UPDATES = {1: 800, 12: 1600}
THRESHOLDS = np.round(np.arange(0.20, 0.91, 0.05), 2)
AUC_PIXELS = 400_000
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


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


def choose_threshold(probs, data):
    scores = [np.mean([dice(p >= t, d[1], d[2]) for p, d in zip(probs, data)]) for t in THRESHOLDS]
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
    name = f"{arm}_b{budget}_r{rep}"
    path = OUT / "runs" / f"{name}.json"
    if path.exists():
        print(f"[skip] {name}")
        return
    stems = training_stems(budget, rep)
    train = [load(s) for s in stems]
    model = build(arm, rep, device)
    rec = {"name": name, "arm": arm, "budget": budget, "rep": rep, "train_stems": stems, "updates": UPDATES[budget],
           "decoder_hash_init": part_hash(model, False), "encoder_hash_init": part_hash(model, True),
           "seeds": {"dec": 10_000 + rep, "data": 20_000 + rep, "subset": 30_000 + rep},
           "solar_source": f"best_model_densenet_fold{rep}.pth" if arm != "IN" else None, "tta": tta,
           "lr": LR, "wd": WD, "batch": BATCH, "crop": CROP, "loss": "BCE + soft Dice (1:1)"}
    n_upd = UPDATES[budget]
    plan = crop_plan(train, n_upd, rep)
    rec["plan_hash"] = hashlib.sha256(json.dumps(plan[:64]).encode()).hexdigest()[:16]
    rec["plan_hash_full"] = hashlib.sha256(json.dumps(plan).encode()).hexdigest()[:16]
    rec["script_sha"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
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
                          "val_dice_best": choose_threshold(vp, val)[1]})
            model.train()
    rec["train_s"] = round(time.time() - t0, 1)
    rec["s_per_update"] = round(rec["train_s"] / n_upd, 4)
    rec["peak_alloc_GB"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    rec["losses"], rec["nonfinite_logged"] = losses, nonfinite
    t1 = time.time()
    vp = [predict([model], d[0], device, tta) for d in val]
    thr, vbest = choose_threshold(vp, val)
    curve.append({"update": n_upd, "val_dice_t0.5": float(np.mean([dice(p >= 0.5, d[1], d[2]) for p, d in zip(vp, val)])),
                  "val_dice_best": vbest})
    rec["curve"], rec["threshold"] = curve, thr
    rec["test"] = [test_metrics(predict([model], d[0], device, tta), d[1], d[2], st, thr) for st, d in zip(TEST, test)]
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
    thr, vbest = choose_threshold([predict(models, d[0], device, tta) for d in val], val)
    rows = [test_metrics(predict(models, d[0], device, tta), d[1], d[2], st, thr) for st, d in zip(TEST, test)]
    res["solar_ensemble_zero_shot"] = {"threshold": thr, "val_dice": vbest,
                                       **{k: float(np.mean([r[k] for r in rows])) for k in ("dice", "auc", "ap", "cldice")}}
    from skimage.filters import frangi

    def fr(d):
        r = frangi(d[0].astype(np.float32) / 255.0, sigmas=(1, 2, 3, 4, 6, 8), black_ridges=True)
        r[~d[2]] = 0
        return np.clip(r / max(np.percentile(r[d[2]], 99.5), 1e-12), 0, 1).astype(np.float32)

    thr, vbest = choose_threshold([fr(d) for d in val], val)
    rows = [test_metrics(fr(d), d[1], d[2], st, thr) for st, d in zip(TEST, test)]
    res["frangi_baseline"] = {"threshold": thr, "val_dice": vbest,
                              **{k: float(np.mean([r[k] for r in rows])) for k in ("dice", "auc", "ap", "cldice")}}
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


PAIR_FIELDS = ("budget", "rep", "updates", "lr", "wd", "batch", "crop", "loss", "tta", "train_stems", "seeds", "plan_hash")
EXPECTED_REPS = {1: [0, 1, 2, 3, 4], 12: [0, 1, 2]}


def cmd_analyze():
    from scipy import stats
    runs = {}
    for p in sorted((OUT / "runs").glob("*.json")):
        r = json.loads(p.read_text())
        runs[(r["arm"], r["budget"], r["rep"])] = r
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
                per_rep = d.mean(axis=1)
                boots = [d[np.ix_(rng.integers(len(reps), size=len(reps)), rng.integers(d.shape[1], size=d.shape[1]))].mean()
                         for _ in range(10_000)]
                lo, hi = np.percentile(boots, [2.5, 97.5])
                if len(reps) > 1:
                    half = stats.t.ppf(0.975, len(reps) - 1) * per_rep.std(ddof=1) / np.sqrt(len(reps))
                    tci = [float(per_rep.mean() - half), float(per_rep.mean() + half)]
                else:
                    tci = None
                out[metric] = {"delta_mean": float(per_rep.mean()), "per_rep": [round(float(v), 4) for v in per_rep],
                               "rep_sd": float(per_rep.std(ddof=1)) if len(reps) > 1 else None,
                               "ci95_crossed_bootstrap": [float(lo), float(hi)], "ci95_replicate_t": tci,
                               "reps_positive": int((per_rep > 0).sum()),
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["bench", "run", "zeroshot", "analyze"])
    ap.add_argument("--budget", type=int, choices=sorted(UPDATES))
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--arms", nargs="+", default=["IN", "SOL"])
    ap.add_argument("--tta", default="none", choices=["none", "flip4"])
    a = ap.parse_args()
    if a.cmd == "run" and (a.budget is None or not 1 <= a.reps <= 5):
        ap.error("run needs --budget and 1 <= --reps <= 5 (one solar fold checkpoint per replicate)")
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
