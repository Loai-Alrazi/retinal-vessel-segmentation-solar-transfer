"""Run the frozen capstone vessel ensemble on one or more fundus images."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "scripts/research/capstone_pilot"
sys.path.insert(0, str(EVAL_DIR))
import eval_external as E  # noqa: E402

P = E.P
sys.path.insert(0, str(P.ROOT))
from src.models.segmenter import build_segmentation_model  # noqa: E402


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _deliverable(path):
    if not path.exists():
        raise SystemExit(f"missing deliverable JSON: {path}")
    try:
        value = json.loads(path.read_text())
        weights = value["weights"]
        threshold = float(value["threshold"])
        chosen = value["arm_selection"]["chosen"]
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        raise SystemExit(f"invalid deliverable JSON: {path}: {exc}") from exc
    if len(weights) != 3 or chosen not in {"IN", "SOL"}:
        raise SystemExit(f"invalid deliverable JSON: expected 3 weights and chosen arm IN/SOL: {path}")
    return value, threshold


def _models(records, device):
    models = []
    for record in records:
        try:
            path = P.ROOT / record["path"]
            expected = record["sha256"]
        except (TypeError, KeyError) as exc:
            raise SystemExit(f"invalid weight record: {record}") from exc
        if not path.is_file() or _sha256(path) != expected:
            raise SystemExit(f"weight sha256 mismatch: {path}")
        model = build_segmentation_model("Unet", "densenet121", None, 1, 1)
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        models.append(model.to(device))
    return models


def _read_rgb(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"cannot read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _read_fov(path, shape):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise SystemExit(f"cannot read FOV: {path}")
    mask = image > 0 if image.ndim == 2 else np.any(image[:, :, :3] > 0, axis=2)
    if mask.shape != shape:
        raise SystemExit(f"FOV shape {mask.shape} does not match image shape {shape}: {path}")
    return mask


def _diameter(fov):
    ys, xs = np.nonzero(fov)
    if not xs.size:
        raise SystemExit("empty FOV")
    return int(xs.max() - xs.min() + 1)


def _metrics(prob, gt, fov, threshold):
    from sklearn.metrics import average_precision_score, roc_auc_score
    if gt.shape != fov.shape:
        raise SystemExit(f"GT shape {gt.shape} does not match image shape {fov.shape}")
    y, scores = gt[fov].astype(bool), prob[fov]
    return {"dice": P.dice(prob >= threshold, gt, fov),
            "auc_full": float(roc_auc_score(y, scores)),
            "ap": float(average_precision_score(y, scores)),
            "cldice": E._cldice(prob, gt, fov, threshold)}


def _overlay(rgb, pred, fov, gt=None):
    result, colors = rgb.astype(np.float32), []
    if gt is None:
        colors.append((pred, (220, 255, 0)))
    else:
        truth = gt.astype(bool) & fov
        colors.extend(((pred & truth, (255, 255, 0)),
                       (pred & ~truth, (255, 0, 0)),
                       (~pred & truth, (0, 80, 255))))
    for mask, color in colors:
        result[mask] = 0.4 * result[mask] + 0.6 * np.asarray(color)
    return np.clip(result, 0, 255).astype(np.uint8)


def _write(path, image):
    if not cv2.imwrite(str(path), image):
        raise SystemExit(f"cannot write output: {path}")


def run_one(image_path, gt_path, fov_path, out, models, device, tta, threshold, native):
    rgb = _read_rgb(image_path)
    if native:
        auto_fov = E.fov_mask(rgb)
        pre, diameter, scale = P.CLAHE.apply(rgb[:, :, 1]), _diameter(auto_fov), 1.0
    else:
        pre, auto_fov, diameter, scale = E.preprocess_fives(rgb)
        if abs(scale - 1.0) > 0.05:
            print(f"note: {image_path}: rescaled by s={scale:.2f} to the HRF FOV diameter (pre-registered "
                  "default). Accuracy on non-HRF cameras is unvalidated in either mode; on FIVES this "
                  "default scored below --native, a diagnostic result, not a validated choice "
                  "(CAPSTONE_REPORT.md §6.5).", file=sys.stderr)
    fov =_read_fov(fov_path, rgb.shape[:2]) if fov_path else auto_fov
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device); torch.cuda.synchronize(device)
    started = time.perf_counter()
    prob = P.predict(models, pre, device, tta)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    if prob.shape != rgb.shape[:2]:
        prob = E.resize_probability(prob, rgb.shape[:2])
    prob = np.clip(prob, 0, 1).astype(np.float32); prob[~fov] = 0
    pred = (prob >= threshold) & fov
    gt = E.read_fives_label(gt_path) if gt_path else None
    metrics = _metrics(prob, gt, fov, threshold) if gt is not None else None
    stem = image_path.stem
    _write(out / f"{stem}_prob.png", np.rint(prob * 255).astype(np.uint8))
    _write(out / f"{stem}_mask.png", pred.astype(np.uint8) * 255)
    overlay = cv2.cvtColor(_overlay(rgb, pred, fov, gt), cv2.COLOR_RGB2BGR)
    _write(out / f"{stem}_overlay.png", overlay)
    peak = float(torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
    record = {"D": diameter, "s": scale, "threshold": threshold,
              "timing_s": elapsed, "peak_gpu_memory_GB": peak}
    if metrics is not None:
        record["metrics"] = metrics
    (out / f"{stem}.json").write_text(json.dumps(record, indent=2))
    suffix = f" dice={metrics['dice']:.4f}" if metrics else ""
    print(f"{image_path}: {elapsed:.2f}s peak={peak:.3f}GB{suffix} -> {out}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", metavar="IMAGE", nargs="+", help="fundus image(s)")
    parser.add_argument("--out", required=True, type=Path, help="output folder")
    parser.add_argument("--gt", nargs="+", type=Path, help="one vessel label per IMAGE; adds metrics")
    parser.add_argument("--fov", nargs="+", type=Path, help="one FOV mask per IMAGE (default: auto)")
    parser.add_argument("--device", default="cuda", help="cuda (default) or cpu")
    parser.add_argument("--tta", choices=("flip4", "none"), default="flip4", help="test-time augmentation")
    parser.add_argument("--threshold", type=float, help="default: the HRF-validation threshold (0.600)")
    parser.add_argument("--native", action="store_true",
                        help="skip the default rescaling to the HRF FOV diameter (see README)")
    parser.add_argument("--deliverable", type=Path,
                        default=P.ROOT / "reports/research/capstone_pilot/deliverable_hrf.json",
                        help="deliverable record listing the weights and their sha256")
    args = parser.parse_args(argv)
    images = [Path(path) for path in args.images]
    for name, values in (("--gt", args.gt), ("--fov", args.fov)):
        if values is not None and len(values) != len(images):
            parser.error(f"{name} must contain one path per IMAGE")
    deliverable, default_threshold = _deliverable(args.deliverable)
    threshold = default_threshold if args.threshold is None else args.threshold
    if not 0 <= threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but is not available; use --device cpu")
    models = _models(deliverable["weights"], device)
    args.out.mkdir(parents=True, exist_ok=True)
    for i, image in enumerate(images):
        run_one(image, args.gt[i] if args.gt else None, args.fov[i] if args.fov else None,
                args.out, models, device, args.tta, threshold, args.native)


if __name__ == "__main__":
    main()
