import hashlib
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "scripts/capstone/predict_vessels.py"
SPEC = importlib.util.spec_from_file_location("predict_vessels", PATH)
V = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(V)


def inputs(tmp_path, monkeypatch):
    image = np.zeros((700, 700, 3), np.uint8)
    cv2.circle(image, (350, 350), 320, (70, 100, 130), -1)
    image[:, :, 1] = np.maximum(image[:, :, 1], np.arange(700, dtype=np.uint8)[None, :])
    image_path = tmp_path / "fundus.png"
    cv2.imwrite(str(image_path), image)
    fov = np.zeros((700, 700), np.uint8); cv2.circle(fov, (350, 350), 300, 255, -1)
    fov_path = tmp_path / "fov.png"; cv2.imwrite(str(fov_path), fov)
    gt = np.zeros_like(fov); cv2.line(gt, (100, 350), (600, 350), 255, 9)
    gt_path = tmp_path / "gt.png"; cv2.imwrite(str(gt_path), gt)
    model = torch.nn.Conv2d(1, 1, 1)
    with torch.no_grad():
        model.weight.fill_(1); model.bias.zero_()
    weights = []
    for index in range(3):
        path = tmp_path / f"tiny_{index}.pt"
        torch.save(model.state_dict(), path)
        weights.append({"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    deliverable = tmp_path / "deliverable.json"
    deliverable.write_text(json.dumps({"weights": weights, "threshold": 0.5,
                                       "arm_selection": {"chosen": "IN"}}))
    monkeypatch.setattr(V, "build_segmentation_model", lambda *args: torch.nn.Conv2d(1, 1, 1))
    return image_path, fov_path, gt_path, deliverable


def test_native_outputs_and_optional_metrics(tmp_path, monkeypatch):
    image, fov, gt, deliverable = inputs(tmp_path, monkeypatch)
    monkeypatch.setattr(V.E, "_cldice", lambda *args: 0.25)
    with_gt = tmp_path / "with_gt"
    V.main([str(image), "--out", str(with_gt), "--gt", str(gt), "--fov", str(fov),
            "--device", "cpu", "--tta", "none", "--native", "--deliverable", str(deliverable)])
    for suffix in ("_prob.png", "_mask.png", "_overlay.png"):
        saved = cv2.imread(str(with_gt / f"fundus{suffix}"), cv2.IMREAD_UNCHANGED)
        assert saved.shape[:2] == (700, 700)
    prob = cv2.imread(str(with_gt / "fundus_prob.png"), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(str(with_gt / "fundus_mask.png"), cv2.IMREAD_GRAYSCALE)
    assert set(np.unique(mask)) <= {0, 255}
    assert np.all(prob[fov == 0] == 0)
    record = json.loads((with_gt / "fundus.json").read_text())
    assert set(record["metrics"]) == {"dice", "auc_full", "ap", "cldice"}
    assert record["peak_gpu_memory_GB"] == 0

    without_gt = tmp_path / "without_gt"
    V.main([str(image), "--out", str(without_gt), "--fov", str(fov), "--device", "cpu",
            "--tta", "none", "--native", "--deliverable", str(deliverable)])
    assert "metrics" not in json.loads((without_gt / "fundus.json").read_text())


def test_default_rescaling_prints_note(tmp_path, monkeypatch, capsys):
    image, fov, _, deliverable = inputs(tmp_path, monkeypatch)
    rescale = lambda rgb, s: (V.P.CLAHE.apply(rgb[:, :, 1]), V.E.fov_mask(rgb), 641, s)
    for scale, expected in ((1.62, True), (1.0, False)):
        monkeypatch.setattr(V.E, "preprocess_fives", lambda rgb: rescale(rgb, scale))
        V.main([str(image), "--out", str(tmp_path / "out"), "--fov", str(fov), "--device", "cpu",
                "--tta", "none", "--deliverable", str(deliverable)])
        assert ("rescaled by s=1.62" in capsys.readouterr().err) is expected


def test_sha_mismatch_aborts(tmp_path, monkeypatch):
    image, _, _, deliverable = inputs(tmp_path, monkeypatch)
    value = json.loads(deliverable.read_text()); value["weights"][0]["sha256"] = "0" * 64
    deliverable.write_text(json.dumps(value))
    with pytest.raises(SystemExit, match="weight sha256 mismatch"):
        V.main([str(image), "--out", str(tmp_path / "out"), "--device", "cpu", "--native",
                "--deliverable", str(deliverable)])


def test_missing_deliverable_aborts(tmp_path):
    image = tmp_path / "unused.png"
    with pytest.raises(SystemExit, match="missing deliverable JSON"):
        V.main([str(image), "--out", str(tmp_path / "out"), "--device", "cpu", "--native",
                "--deliverable", str(tmp_path / "missing.json")])
