import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "scripts/research/capstone_pilot/eval_external.py"
sys.path.insert(0, str(PATH.parent))
SPEC = importlib.util.spec_from_file_location("eval_external", PATH)
E = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(E)


def names(folder, n=50):
    return [folder / f"{i}_{letter}.png" for letter in "ADGN" for i in range(1, n + 1)]


def test_select_subset_is_deterministic_and_stratified(tmp_path):
    files = names(tmp_path)
    one, two = E.select_subset(files), E.select_subset(list(reversed(files)))
    assert [p.name for p in one] == [p.name for p in two]
    assert all(sum(E._parsed(p)[1] == letter for p in one) == 25 for letter in "ADGN")
    assert all(1 <= E._parsed(p)[0] <= 50 for p in one)
    ordered = sorted([tmp_path / "10_A.png", tmp_path / "9_A.png"], key=lambda p: E._parsed(p)[0])
    assert [p.stem for p in ordered] == ["9_A", "10_A"]


def test_preprocess_fives_fills_hole_and_drops_blob():
    rgb = np.zeros((2048, 2048, 3), np.uint8)
    cv2.circle(rgb, (1024, 1024), 949, (120, 120, 120), -1)
    cv2.circle(rgb, (1024, 1024), 80, (0, 0, 0), -1)
    cv2.circle(rgb, (30, 30), 12, (120, 120, 120), -1)
    pre, fov, diameter, scale = E.preprocess_fives(rgb)
    assert fov[1024, 1024] and not fov[30, 30]
    assert abs(diameter - 1899) <= 2
    expected = round(2048 * 3263 / diameter)
    assert pre.shape == (expected, expected)
    assert scale == pytest.approx(3263 / diameter)


def test_back_resize_shape():
    assert E.resize_probability(np.zeros((123, 456), np.float32)).shape == (2048, 2048)


def test_binned_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(4)
    scores = np.round(rng.random(20000), 3)
    labels = rng.integers(0, 2, 20000)
    assert abs(E.binned_auc(scores, labels) - roc_auc_score(labels, scores)) < 1e-4


def records(in_value, sol_value, update=1600):
    return [{"arm": arm, "curve": [{"update": update, "val_dice_best": value}]}
            for arm, value in (("IN", in_value), ("SOL", sol_value)) for _ in range(3)]


def test_select_arm_rules():
    assert E.select_arm(records(.8, .8005))[0] == "IN"
    assert E.select_arm(records(.8, .802))[0] == "SOL"
    assert E.select_arm(records(.81, .80))[0] == "IN"
    with pytest.raises(AssertionError):
        E.select_arm(records(.8, .81, 1599))


def test_ap_rule_and_holm():
    positive = {"delta_mean": .1, "ci95_crossed_bootstrap": [.02, .2],
                "ci95_replicate_t": [.01, .3], "reps_positive": 4}
    mixed = {**positive, "ci95_replicate_t": [-.01, .3]}
    assert E.ap_decision(positive, 5) == "CONFIRMED"
    assert E.ap_decision(mixed, 5) == "NOT CONFIRMED"
    raw = {"w16": .01, "b12": .03}
    adjusted = E.holm_adjust(raw)
    ordered = [adjusted[k] for k, _ in sorted(raw.items(), key=lambda x: x[1])]
    assert ordered == sorted(ordered)
    assert all(adjusted[k] >= raw[k] for k in raw)


def make_tree(root):
    for split in ("Train", "Test"):
        (root / split / "Original").mkdir(parents=True)
        (root / split / "Ground Truth").mkdir()
    image = np.zeros((64, 64, 3), np.uint8)
    cv2.circle(image, (32, 32), 29, (100, 100, 100), -1)
    for i in range(1, 21):
        cv2.imwrite(str(root / "Train" / "Original" / f"{i}_A.png"), image)
        cv2.imwrite(str(root / "Train" / "Ground Truth" / f"{i}_A.png"), image)
    cv2.imwrite(str(root / "Test" / "Original" / "1_A.png"), image)
    cv2.imwrite(str(root / "Test" / "Ground Truth" / "1_A.png"), image)


def test_check_never_opens_ground_truth(tmp_path, monkeypatch):
    make_tree(tmp_path)
    opened, real = [], E.cv2.imread
    def recording(path, flags):
        opened.append(Path(path))
        return real(path, flags)
    monkeypatch.setattr(E.cv2, "imread", recording)
    result = E.check_fives(tmp_path)
    assert result["status"] == "PASS"
    assert opened and not any("ground truth" in str(p).casefold() for p in opened)


def test_deliverable_write_once_guard(tmp_path):
    output = tmp_path / "deliverable_hrf.json"
    output.write_text("already scored")
    with pytest.raises(SystemExit, match="write-once"):
        E.write_once_guard(output)


def test_a3_dice_decisions_and_ni_p():
    harm = {"ci95_crossed_bootstrap": [-0.09, -0.03], "ci95_replicate_t": [-0.10, -0.002]}
    mixed = {"ci95_crossed_bootstrap": [-0.09, 0.01], "ci95_replicate_t": [-0.10, -0.002]}
    assert E.dice_decision(harm, "w16") == "HARM REPLICATED"
    assert E.dice_decision(mixed, "w16") == "NOT REPLICATED"
    ni = {"ci95_crossed_bootstrap": [-0.002, 0.002], "ci95_replicate_t": [-0.004, 0.003]}
    far = {"ci95_crossed_bootstrap": [-0.002, 0.002], "ci95_replicate_t": [-0.012, 0.003]}
    assert E.dice_decision(ni, "b12") == "NON-INFERIOR"
    assert E.dice_decision(far, "b12") == "NOT SHOWN"
    assert E.ni_p_one_sided([0.0004, 0.001, -0.0007]) < 0.01
    assert E.ni_p_one_sided([-0.02, -0.015, -0.011]) > 0.5
