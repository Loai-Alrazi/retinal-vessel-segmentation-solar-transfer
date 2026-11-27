import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load(name):
    path = ROOT / "scripts/research/capstone_pilot" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


T = load("fives_tables")


def paired(delta, decision=None, label=None):
    value = {
        "delta_mean": delta,
        "per_rep": [delta, delta + 0.001],
        "rep_sd": 0.001,
        "ci95_crossed_bootstrap": [delta - 0.002, delta + 0.002],
        "ci95_replicate_t": [delta - 0.003, delta + 0.003],
        "reps_positive": 2 if delta > 0 else 0,
        "p_ttest_replicates": 0.0123,
    }
    if decision is not None:
        value.update(decision=decision, p_holm=0.049, confirmed_familywise=True)
    if label is not None:
        value["label"] = label
    return value


def bootstrap(base):
    return {
        group: {
            metric: {"mean": base + i / 100, "ci95_image_bootstrap": [base - 0.01, base + 0.01]}
            for i, metric in enumerate(("dice", "auc_full", "ap", "cldice"))
        }
        for group in ("overall", "A", "D", "G", "N")
    }


def fixture():
    summary = {
        "status": "COMPLETE",
        "contrasts": {
            "w16": {"reps": [0, 1, 2, 3, 4], "ap": paired(0.01234, "AP DECISION VERBATIM"),
                     "dice": paired(-0.02222, "DICE HARM VERBATIM"), "dice_t05": paired(0.003, label="exploratory")},
            "b12": {"reps": [0, 1, 2], "ap": paired(0.00456, "AP B12 VERBATIM"),
                     "dice": paired(0.00111, "DICE NI VERBATIM"), "dice_t05": paired(-0.002, label="exploratory")},
        },
        "holm_confirmatory": {
            "family": ["ap_w16", "ap_b12", "dice_w16", "dice_b12"],
            "p_raw": {key: 0.0123 for key in ("ap_w16", "ap_b12", "dice_w16", "dice_b12")},
            "p_holm": {key: 0.049 for key in ("ap_w16", "ap_b12", "dice_w16", "dice_b12")},
            "alpha": 0.05,
        },
        "ac4": bootstrap(0.8),
        "diagnostic_native": {"label": "DIAGNOSTIC ONLY", "results": bootstrap(0.7)},
    }
    names = [
        f"{arm}_{budget}_r{rep}"
        for budget, nrep in (("w16", 5), ("b12", 3))
        for arm in ("IN", "SOL")
        for rep in range(nrep)
    ]
    rows = {}
    for index, (stem, dice) in enumerate((("z_min", 0.10), ("a_mid", 0.20), ("b_mid", 0.20), ("x_max", 0.90))):
        models = {"deliverable": {"dice": dice}}
        if index < 2:
            for name in names:
                arm = name.split("_")[0]
                models[name] = {"dice": 0.51 if arm == "SOL" else 0.50,
                                "ap": 0.62 if arm == "SOL" else 0.60}
        rows[stem] = {"category": "ADGN"[index], "models": models}
    return summary, rows


def test_render_contains_required_results():
    summary, rows = fixture()
    text = T.render(summary, rows)
    assert "AP DECISION VERBATIM" in text
    assert "DICE HARM VERBATIM" in text
    assert "+1.23" in text
    assert "2/5" in text and "2/3" in text
    assert "AMD" in text and "Diabetic retinopathy" in text and "Glaucoma" in text and "Normal" in text
    assert "DIAGNOSTIC ONLY" in text
    assert "Minimum Dice (index 0): `z_min`" in text
    assert "Lower median (index (n−1)//2): `a_mid`" in text


def test_hrf_figures_render_without_fives(tmp_path, monkeypatch):
    figures = load("figures")
    monkeypatch.setattr(figures, "FIGURES_DIR", tmp_path)
    monkeypatch.setattr(figures, "REPORT_DIR", ROOT / "reports/research/capstone_pilot")
    monkeypatch.setattr(figures, "FIVES_SUMMARY", tmp_path / "missing_fives_summary.json")
    figures.main([])
    assert (tmp_path / "fig1_training_label_curve.png").is_file()
    assert (tmp_path / "fig2_delta_by_budget.png").is_file()
    assert not (tmp_path / "fig3_ac4_by_category.png").exists()
