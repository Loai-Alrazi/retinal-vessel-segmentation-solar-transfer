import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "scripts/capstone/artifacts.py"
spec = importlib.util.spec_from_file_location("artifacts", PATH)
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)


def test_tiers_cover_every_run_weight_and_solar_checkpoint():
    weights = [p for paths in A.TIERS.values() for p in paths if p.startswith(A.WEIGHTS)]
    assert len(weights) == len(set(weights)) == 16
    assert A.TIERS["deliverable"] == [f"{A.WEIGHTS}/IN_b12_r{r}.pth" for r in range(3)]
    assert sum(p.startswith("models/") for p in A.TIERS["audit"]) == 5


def test_manifest_matches_tiers_and_is_well_formed():
    entries = json.loads(A.MANIFEST.read_text())
    assert [(e["tier"], e["path"]) for e in entries] == [(t, p) for t, ps in A.TIERS.items() for p in ps]
    assert all(re.fullmatch(r"[0-9a-f]{64}", e["sha256"]) and e["bytes"] > 0 and e["source"] for e in entries)


def test_every_recorded_code_hash_matches_a_committed_script():
    spec = importlib.util.spec_from_file_location("check_provenance", ROOT / "scripts/capstone/check_provenance.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main() == 0
