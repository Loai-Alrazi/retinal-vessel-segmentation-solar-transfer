"""Hash manifest for the capstone's git-ignored artifacts (DR-001 §11.4-§11.5, M5).

usage: artifacts.py verify [--tier deliverable|audit|data|all]   # exit 1 on any missing or mismatched file
       artifacts.py build                                       # author only: rewrite artifacts.json from local files

Tiers: deliverable = the 3 weight files the CLI needs; audit = the 13 other run weights and the 5 solar
source checkpoints that `pilot_hrf.py analyze` re-hashes; data = the original dataset archives.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = Path(__file__).with_name("artifacts.json")
WEIGHTS = "data/interim/capstone_pilot/weights"
HRF_URL = "https://www5.cs.fau.de/research/data/fundus-images/"
FIVES_URL = "https://figshare.com/articles/figure/FIVES_A_Fundus_Image_Dataset_for_AI-based_Vessel_Segmentation/19688169"
TIERS = {
    "deliverable": [f"{WEIGHTS}/IN_b12_r{r}.pth" for r in range(3)],
    "audit": [f"{WEIGHTS}/{a}_{b}_r{r}.pth" for a in ("IN", "SOL") for b, n in (("w16", 5), ("b12", 3))
              for r in range(n) if not (a == "IN" and b == "b12")]
             + [f"models/best_model_densenet_fold{f}.pth" for f in range(5)],
    "data": [f"data/external/hrf/zips/{c}{s}.zip" for c in ("healthy", "glaucoma", "diabetic_retinopathy")
             for s in ("", "_fovmask", "_manualsegm")] + ["data/external/fives_download/FIVES.rar"],
}
SOURCES = {"data/external/hrf/": f"HRF (Budai et al. 2013), CC BY 4.0: {HRF_URL}",
           "data/external/fives_download/": f"FIVES (Jin et al. 2022), CC BY 4.0, md5 789c80dd5376a82063e27fa49192bac9: {FIVES_URL}",
           "models/": "solar-filament DenseNet121-UNet fold checkpoints (owner's solar project; read-only inputs)",
           WEIGHTS: "trained by pilot_hrf.py; sha256 also recorded in the run JSONs under reports/research/capstone_pilot/runs/"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def source(rel):
    return next(text for prefix, text in SOURCES.items() if rel.startswith(prefix))


def build():
    entries = [{"tier": tier, "path": rel, "bytes": (ROOT / rel).stat().st_size, "sha256": sha256(ROOT / rel),
                "source": source(rel)} for tier, paths in TIERS.items() for rel in paths]
    MANIFEST.write_text(json.dumps(entries, indent=1) + "\n")
    print(f"wrote {MANIFEST.relative_to(ROOT)}: {len(entries)} files")


def verify(tier):
    entries = [e for e in json.loads(MANIFEST.read_text()) if tier in ("all", e["tier"])]
    bad = 0
    for e in entries:
        path = ROOT / e["path"]
        status = "MISSING" if not path.exists() else "OK" if sha256(path) == e["sha256"] else "MISMATCH"
        bad += status != "OK"
        print(f"{status:8} {e['tier']:11} {e['path']}")
    print(f"{len(entries) - bad}/{len(entries)} verified")
    return 1 if bad else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    v = sub.add_parser("verify")
    v.add_argument("--tier", choices=("deliverable", "audit", "data", "all"), default="deliverable")
    args = parser.parse_args(argv)
    if args.cmd == "build":
        build()
        return 0
    return verify(args.tier)


if __name__ == "__main__":
    sys.exit(main())
