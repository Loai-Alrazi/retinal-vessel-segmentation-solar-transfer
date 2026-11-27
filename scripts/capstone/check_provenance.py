"""Check that every code hash stamped in a result record matches a committed version of its script (AC1).

usage: check_provenance.py        # exit 1 if any recorded hash matches no committed version

Records store sha256(file bytes)[:16] of the script as it was on disk when the record was written
(`script_sha`, `pilot_script_sha`, `eval_sha`). On Windows, git's autocrlf can check a file out with CRLF
line endings while the committed blob has LF, so a match in either line-ending form counts; the form
that matched is reported.
"""
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/research/capstone_pilot"
SCRIPTS = {"script_sha": "scripts/research/capstone_pilot/pilot_hrf.py",
           "pilot_script_sha": "scripts/research/capstone_pilot/pilot_hrf.py",
           "eval_sha": "scripts/research/capstone_pilot/eval_external.py"}


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=True).stdout


def committed_hashes(path):
    """Map sha16 -> (commit, line-ending form) over every commit that touched `path`."""
    found = {}
    for commit in git("log", "--format=%h", "--", path).decode().split():
        blob = git("show", f"{commit}:{path}")
        lf = blob.replace(b"\r\n", b"\n")
        for form, data in (("LF", lf), ("CRLF", lf.replace(b"\n", b"\r\n"))):
            found.setdefault(hashlib.sha256(data).hexdigest()[:16], (commit, form))
    return found


def records():
    for path in sorted([*OUT.glob("runs/*.json"), OUT / "deliverable_hrf.json", *OUT.glob("fives/*.json")]):
        if path.exists():
            yield path, json.loads(path.read_text())


def main():
    known = {key: committed_hashes(path) for key, path in SCRIPTS.items()}
    matches, missing = Counter(), []
    for path, rec in records():
        for key in SCRIPTS:
            if key in rec:
                hit = known[key].get(rec[key])
                if hit:
                    matches[(key, rec[key], *hit)] += 1
                else:
                    missing.append(f"{path.relative_to(ROOT)}: {key}={rec[key]}")
    for (key, sha, commit, form), n in sorted(matches.items()):
        print(f"OK       {key:16} {sha}  = {SCRIPTS[key].split('/')[-1]} @ {commit} ({form})  x{n}")
    for line in missing:
        print(f"NO MATCH {line}")
    print(f"{sum(matches.values())} hashes matched, {len(missing)} unmatched")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
