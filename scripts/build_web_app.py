"""Build the in-browser version of the app into docs/app/ (served by GitHub Pages).

The web build runs the real Streamlit app on Pyodide (Python compiled to
WebAssembly) through stlite, so it needs no server. GitHub Pages only serves
docs/, so the app's source files are copied to docs/app/src/ and listed in
docs/app/files.json, which docs/app/index.html loads at start-up.

    python scripts/build_web_app.py           # refresh docs/app/src and files.json
    python scripts/build_web_app.py --check   # exit 1 if the copy is out of date (used in tests)

Differences from the desktop app, set by RISKKIT_WEB=1 in index.html:
- prices are synthetic (browsers can't call Yahoo Finance directly);
- optimizers use SciPy instead of cvxpy, which has no Pyodide build;
- there is no Ask tab (it needs a secret Claude API key) and no Live tab (no streaming sockets).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "app"
SRC = OUT / "src"

# The Ask tab needs a secret API key, which a browser can't keep. riskkit/assistant
# is a subpackage and is not copied either (only top-level riskkit/*.py are).
# The Live tab needs streaming sockets and threads, which Pyodide doesn't have.
WEB_EXCLUDED = {"ask_tab.py", "live_tab.py", "live.py"}

SOURCES = (
    ["app.py", "ui.py", "docs/METHOD.md"]
    + [f"views/{p.name}" for p in sorted((ROOT / "views").glob("*.py")) if p.name not in WEB_EXCLUDED]
    + [f"riskkit/{p.name}" for p in sorted((ROOT / "riskkit").glob("*.py")) if p.name not in WEB_EXCLUDED]
    + [f"research/results/live/{n}" for n in
       ("meta.json", "summary.csv", "tests.csv", "crises.csv", "equity.csv", "exposure.csv")]
)


def expected() -> dict[str, bytes]:
    files = {rel: (ROOT / rel).read_bytes() for rel in SOURCES}
    manifest = {rel: f"src/{rel}" for rel in SOURCES}
    files["__manifest__"] = (json.dumps(manifest, indent=1) + "\n").encode()
    return files


def check() -> list[str]:
    stale = []
    for rel, data in expected().items():
        path = OUT / "files.json" if rel == "__manifest__" else SRC / rel
        if not path.exists() or path.read_bytes() != data:
            stale.append(str(path.relative_to(ROOT)))
    extra = {str(p.relative_to(SRC)) for p in SRC.rglob("*") if p.is_file()} - set(SOURCES) if SRC.exists() else set()
    return stale + sorted(f"docs/app/src/{e} (not a source file)" for e in extra)


def build() -> None:
    if SRC.exists():
        shutil.rmtree(SRC)
    for rel, data in expected().items():
        path = OUT / "files.json" if rel == "__manifest__" else SRC / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    if ap.parse_args().check:
        stale = check()
        if stale:
            print("docs/app is out of date. Run: python scripts/build_web_app.py\n  " + "\n  ".join(stale))
            sys.exit(1)
        print("docs/app is up to date.")
    else:
        build()
        print(f"Wrote {len(SOURCES)} files to {SRC.relative_to(ROOT)}")
