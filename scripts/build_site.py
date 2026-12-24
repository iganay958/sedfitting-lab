"""Build the static GitHub Pages version of the lab.

    python scripts/build_site.py [output directory, default _site]

The page runs the same Streamlit app in the visitor's browser through stlite
(Python compiled to WebAssembly), so it needs no server.  To try it locally:

    python -m http.server -d _site 8000
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    site = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "_site").resolve()
    site.mkdir(parents=True, exist_ok=True)
    for old in site.glob("mwrl-*.whl"):
        old.unlink()
    with tempfile.TemporaryDirectory() as tmp:  # keep build/ and egg-info out of the source tree
        src = Path(tmp) / "mwrl"
        src.mkdir()
        for name in ("pyproject.toml", "README.md"):
            shutil.copy(ROOT / name, src)
        shutil.copytree(ROOT / "src", src / "src", ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
        subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "-w", str(site), str(src)], check=True)
    (wheel,) = site.glob("mwrl-*.whl")
    shutil.copy(ROOT / "src/mwrl/interface/app.py", site / "app.py")
    html = (ROOT / "web/index.html").read_text(encoding="utf-8")
    (site / "index.html").write_text(html.replace("@WHEEL@", wheel.name), encoding="utf-8")
    print(f"Built {site}")


if __name__ == "__main__":
    main()
