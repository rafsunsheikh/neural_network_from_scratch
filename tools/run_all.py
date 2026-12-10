"""Run every chapter script and save its real output for the project page.

Usage:  python tools/run_all.py
Writes docs/outputs.json (the printed text of each script) and
docs/img/<script>.png for scripts that draw a plot.
"""
import json
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
IMG = DOCS / "img"

# Replace plt.show() with a save to a PNG, then run the script.
RUNNER = """
import runpy, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
target, image = sys.argv[1], sys.argv[2]
def save(*args, **kwargs):
    plt.gcf().set_size_inches(7, 4.5)
    plt.tight_layout()
    plt.savefig(image, dpi=110)
    plt.close("all")
plt.show = save
runpy.run_path(target, run_name="__main__")
"""


def main():
    IMG.mkdir(parents=True, exist_ok=True)
    results = {}
    for script in sorted(ROOT.glob("chapter_*/*.py")):
        image = IMG / (script.stem + ".png")
        done = subprocess.run([sys.executable, "-c", RUNNER, str(script), str(image)],
                              capture_output=True, text=True, cwd=ROOT)
        results[str(script.relative_to(ROOT))] = {
            "returncode": done.returncode,
            "stdout": done.stdout,
            "plot": f"img/{image.name}" if image.exists() else None,
        }
        print(f"{done.returncode}  {script.relative_to(ROOT)}")
    (DOCS / "outputs.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
