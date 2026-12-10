"""Record the chapter 6 loss curve before and after the fix, for the page.

Usage:  python tools/ch6_loss_curves.py
"Before" runs the script as first committed (commit 76199db), where the
best loss was never saved. "After" runs the fixed script in this folder.
Both runs call nnfs.init() first so they start from the same random seed.
Writes docs/ch6-loss.json with the loss every 100 iterations, and
docs/img/vertical_data.png, a plot of the data set chapter 6 trains on.
"""
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = "chapter_6_introduction_to_optimizations/6.1_optimization_by_random_weights_and_biases.py"
LINE = re.compile(r"iterations:\s+(\d+) Loss: ([\d.e+-]+) Accuracy: ([\d.]+)")


def run(source):
    out = subprocess.run([sys.executable, "-c", source], capture_output=True,
                         text=True, check=True, cwd=ROOT).stdout
    found = [(int(i), float(l), float(a)) for i, l, a in LINE.findall(out)]
    # Carry the last reported loss forward so there is a value at every step.
    points, k, current = [], 0, found[0]
    for step in range(0, 10000, 100):
        while k < len(found) and found[k][0] <= step:
            current = found[k]
            k += 1
        points.append([step, round(current[1], 4), round(current[2], 4)])
    last = found[-1]
    points.append([9999, round(last[1], 4), round(last[2], 4)])
    return {"reports": len(found), "points": points}


def plot_vertical_data():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import nnfs
    from nnfs.datasets import vertical_data

    nnfs.init()
    X, y = vertical_data(samples=100, classes=3)
    plt.figure(figsize=(7, 4.5))
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap="brg")
    plt.tight_layout()
    plt.savefig(ROOT / "docs" / "img" / "vertical_data.png", dpi=110)
    plt.close("all")


def main():
    plot_vertical_data()
    original = subprocess.run(["git", "show", f"76199db:{SCRIPT}"], capture_output=True,
                              text=True, check=True, cwd=ROOT).stdout
    original = original.replace("from nnfs.datasets import spiral_data, vertical_data\n",
                                "from nnfs.datasets import spiral_data, vertical_data\nnnfs.init()\n", 1)
    data = {"before": run(original), "after": run((ROOT / SCRIPT).read_text())}
    (ROOT / "docs" / "ch6-loss.json").write_text(json.dumps(data))
    for name, d in data.items():
        print(name, d["reports"], "reports, final", d["points"][-1])


if __name__ == "__main__":
    main()
