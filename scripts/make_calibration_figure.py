"""Visualize WorldTriage's development-only risk-constrained threshold selection."""
import argparse
import os
import json
import re
import subprocess
from pathlib import Path

import matplotlib as mpl
mpl.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle


mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica"],
    # The PDF is placed at 0.88\textwidth in the supplement, so 10.25 pt
    # source labels remain at least 9 pt after LaTeX scaling.
    "font.size": 10.25,
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{helvet}\usepackage{amssymb}",
})

KEY = re.compile(
    r"noise_threshold_([0-9.]+)_conflict_threshold_([0-9.]+)_noise_blend"
)
NOISE = [0.70, 0.80, 0.90, 0.95]
CONFLICT = [0.90, 0.95, 0.975, 0.99]


def load_grid(path):
    data = json.loads(path.read_text())
    values = np.full((len(NOISE), len(CONFLICT)), np.nan)
    feasible = np.zeros_like(values, dtype=bool)
    for key in data["families"]["conflict"]:
        match = KEY.search(key)
        if not match:
            continue
        tn, tc = map(float, match.groups())
        i, j = NOISE.index(tn), CONFLICT.index(tc)
        values[i, j] = np.mean([
            data["families"][family][key][0]
            for family in ("noise", "conflict")
        ])
        worst_lb = min(
            data["families"][family][key][1] for family in data["families"]
        )
        feasible[i, j] = worst_lb >= -0.02
    return values, feasible


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--artifact-dir", type=Path,
        default=Path(os.environ.get("WORLDTRIAGE_RESULTS", "results")) / "calibration",
    )
    args = parser.parse_args()
    grids = [
        load_grid(args.artifact_dir / f"calibration_dev_s{s}.json")
        for s in range(3)
    ]
    vmin = min(np.nanmin(v) for v, _ in grids)
    vmax = max(np.nanmax(v) for v, _ in grids)

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.35), sharey=True)
    for seed, (ax, (values, feasible)) in enumerate(zip(axes, grids)):
        im = ax.imshow(values, cmap="Blues", vmin=vmin, vmax=vmax, aspect="auto")
        for i in range(len(NOISE)):
            for j in range(len(CONFLICT)):
                color = "white" if values[i, j] > (vmin + vmax) / 2 else "#263238"
                ax.text(j, i, f"{values[i, j]:.3f}", ha="center", va="center",
                        fontsize=10.25, color=color)
                if not feasible[i, j]:
                    ax.add_patch(Rectangle(
                        (j - .48, i - .48), .96, .96, fill=False,
                        edgecolor="#c62828", linewidth=1.25, hatch="////",
                    ))
        masked = np.where(feasible, values, -np.inf)
        selected = np.unravel_index(np.argmax(masked), masked.shape)
        ax.plot(selected[1] + .30, selected[0] - .27, marker="*", ms=8.5,
                mfc="#f9a825", mec="#4e342e", mew=.7)
        ax.set_title(f"Seed {seed}", fontweight="bold", fontsize=10.5, pad=4)
        ax.set_xticks(range(len(CONFLICT)), ["0.90", "0.95", "0.975", "0.99"])
        ax.set_yticks(range(len(NOISE)), ["0.70", "0.80", "0.90", "0.95"])
        ax.set_xlabel(r"Conflict threshold $\tau_C$")
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_color("#90a4ae")
            spine.set_linewidth(.6)
    axes[0].set_ylabel(r"Noise threshold $\tau_N$")
    cbar = fig.colorbar(im, ax=axes, fraction=.020, pad=.035)
    cbar.set_label("Mean development gain\n(noise, conflict)", fontsize=10.25)
    cbar.ax.tick_params(labelsize=10.25, length=2)
    fig.text(.50, .015,
             "star: frozen selection;   red hatch: infeasible worst-family lower bound",
             ha="center", fontsize=10.25, color="#455a64")
    fig.subplots_adjust(left=.08, right=.86, bottom=.27, top=.88, wspace=.20)

    out = Path(os.environ["CAL_OUT"])
    raw = out.with_name(out.stem + "_raw.pdf")
    fig.savefig(raw, bbox_inches="tight", pad_inches=.02)
    subprocess.run([
        "gs", "-q", "-dNOPAUSE", "-dBATCH", "-dSAFER",
        "-sDEVICE=pdfwrite", "-dCompatibilityLevel=1.5",
        "-dAutoRotatePages=/None",
        f"-sOutputFile={out}", str(raw),
    ], check=True)
    raw.unlink()

    fonts = subprocess.check_output(["pdffonts", str(out)], text=True)
    forbidden = ("Type 3", "CID", "Identity-H")
    if any(token in fonts for token in forbidden):
        raise RuntimeError(f"Noncompliant font in {out}:\n{fonts}")
    if any(not any(a == b == "yes" for a, b in zip(line.split(), line.split()[1:]))
           for line in fonts.splitlines()[2:] if line.split()):
        raise RuntimeError(f"Every figure font must be embedded/subsetted:\n{fonts}")
    extracted = subprocess.check_output(["pdftotext", str(out), "-"], text=True)
    # TeX may encode ``fl`` as a searchable ligature, so validate invariant
    # words rather than requiring a particular Unicode normalization.
    for label in ("Seed 0", "threshold", "Mean development gain"):
        if label not in extracted:
            raise RuntimeError(f"Figure text is not searchable: missing {label!r}")
    print(out)


if __name__ == "__main__":
    main()
