"""Strict-protocol evidence figure for the WorldTriage paper.

Every plotted value is read from a summary JSON (paired summaries and the strict summary); nothing is typed in by hand.
(a) model-mean conflict risk gain with 95% video-cluster intervals across
    settings; (b) seed-0 mechanism controls on the same corrupted batches.
"""
from pathlib import Path
import json
import os
import subprocess
import sys

import matplotlib as mpl
mpl.use("pdf")
import matplotlib.pyplot as plt
import numpy as np

RB = Path(os.environ.get("WORLDTRIAGE_RESULTS", "results"))

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica"],
    "font.size": 9.1, "axes.labelsize": 9.1, "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0, "text.usetex": True,
    "text.latex.preamble": r"\usepackage{helvet}\usepackage{amssymb}",
})
INK, GRID = "#263238", "#cfd8dc"
EPIC, AVE, WT, CONTROL = "#1565c0", "#e56b00", "#2e7d32", "#78909c"


def load(path):
    return json.loads(Path(path).read_text())


def paired_mean(name, group, family, operator="typed"):
    data = load(RB / name)["groups"][group]["seed_averaged_video_bootstrap"][family]
    return data["gain_over_identity"][operator]["risk"]


def paired_seed(name, group, family, seed, operator="typed"):
    data = load(RB / name)["groups"][group]["family_seed_aggregates"][family]
    return data[f"gain_over_identity.{operator}.risk"]["per_seed_point_and_95ci"][str(seed)]


def strict_mean(summary, group, family):
    return summary["groups"][group]["families"][family]["seed_averaged"]["gain_over_identity"]["typed"]["risk"]


def strict_seed(summary, group, family, seed=0):
    return summary["groups"][group]["families"][family]["per_seed"][str(seed)]["gain_over_identity"]["typed"]["risk"]


def interval(ax, y, triple, color, marker="o"):
    mean, low, high = triple
    ax.errorbar(mean, y, xerr=np.array([[mean - low], [high - mean]]), fmt=marker,
                ms=4.5, mfc=color, mec=color, mew=0.9, ecolor=color,
                elinewidth=1.25, capsize=2.2, capthick=1.0, zorder=4)


def style_axis(ax):
    ax.axvline(0, color="#90a4ae", lw=0.9, ls=(0, (2.2, 2.2)), zorder=1)
    ax.grid(axis="x", color=GRID, lw=0.55, alpha=0.65, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, colors=INK)
    ax.tick_params(axis="x", length=2.5, colors=INK)
    ax.set_axisbelow(True)


def main():
    strict = load(sys.argv[1])
    out = Path(sys.argv[2])
    settings = [
        ("EPIC conflict", paired_mean("summary_epic.json", "epic:causal", "conflict"), EPIC),
        ("EPIC joint", paired_mean("summary_epic.json", "epic:causal", "joint"), EPIC),
        ("Suffix 0.375", paired_mean("summary_offgrid0375.json",
                                       "offgrid_suffix_control:epic:causal:fraction=0.375", "conflict"), EPIC),
        ("Suffix 0.625", paired_mean("summary_offgrid0625.json",
                                       "offgrid_suffix_control:epic:causal:fraction=0.625", "conflict"), EPIC),
        ("Ordered donor", strict_mean(strict, "ood2", "conflict_coherent"), EPIC),
        ("Posterior mean", strict_mean(strict, "meanprop", "conflict"), EPIC),
        ("Transformer enc.", paired_mean("summary_receivers.json",
                                           "cross_encoder_payload_transfer:epic:causal", "conflict"), EPIC),
        ("AVE conflict", paired_mean("summary_ave.json", "ave:causal", "conflict"), AVE),
        ("AVE joint", paired_mean("summary_ave.json", "ave:causal", "joint"), AVE),
    ]
    controls = [
        ("Pointwise", strict_seed(strict, "pointwise", "conflict"), CONTROL, "o"),
        ("Mean-score suffix", strict_seed(strict, "structured", "conflict"), CONTROL, "o"),
        ("Payload window", strict_seed(strict, "payload", "conflict"), CONTROL, "o"),
        ("Event Transformer", strict_seed(strict, "sequence", "conflict"), CONTROL, "o"),
        ("WorldTriage", paired_seed("summary_epic.json", "epic:causal", "conflict", 0), WT, "D"),
        ("Swap estimators", paired_seed("summary_epic.json", "epic:causal", "conflict", 0, "swapped"),
         "#c62828", "X"),
    ]
    record = {"panel_a": {k: v for k, v, _ in settings}, "panel_b": {k: v for k, v, _, _ in controls}}
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.15, 2.45), gridspec_kw={"width_ratios": [1.0, 1.0]})
    ypos = np.arange(len(settings))[::-1]
    for y, (_, triple, color) in zip(ypos, settings):
        interval(left, y, triple, color)
    left.set_yticks(ypos, [r[0] for r in settings])
    left.set_xlabel(r"Model-mean risk gain (nats) $\uparrow$")
    left.set_title("(a) The gain across settings", loc="left", pad=5, color=INK,
                   fontweight="bold", fontsize=9.4)
    style_axis(left)
    ypos = np.arange(len(controls))[::-1]
    right.axhspan(3.5, 5.5, color="#eceff1", alpha=0.78, zorder=-1)
    right.axhspan(1.5, 3.5, color="#e3f2fd", alpha=0.55, zorder=-1)
    right.axhspan(-0.5, 1.5, color="#e8f5e9", alpha=0.55, zorder=-1)
    for y, (_, triple, color, marker) in zip(ypos, controls):
        interval(right, y, triple, color, marker)
    right.set_yticks(ypos, [r[0] for r in controls])
    right.set_xlabel(r"Conflict risk gain, seed 0 (nats) $\uparrow$")
    right.set_title("(b) What the gain requires", loc="left", pad=5, color=INK,
                    fontweight="bold", fontsize=9.4)
    style_axis(right)
    fig.subplots_adjust(left=0.135, right=0.995, bottom=0.2, top=0.88, wspace=0.62)
    raw = out.with_name(out.stem + "_raw.pdf")
    fig.savefig(raw, bbox_inches="tight", pad_inches=0.02)
    subprocess.run(["gs", "-q", "-dNOPAUSE", "-dBATCH", "-dSAFER", "-sDEVICE=pdfwrite",
                    "-dCompatibilityLevel=1.5", "-dAutoRotatePages=/None",
                    f"-sOutputFile={out}", str(raw)], check=True)
    raw.unlink()
    fonts = subprocess.check_output(["pdffonts", str(out)], text=True)
    if any(token in fonts for token in ("Type 3", "CID", "Identity-H")):
        raise RuntimeError(fonts)
    out.with_suffix(".values.json").write_text(json.dumps(record, indent=1))
    print(out)


if __name__ == "__main__":
    main()
