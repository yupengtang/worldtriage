"""Generate the WorldTriage architecture overview as searchable Type-1 vector PDF."""
from pathlib import Path
import sys
import re
import subprocess

import matplotlib as mpl
mpl.use("pdf")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch


# Matplotlib's native TrueType PDF output uses CID/Identity-H, which the
# AAAI-27 kit forbids.  TeX renders Helvetica-compatible Nimbus Sans and math as
# embedded Type-1 text, keeping every call-out searchable and copyable.
mpl.rcParams.update({
    "text.usetex": True,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica"],
    "text.latex.preamble": r"\usepackage{helvet}\usepackage{amssymb}",
    "font.size": 10.25,
})

INK = "#263238"
ARROW = "#455a64"
BLUE = "#1565c0"
ORANGE = "#e56b00"
PURPLE = "#7b1fa2"
GREEN = "#2e7d32"
TEAL = "#00897b"


def rounded(ax, xy, width, height, face, edge, linewidth=0.9,
            radius=0.035, zorder=1):
    patch = FancyBboxPatch(
        xy, width, height,
        boxstyle=f"round,pad=0.018,rounding_size={radius}",
        facecolor=face, edgecolor=edge, linewidth=linewidth, zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def panel(ax, checks, xy, width, height, title, face, edge, title_color):
    patch = rounded(ax, xy, width, height, face, edge, linewidth=1.0,
                    radius=0.09, zorder=0)
    label = ax.text(
        xy[0] + 0.16, xy[1] + height - 0.22, title,
        ha="left", va="center", fontsize=10.4, weight="bold",
        color=title_color, zorder=5,
    )
    checks.append((patch, label))


def box(ax, checks, xy, width, height, text, face, edge=INK,
        fontsize=10.25, linewidth=0.9):
    patch = rounded(ax, xy, width, height, face, edge,
                    linewidth=linewidth, zorder=3)
    label = ax.text(
        xy[0] + width / 2, xy[1] + height / 2, text,
        ha="center", va="center", multialignment="center",
        linespacing=1.08, fontsize=fontsize, color=INK, zorder=4,
    )
    checks.append((patch, label))
    return patch


def straight_arrow(ax, start, end, color=ARROW, dashed=False, linewidth=1.0):
    patch = FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=9.0,
        linewidth=linewidth, color=color,
        linestyle="--" if dashed else "-", zorder=2,
    )
    ax.add_patch(patch)
    return patch


def ortho_arrow(ax, points, color=ARROW, dashed=False, linewidth=0.9):
    """Draw a square-corner polyline and a straight final arrow segment."""
    style = "--" if dashed else "-"
    if len(points) < 2:
        raise ValueError("an orthogonal arrow needs at least two points")
    for start, end in zip(points[:-2], points[1:-1]):
        ax.plot([start[0], end[0]], [start[1], end[1]],
                color=color, linestyle=style, linewidth=linewidth, zorder=2)
    straight_arrow(ax, points[-2], points[-1], color=color,
                   dashed=dashed, linewidth=linewidth)


def assert_text_inside_boxes(fig, checks, padding_px=2.0):
    """Fail generation if any module label crosses its containing box."""
    # Measuring does not rasterize the figure or require dvipng; the final
    # artifact is still emitted by the PDF backend as Type-1 vector text.
    renderer = RendererAgg(
        max(1, int(fig.bbox.width)), max(1, int(fig.bbox.height)), fig.dpi)
    for patch, label in checks:
        pb = patch.get_window_extent(renderer)
        tb = label.get_window_extent(renderer)
        if (tb.x0 < pb.x0 + padding_px or tb.x1 > pb.x1 - padding_px or
                tb.y0 < pb.y0 + padding_px or tb.y1 > pb.y1 - padding_px):
            raise RuntimeError(
                f"figure label escapes box: {label.get_text()!r}; "
                f"text={tb.bounds}, box={pb.bounds}")


def validate_pdf(path):
    fonts = subprocess.run(
        ["pdffonts", str(path)], text=True, capture_output=True, check=True,
    ).stdout
    for line in fonts.splitlines()[2:]:
        if not line.strip():
            continue
        if "Type 3" in line or "Identity-H" in line or re.search(r"\bCID\b", line):
            raise RuntimeError(f"noncompliant figure font: {line}")
        flags = re.search(
            r"\s+(yes|no)\s+(yes|no)\s+(yes|no)\s+\d+\s+\d+\s*$",
            line, re.IGNORECASE,
        )
        if flags and flags.group(1).lower() != "yes":
            raise RuntimeError(f"unembedded figure font: {line}")
    extracted = subprocess.run(
        ["pdftotext", str(path), "-"], text=True,
        capture_output=True, check=True,
    ).stdout
    for token in ("WORLDTRIAGE", "Event-level router", "Window-level router",
                  "exact identity", "Future"):
        if token not in extracted:
            raise RuntimeError(f"figure text is not copyable: missing {token!r}")


def main():
    fig, ax = plt.subplots(figsize=(7.25, 2.78))
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    checks = []

    # Three visually bounded phases emphasize that WorldTriage is a method wrapped
    # around a frozen world-model update, not an evaluation dashboard.
    panel(ax, checks, (0.03, 0.55), 3.48, 3.42,
          "1   WORLD-MODEL PASS", "#eef5fb", "#90a4ae", BLUE)
    panel(ax, checks, (3.68, 0.12), 4.94, 3.85,
          "2   WORLDTRIAGE: TYPED REPAIR", "#fff8e8", "#b0a07a", PURPLE)
    panel(ax, checks, (8.79, 0.55), 3.17, 3.42,
          "3   REPLAY + ROLLOUT", "#eef7ef", "#8caf91", GREEN)

    # Observations.
    events_box = rounded(ax, (0.20, 1.25), 1.27, 1.82,
                         "#ffffff", INK, zorder=3)
    events_title = ax.text(0.835, 2.82, r"\textbf{Events} $E$",
                           ha="center", va="center", fontsize=10.25,
                           color=INK, zorder=5)
    events_tuple = ax.text(0.835, 1.48, r"$(m_i,x_i,t_i)$",
                           ha="center", va="center", fontsize=10.25,
                           color=INK, zorder=5)
    checks.extend([(events_box, events_title), (events_box, events_tuple)])
    ax.plot([0.36, 1.30], [2.13, 2.13], color="#90a4ae", lw=0.8, zorder=4)
    for x, y, label, color in (
        (0.43, 2.34, "V", "#42a5f5"),
        (0.70, 2.04, "A", "#ffb74d"),
        (0.97, 2.34, "T", "#81c784"),
        (1.24, 2.04, "V", "#42a5f5"),
    ):
        ax.add_patch(Circle((x, y), 0.125, facecolor=color,
                            edgecolor="white", linewidth=0.7, zorder=5))
        ax.text(x, y, rf"\textbf{{{label}}}", ha="center", va="center",
                fontsize=10.25, color="white", zorder=6)

    box(ax, checks, (1.82, 1.25), 1.47, 1.82,
        r"Belief $\phi_i$" "\n" r"prior $b_i^-$" "\n"
        r"innovation" "\n" r"uncertainty" "\n" r"arrival $\Delta t_i$",
        "#e3f2fd", BLUE)
    straight_arrow(ax, (1.47, 2.16), (1.82, 2.16))

    # Two granularities, each coupled to the estimator appropriate for its type.
    box(ax, checks, (3.96, 2.35), 2.72, 0.92,
        r"\textbf{Event-level router}" "\n"
        r"noise: $p_i^N\geq\tau_N$" "\n" r"neighbor shrink $r_N$",
        "#fff0dc", ORANGE)
    box(ax, checks, (3.96, 1.10), 2.72, 1.00,
        r"\textbf{Window-level router}" "\n"
        r"conflict $(\hat m,\hat f)$: $p^C\geq\tau_C$" "\n"
        r"last-trusted $r_C$",
        "#f5e8f7", PURPLE)
    straight_arrow(ax, (3.29, 2.48), (3.96, 2.81), color=ORANGE)
    straight_arrow(ax, (3.29, 1.87), (3.96, 1.60), color=PURPLE)

    box(ax, checks, (7.15, 1.25), 1.19, 1.82,
        r"\textbf{Disjoint}" "\n" r"compose" "\n"
        r"$S_N\cap S_C$" "\n" r"$=\varnothing$",
        "#f5f7f8", "#455a64")
    straight_arrow(ax, (6.68, 2.81), (7.15, 2.60), color=ORANGE)
    straight_arrow(ax, (6.68, 1.60), (7.15, 1.75), color=PURPLE)

    # The abstention path uses square corners only.  It remains visually
    # separate from the two positive repair routes.
    box(ax, checks, (4.58, 0.32), 3.06, 0.53,
        r"Abstain / no anchor" "\n" r"exact identity: $\tilde E=E$",
        "#ffffff", "#78909c", fontsize=10.25, linewidth=0.8)
    ortho_arrow(ax, [(3.29, 1.35), (3.50, 1.35), (3.50, 0.585), (4.58, 0.585)],
                color="#78909c", dashed=True)

    box(ax, checks, (9.01, 1.25), 1.27, 1.82,
        r"\textbf{Belief}" "\n" r"replay" "\n"
        r"$U_\theta$" "\n" r"$\tilde E\mapsto\tilde b_T$",
        "#e4f3e6", GREEN)
    box(ax, checks, (10.51, 1.25), 1.25, 1.82,
        r"\textbf{Future}" "\n" r"rollout" "\n"
        r"$F_\theta^h$" "\n" r"$\tilde b_T\mapsto q_{T+h}$",
        "#e1f3f1", TEAL)
    straight_arrow(ax, (8.34, 2.16), (9.01, 2.16), color=GREEN)
    straight_arrow(ax, (10.28, 2.16), (10.51, 2.16), color=GREEN)
    ortho_arrow(ax, [(7.64, 0.585), (8.70, 0.585),
                     (8.70, 1.35), (9.01, 1.35)],
                color="#78909c", dashed=True)

    fig.subplots_adjust(left=0.004, right=0.996, top=0.995, bottom=0.005)
    assert_text_inside_boxes(fig, checks)

    out = Path(sys.argv[1])
    raw = out.with_name(out.stem + "_raw.pdf")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(raw, bbox_inches="tight", pad_inches=0.025)
    # Normalize to PDF 1.5 while retaining searchable embedded Type-1 fonts.
    subprocess.run([
        "gs", "-q", "-dNOPAUSE", "-dBATCH", "-dSAFER",
        "-sDEVICE=pdfwrite", "-dCompatibilityLevel=1.5",
        "-dAutoRotatePages=/None", f"-sOutputFile={out}", str(raw),
    ], check=True)
    raw.unlink()
    validate_pdf(out)
    print(out)


if __name__ == "__main__":
    main()
