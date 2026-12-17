#!/usr/bin/env python3
"""Generate exact 1:1 physical-scale vector A4 ChArUco calibration boards for Unitree G1 hand mounting.

Matches OpenCV 4.7+ / 5.x default CharucoBoard layout (legacy=False):
  - Square (row=0, col=0) at top-left is BLACK.
  - White squares ((row + col) % 2 == 1) hold sequential DICT_4X4_50 markers in row-major order.

Output:
  g1_hand_charuco_boards_A4.pdf (2 pages, exact A4 210x297 mm, 100% vector, 1:1 physical scale):
    Page 1 (Recommended): 5x5, square=20.0 mm, marker=15.0 mm, pattern=100x100 mm, cut=110x110 mm
    Page 2 (Compact):     4x4, square=18.0 mm, marker=13.5 mm, pattern=72x72 mm,   cut=82x82 mm
"""

from __future__ import annotations

from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
import numpy as np

A4_W_MM = 210.0
A4_H_MM = 297.0
MM_PER_INCH = 25.4


def get_marker_bits(aruco_dict, marker_id: int) -> np.ndarray:
    """Return exact 6x6 uint8 matrix (0=black, 255=white) for a 4x4 marker with 1-bit border."""
    if hasattr(cv2.aruco, "generateImageMarker"):
        return cv2.aruco.generateImageMarker(aruco_dict, marker_id, 6, borderBits=1)
    return cv2.aruco.drawMarker(aruco_dict, marker_id, 6, borderBits=1)


def draw_vector_charuco(
    ax: plt.Axes,
    x0: float,
    y0: float,
    squares_x: int,
    squares_y: int,
    square_mm: float,
    marker_mm: float,
    dict_id: int = cv2.aruco.DICT_4X4_50,
) -> None:
    """Draw a razor-sharp pure vector OpenCV 5.x (legacy=False) ChArUco board in mm coordinates."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
    pattern_h = squares_y * square_mm
    y_top = y0 + pattern_h
    pad_mm = (square_mm - marker_mm) / 2.0
    bit_mm = marker_mm / 6.0

    # Pure white background under the pattern
    ax.add_patch(
        Rectangle(
            (x0, y0),
            squares_x * square_mm,
            pattern_h,
            facecolor="#FFFFFF",
            edgecolor="none",
            zorder=1,
        )
    )

    marker_id = 0
    for r in range(squares_y):
        for c in range(squares_x):
            sq_x = x0 + c * square_mm
            sq_y_bottom = y_top - (r + 1) * square_mm
            if (r + c) % 2 == 0:
                ax.add_patch(
                    Rectangle(
                        (sq_x, sq_y_bottom),
                        square_mm,
                        square_mm,
                        facecolor="#000000",
                        edgecolor="none",
                        linewidth=0.0,
                        antialiased=False,
                        zorder=2,
                    )
                )
            else:
                bits = get_marker_bits(aruco_dict, marker_id)
                mk_x0 = sq_x + pad_mm
                mk_y_top = sq_y_bottom + square_mm - pad_mm
                # Draw black border as a solid outer square, then white interior, then black interior bits,
                # or draw each black bit with a tiny 0.03 mm overlap strictly inside adjacent black bits.
                for br in range(6):
                    # Merge contiguous horizontal black runs to prevent any subpixel seam hairlines
                    bc = 0
                    while bc < 6:
                        if bits[br, bc] == 0:
                            bc_end = bc + 1
                            while bc_end < 6 and bits[br, bc_end] == 0:
                                bc_end += 1
                            bx = mk_x0 + bc * bit_mm
                            bw = (bc_end - bc) * bit_mm
                            by = mk_y_top - (br + 1) * bit_mm
                            # Small vertical overlap only when cell below is also black
                            overlap_down = 0.04 if (br + 1 < 6 and np.all(bits[br + 1, bc:bc_end] == 0)) else 0.0
                            ax.add_patch(
                                Rectangle(
                                    (bx, by - overlap_down),
                                    bw,
                                    bit_mm + overlap_down,
                                    facecolor="#000000",
                                    edgecolor="none",
                                    linewidth=0.0,
                                    antialiased=False,
                                    zorder=2,
                                )
                            )
                            bc = bc_end
                        else:
                            bc += 1
                marker_id += 1


def draw_a4_page(
    pdf: PdfPages,
    *,
    title: str,
    subtitle: str,
    squares_x: int,
    squares_y: int,
    square_mm: float,
    marker_mm: float,
    quiet_mm: float = 5.0,
) -> None:
    pattern_w = squares_x * square_mm
    pattern_h = squares_y * square_mm
    cut_w = pattern_w + 2.0 * quiet_mm
    cut_h = pattern_h + 2.0 * quiet_mm

    fig = plt.figure(figsize=(A4_W_MM / MM_PER_INCH, A4_H_MM / MM_PER_INCH))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, A4_W_MM)
    ax.set_ylim(0.0, A4_H_MM)
    ax.set_aspect("equal")
    ax.axis("off")

    # Header (comfortably within A4 margins)
    ax.text(A4_W_MM / 2, 276.0, title, ha="center", va="center", fontsize=12.5, fontweight="bold", color="#111111")
    ax.text(A4_W_MM / 2, 267.5, subtitle, ha="center", va="center", fontsize=9.5, color="#333333")

    spec_lines = [
        f"Pattern: ChArUco {squares_x}x{squares_y}  |  Dict: DICT_4X4_50  |  OpenCV legacy=False (top-left black)",
        f"Square = {square_mm:.1f} mm  |  Marker = {marker_mm:.1f} mm  |  "
        f"Pattern = {pattern_w:.0f} x {pattern_h:.0f} mm  |  Cut = {cut_w:.0f} x {cut_h:.0f} mm",
        "PRINT AT 100% / ACTUAL SIZE (NO SCALING) - Check 100 mm ruler below after printing!",
    ]
    for i, line in enumerate(spec_lines):
        color = "#B91C1C" if i == 2 else "#222222"
        weight = "bold" if i == 2 else "normal"
        ax.text(A4_W_MM / 2, 256.0 - i * 6.5, line, ha="center", va="center", fontsize=8.8, color=color, fontweight=weight)

    # Center board in the middle of A4
    cx, cy = A4_W_MM / 2.0, 155.0
    x0 = cx - pattern_w / 2.0
    y0 = cy - pattern_h / 2.0
    cut_x0 = cx - cut_w / 2.0
    cut_y0 = cy - cut_h / 2.0

    draw_vector_charuco(ax, x0, y0, squares_x, squares_y, square_mm, marker_mm)

    # Dashed cut box
    ax.add_patch(
        Rectangle(
            (cut_x0, cut_y0),
            cut_w,
            cut_h,
            fill=False,
            edgecolor="#666666",
            linewidth=0.6,
            linestyle=(0, (4, 3)),
            zorder=3,
        )
    )

    # Corner crop marks outside cut box
    mark_gap = 2.0
    mark_len = 6.0
    for sx, x_edge in [(-1, cut_x0), (1, cut_x0 + cut_w)]:
        for sy, y_edge in [(-1, cut_y0), (1, cut_y0 + cut_h)]:
            ax.plot([x_edge + sx * mark_gap, x_edge + sx * (mark_gap + mark_len)], [y_edge, y_edge], color="#222222", lw=0.7)
            ax.plot([x_edge, x_edge], [y_edge + sy * mark_gap, y_edge + sy * (mark_gap + mark_len)], color="#222222", lw=0.7)

    # Caption placed cleanly below crop marks (cut_y0 - 11.5 mm)
    ax.text(
        cx,
        cut_y0 - 11.5,
        f"Cut along dashed box ({cut_w:.0f} x {cut_h:.0f} mm) & glue flat onto rigid card/acrylic\n"
        f"ChArUco {squares_x}x{squares_y}  |  sq = {square_mm:.1f} mm  |  mk = {marker_mm:.1f} mm  |  DICT_4X4_50",
        ha="center",
        va="top",
        fontsize=8.3,
        color="#444444",
        linespacing=1.45,
    )

    # Exact 100.0 mm verification ruler
    ruler_x0 = (A4_W_MM - 100.0) / 2.0
    ruler_y = 48.0
    ax.plot([ruler_x0, ruler_x0 + 100.0], [ruler_y, ruler_y], color="#111111", lw=1.2)
    for mm in range(0, 101, 1):
        if mm % 10 == 0:
            tick, lw = 6.0, 1.0
        elif mm % 5 == 0:
            tick, lw = 4.0, 0.7
        else:
            tick, lw = 2.2, 0.45
        ax.plot([ruler_x0 + mm, ruler_x0 + mm], [ruler_y, ruler_y + tick], color="#111111", lw=lw)
        if mm % 20 == 0:
            ax.text(ruler_x0 + mm, ruler_y - 3.5, f"{mm}", ha="center", va="top", fontsize=8.3, color="#111111")
    ax.text(
        A4_W_MM / 2.0,
        ruler_y + 9.5,
        "100.0 mm Verification Scale (measure after printing; must equal 10.0 cm +/- 0.2 mm)",
        ha="center",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
        color="#111111",
    )

    # Mounting tips neatly wrapped inside margins
    tips = (
        "Mounting Tips:\n"
        "1) Glue full back onto flat rigid cardboard / acrylic / foamboard (zero curl).\n"
        "2) Tape firmly onto G1 right palm or back-of-hand (zero wobble while posing).\n"
        "3) Keep the 5 mm white border intact around the outer black squares."
    )
    ax.text(A4_W_MM / 2.0, 22.0, tips, ha="center", va="center", fontsize=8.0, color="#444444", linespacing=1.45)

    pdf.savefig(fig)
    plt.close(fig)


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    pdf_path = out_dir / "g1_hand_charuco_boards_A4.pdf"
    with PdfPages(pdf_path) as pdf:
        draw_a4_page(
            pdf,
            title="G1 Chest Camera Hand-Eye Calibration (Page 1 - Recommended)",
            subtitle="Standard Hand-Mount: 100 x 100 mm pattern (110 x 110 mm cut) | 16 corners, 12 markers",
            squares_x=5,
            squares_y=5,
            square_mm=20.0,
            marker_mm=15.0,
            quiet_mm=5.0,
        )
        draw_a4_page(
            pdf,
            title="G1 Chest Camera Hand-Eye Calibration (Page 2 - Compact Palm)",
            subtitle="Compact Palm-Fit: 72 x 72 mm pattern (82 x 82 mm cut) | 9 corners, 8 markers",
            squares_x=4,
            squares_y=4,
            square_mm=18.0,
            marker_mm=13.5,
            quiet_mm=5.0,
        )
    print(f"Wrote {pdf_path} ({pdf_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
