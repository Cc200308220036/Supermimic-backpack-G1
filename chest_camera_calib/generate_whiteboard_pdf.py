#!/usr/bin/env python3
"""Generate exact 1:1 physical-scale vector A4 ChArUco board for Dual-Camera Whiteboard Calibration.

Print 2 copies at 100% / Actual Size:
  - Tape one copy HIGH on the vertical whiteboard (visible to chest_camera :55558)
  - Tape one copy LOW  on the vertical whiteboard (visible to head_camera  :55555)
Align vertically using the top/bottom centerline ticks, and measure the vertical distance dy_mm
between the top black edges of the two grids (= gap between grids + 180.0 mm).

Spec: ChArUco 5x5, square = 36.0 mm, marker = 27.0 mm, DICT_4X4_50, OpenCV legacy=False (top-left black).
Active pattern size: 180.0 x 180.0 mm.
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
    if hasattr(cv2.aruco, "generateImageMarker"):
        return cv2.aruco.generateImageMarker(aruco_dict, marker_id, 6, borderBits=1)
    return cv2.aruco.drawMarker(aruco_dict, marker_id, 6, borderBits=1)


def draw_vector_charuco(
    ax: plt.Axes,
    x0: float,
    y0: float,
    squares_x: int = 5,
    squares_y: int = 5,
    square_mm: float = 36.0,
    marker_mm: float = 27.0,
    dict_id: int = cv2.aruco.DICT_4X4_50,
) -> None:
    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
    pattern_h = squares_y * square_mm
    y_top = y0 + pattern_h
    pad_mm = (square_mm - marker_mm) / 2.0
    bit_mm = marker_mm / 6.0

    ax.add_patch(Rectangle((x0, y0), squares_x * square_mm, pattern_h, facecolor="#FFFFFF", edgecolor="none", zorder=1))

    marker_id = 0
    for r in range(squares_y):
        for c in range(squares_x):
            sq_x = x0 + c * square_mm
            sq_y_bottom = y_top - (r + 1) * square_mm
            if (r + c) % 2 == 0:
                ax.add_patch(
                    Rectangle(
                        (sq_x, sq_y_bottom), square_mm, square_mm,
                        facecolor="#000000", edgecolor="none", linewidth=0.0, antialiased=False, zorder=2,
                    )
                )
            else:
                bits = get_marker_bits(aruco_dict, marker_id)
                mk_x0 = sq_x + pad_mm
                mk_y_top = sq_y_bottom + square_mm - pad_mm
                for br in range(6):
                    bc = 0
                    while bc < 6:
                        if bits[br, bc] == 0:
                            bc_end = bc + 1
                            while bc_end < 6 and bits[br, bc_end] == 0:
                                bc_end += 1
                            bx = mk_x0 + bc * bit_mm
                            bw = (bc_end - bc) * bit_mm
                            by = mk_y_top - (br + 1) * bit_mm
                            overlap_down = 0.05 if (br + 1 < 6 and np.all(bits[br + 1, bc:bc_end] == 0)) else 0.0
                            ax.add_patch(
                                Rectangle(
                                    (bx, by - overlap_down), bw, bit_mm + overlap_down,
                                    facecolor="#000000", edgecolor="none", linewidth=0.0, antialiased=False, zorder=2,
                                )
                            )
                            bc = bc_end
                        else:
                            bc += 1
                marker_id += 1


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    pdf_path = out_dir / "g1_whiteboard_charuco_A4.pdf"

    sq_mm = 36.0
    mk_mm = 27.0
    pat_mm = 5 * sq_mm  # 180.0 mm

    fig = plt.figure(figsize=(A4_W_MM / MM_PER_INCH, A4_H_MM / MM_PER_INCH))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, A4_W_MM)
    ax.set_ylim(0.0, A4_H_MM)
    ax.set_aspect("equal")
    ax.axis("off")

    cx, cy = A4_W_MM / 2.0, 158.0
    x0 = cx - pat_mm / 2.0   # 15.0 mm
    y0 = cy - pat_mm / 2.0   # 68.0 mm
    y_top = y0 + pat_mm      # 248.0 mm

    # Header
    ax.text(cx, 282.0, "G1 Dual-Camera Whiteboard ChArUco Board (Print 2 Copies @ 100%)",
            ha="center", va="center", fontsize=12.0, fontweight="bold", color="#111111")
    ax.text(cx, 273.5, "ChArUco 5x5 | DICT_4X4_50 | legacy=False | Square = 36.0 mm | Marker = 27.0 mm | Grid = 180 x 180 mm",
            ha="center", va="center", fontsize=8.5, color="#222222")
    ax.text(cx, 266.0, "PRINT AT 100% / ACTUAL SIZE (NO SCALING) - Check 100 mm ruler below before taping!",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color="#B91C1C")

    # Board
    draw_vector_charuco(ax, x0, y0, 5, 5, sq_mm, mk_mm)

    # Top & bottom centerline & left-edge alignment ticks (outside pattern, zero interference)
    for y_start, y_end in [(y_top + 3.0, y_top + 11.0), (y0 - 11.0, y0 - 3.0)]:
        ax.plot([cx, cx], [y_start, y_end], color="#2563EB", lw=1.0)
        ax.plot([x0, x0], [y_start, y_end], color="#64748B", lw=0.8, linestyle="--")
    ax.text(cx + 2.5, y_top + 7.0, "CENTER", ha="left", va="center", fontsize=7.2, color="#2563EB")
    ax.text(x0 + 2.0, y_top + 7.0, "ORIGIN X=0", ha="left", va="center", fontsize=7.2, color="#64748B")

    # Measurement hint right below bottom ticks
    ax.text(
        cx, y0 - 15.0,
        "Mount TOP & BOTTOM sheets upright and vertically aligned on a flat whiteboard.\n"
        "Measure vertical distance dy_mm from TOP grid top-edge to BOTTOM grid top-edge (= white gap + 180 mm).",
        ha="center", va="top", fontsize=8.2, color="#333333", linespacing=1.4,
    )

    # 100.0 mm verification ruler
    ruler_x0 = (A4_W_MM - 100.0) / 2.0
    ruler_y = 26.0
    ax.plot([ruler_x0, ruler_x0 + 100.0], [ruler_y, ruler_y], color="#111111", lw=1.2)
    for mm in range(0, 101, 1):
        tick, lw = (6.0, 1.0) if mm % 10 == 0 else ((4.0, 0.7) if mm % 5 == 0 else (2.2, 0.45))
        ax.plot([ruler_x0 + mm, ruler_x0 + mm], [ruler_y, ruler_y + tick], color="#111111", lw=lw)
        if mm % 20 == 0:
            ax.text(ruler_x0 + mm, ruler_y - 3.0, f"{mm}", ha="center", va="top", fontsize=8.0, color="#111111")
    ax.text(cx, ruler_y + 8.5, "100.0 mm Verification Scale (must equal 10.0 cm +/- 0.2 mm)",
            ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#111111")

    with PdfPages(pdf_path) as pdf:
        pdf.savefig(fig)
    plt.close(fig)
    print(f"Wrote {pdf_path} ({pdf_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
