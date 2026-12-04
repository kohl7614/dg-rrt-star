"""
Generate 32×32 academic-quality map schematics for DG-RRT* project.
Extracts real map definitions from the project code, upsamples to 32×32,
and renders with strict visual specifications.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

# ============================================================
# Step 1: Reproduce canonical 20×20 maps from project source
#          data/generate_training_data.py lines 60-106
# ============================================================

def _wall_h(m: np.ndarray, row: int, gap_col: int, gap_width: int):
    """Place a horizontal wall with a gap (exact project code)."""
    m[row, :gap_col] = True
    m[row, gap_col + gap_width:] = True

def build_20x20_maps():
    """Return dict of (20x20 bool array, start, goal) matching project code."""
    maps = {}

    # --- narrow_passage (lines 61-65) ---
    m1 = np.zeros((20, 20), dtype=bool)
    _wall_h(m1, row=5, gap_col=7, gap_width=3)
    _wall_h(m1, row=10, gap_col=12, gap_width=2)
    _wall_h(m1, row=15, gap_col=6, gap_width=3)
    maps["narrow_passage"] = (m1, (3.0, 2.0), (17.0, 18.0))

    # --- maze (lines 68-73) ---
    m2 = np.zeros((20, 20), dtype=bool)
    _wall_h(m2, row=3, gap_col=14, gap_width=3)
    _wall_h(m2, row=7, gap_col=3, gap_width=3)
    _wall_h(m2, row=11, gap_col=14, gap_width=3)
    _wall_h(m2, row=16, gap_col=5, gap_width=3)
    maps["maze"] = (m2, (2.0, 2.0), (18.0, 18.0))

    # --- extreme_narrow (lines 92-106) ---
    m3 = np.ones((20, 20), dtype=bool)
    ch_cols = [3, 6, 9, 12, 15, 17]
    for i, c in enumerate(ch_cols):
        if i % 2 == 0:
            for r in range(1, 19):
                m3[r, c] = False
        else:
            for r in range(18, 0, -1):
                m3[r, c] = False
    for c in range(ch_cols[0], ch_cols[-1] + 1):
        if c not in ch_cols:
            m3[1, c] = False
            m3[18, c] = False
    maps["extreme_narrow"] = (m3, (float(ch_cols[0]), 1.0),
                               (float(ch_cols[-1]), 18.0))

    return maps


# ============================================================
# Step 2: Upsample 20×20 → 32×32 (project's nearest-neighbor)
#          data_heatmap_3maps.py lines 116-124
# ============================================================

def upsample_map(m_20: np.ndarray, size: int = 32) -> np.ndarray:
    """Nearest-neighbour upsample 20×20 bool → size×size."""
    out = np.zeros((size, size), dtype=bool)
    for y in range(size):
        for x in range(size):
            src_y = min(int(y / size * 20), 19)
            src_x = min(int(x / size * 20), 19)
            out[y, x] = m_20[src_y, src_x]
    return out

def scale_coord(xy_20, scale=1.6):
    """Scale a (x, y) coordinate from 20×20 to 32×32 space.
       Coordinates in the project are world coords (0..20).
       For 32×32 grid we keep the same world space but more grid cells.
       Grid index: idx = int(coord * 32/20) = int(coord * 1.6)"""
    return (xy_20[0] * scale, xy_20[1] * scale)


# ============================================================
# Step 3: Draw with strict academic visual specifications
# ============================================================

# Visual specs
OBS_FILL = '#D1D5DB'       # light gray obstacle fill
OBS_EDGE = '#6B7280'       # dark gray obstacle edge
START_COLOR = '#22C55E'    # green start
GOAL_COLOR = '#EF4444'     # red goal

def draw_single_map(grid_32, start_32, goal_32, name, output_dir):
    """Draw one map with strict academic specifications."""
    size = grid_32.shape[0]  # 32

    # Create 1:1 square figure
    fig, ax = plt.subplots(figsize=(6, 6), dpi=100)
    ax.set_aspect('equal', adjustable='box')

    # Draw each cell individually for precise control
    for y in range(size):
        for x in range(size):
            if grid_32[y, x]:  # obstacle
                rect = plt.Rectangle(
                    (x, size - 1 - y), 1, 1,  # flip Y for image coords
                    facecolor=OBS_FILL, edgecolor=OBS_EDGE,
                    linewidth=0.5, zorder=2
                )
                ax.add_patch(rect)

    # Draw faint grid lines
    for i in range(size + 1):
        ax.axhline(i, color='#E5E7EB', linewidth=0.15, zorder=1)
        ax.axvline(i, color='#E5E7EB', linewidth=0.15, zorder=1)

    # Start point (green) — convert world coords to grid indices
    sx = start_32[0]
    sy = size - 1 - start_32[1]  # flip Y
    ax.scatter(sx, sy, c=START_COLOR, s=100, zorder=5, edgecolors='white',
               linewidth=1.0, label='Start')

    # Goal point (red)
    gx = goal_32[0]
    gy = size - 1 - goal_32[1]
    ax.scatter(gx, gy, c=GOAL_COLOR, s=100, zorder=5, edgecolors='white',
               linewidth=1.0, label='Goal')

    # "S" and "G" labels
    ax.annotate('S', (sx, sy - 1.0), ha='center', fontsize=8,
                color=START_COLOR, fontweight='bold', zorder=6)
    ax.annotate('G', (gx, gy - 1.0), ha='center', fontsize=8,
                color=GOAL_COLOR, fontweight='bold', zorder=6)

    # Legend (top-right outside, no frame, transparent)
    legend = ax.legend(
        loc='upper right',
        frameon=False,
        fontsize=9,
        handletextpad=0.5,
        markerscale=0.8,
        borderpad=0.3,
    )

    # Clean up axes
    ax.set_xlim(-0.5, size + 0.5)
    ax.set_ylim(-0.5, size + 0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.axis('off')

    # Remove all spines
    for spine in ax.spines.values():
        spine.set_visible(False)

    plt.tight_layout(pad=0.3)

    # Save PNG (300 dpi) first
    png_path = os.path.join(output_dir, f"{name}_map.png")
    fig.savefig(png_path, format='png', dpi=300, bbox_inches='tight',
                pad_inches=0.1, facecolor='white', edgecolor='none')
    # Save PDF
    pdf_path = os.path.join(output_dir, f"{name}_map.pdf")
    try:
        fig.savefig(pdf_path, format='pdf', bbox_inches='tight',
                    pad_inches=0.1, facecolor='white', edgecolor='none')
    except PermissionError:
        pdf_path = os.path.join(output_dir, f"{name}_map_temp.pdf")
        fig.savefig(pdf_path, format='pdf', bbox_inches='tight',
                    pad_inches=0.1, facecolor='white', edgecolor='none')

    plt.close(fig)
    return pdf_path, png_path


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    output_dir = r"C:\Users\kohl\dg_rrt_star\figures"
    os.makedirs(output_dir, exist_ok=True)

    print("Building 20×20 maps from project source...")
    maps_20 = build_20x20_maps()

    print(f"Upsampling to 32×32 and rendering...")
    for name, (grid_20, start_20, goal_20) in maps_20.items():
        # Upsample
        grid_32 = upsample_map(grid_20, size=32)
        start_32 = scale_coord(start_20, scale=1.6)
        goal_32 = scale_coord(goal_20, scale=1.6)

        # Draw
        pdf_p, png_p = draw_single_map(grid_32, start_32, goal_32, name, output_dir)

        obs_pct = np.sum(grid_32) / (32 * 32) * 100
        print(f"  {name}: {obs_pct:.0f}% obstacles, "
              f"start=({start_32[0]:.1f},{start_32[1]:.1f}), "
              f"goal=({goal_32[0]:.1f},{goal_32[1]:.1f})")
        print(f"    PDF: {pdf_p}")
        print(f"    PNG: {png_p}")

    print(f"\nDone! 6 files saved to: {output_dir}")
