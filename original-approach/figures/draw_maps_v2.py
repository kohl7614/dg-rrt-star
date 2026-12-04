"""
Generate 32×32 academic-quality map schematics — Branded Academic style.
Data sourced from project code: data/generate_training_data.py lines 60-106.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import os

# ============================================================
# Visual specs
# ============================================================
OBS_FILL   = '#003377'
OBS_EDGE   = '#002244'
START_COLOR = '#22C55E'
GOAL_COLOR  = '#EF4444'
GRID_COLOR  = '#F4F4F4'
CHANNEL_BG  = '#22C55E'  # used with alpha
BLACK       = '#000000'
WHITE       = '#FFFFFF'
GRAY        = '#888888'

# ============================================================
# STEP 1: Build 20x20 maps + gap metadata
# ============================================================
def _wall_h(m, row, gap_col, gap_width):
    m[row, :gap_col] = True
    m[row, gap_col + gap_width:] = True

def build_maps_with_gaps():
    """Return list of (name, grid_20, start, goal, gaps_20).
    gaps_20: list of (row_20, col_start_20, col_end_20) for channel highlights."""
    maps = []

    # --- narrow_passage ---
    m1 = np.zeros((20, 20), dtype=bool)
    gaps1 = []
    _wall_h(m1, 5, 7, 3);  gaps1.append((5, 7, 7+3))
    _wall_h(m1, 10, 12, 2); gaps1.append((10, 12, 12+2))
    _wall_h(m1, 15, 6, 3);  gaps1.append((15, 6, 6+3))
    maps.append(("narrow_passage", m1, (3.0, 2.0), (17.0, 18.0), gaps1))

    # --- maze ---
    m2 = np.zeros((20, 20), dtype=bool)
    gaps2 = []
    _wall_h(m2, 3, 14, 3);  gaps2.append((3, 14, 14+3))
    _wall_h(m2, 7, 3, 3);   gaps2.append((7, 3, 3+3))
    _wall_h(m2, 11, 14, 3); gaps2.append((11, 14, 14+3))
    _wall_h(m2, 16, 5, 3);  gaps2.append((16, 5, 5+3))
    maps.append(("maze", m2, (2.0, 2.0), (18.0, 18.0), gaps2))

    # --- extreme_narrow ---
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
    # Gaps = the vertical corridor columns
    gaps3 = [(r, c, c+1) for c in ch_cols for r in range(1, 19) if not m3[r, c]]
    maps.append(("extreme_narrow", m3, (float(ch_cols[0]), 1.0),
                 (float(ch_cols[-1]), 18.0), gaps3))

    return maps

# ============================================================
# STEP 2: Upsample 20x20 → 32x32
# ============================================================
def upsample_map(m_20, size=32):
    out = np.zeros((size, size), dtype=bool)
    for y in range(size):
        for x in range(size):
            src_y = min(int(y / size * 20), 19)
            src_x = min(int(x / size * 20), 19)
            out[y, x] = m_20[src_y, src_x]
    return out

def scale(val_20, scale=1.6):
    return val_20 * scale

def upsample_gap(row_20, col_start_20, col_end_20, size=32):
    """Upsample a gap region from 20x20 to 32x32 space.
    Returns (row_32_start, row_32_end, col_32_start, col_32_end) in grid coords."""
    sr = int(row_20 / 20 * size)
    er = sr + max(1, int(1.0 / 20 * size))
    sc = int(col_start_20 / 20 * size)
    ec = int(col_end_20 / 20 * size)
    return sr, er, sc, ec

# ============================================================
# STEP 3: Draw single map
# ============================================================
def draw_map(name, grid_32, start_32, goal_32, gaps_32, output_dir):
    """Draw one map with the Branded Academic style."""
    size = grid_32.shape[0]

    # Figure: square canvas, content fits within with margins
    FIG_SZ = 8
    fig = plt.figure(figsize=(FIG_SZ, FIG_SZ), dpi=100)
    fig.patch.set_facecolor('white')

    # Title — top margin
    title_ax = fig.add_axes([0.06, 0.92, 0.88, 0.05])
    title_ax.axis('off')
    title_ax.text(0.5, 0.5, f'{name}  (32×32 grid)',
                  ha='center', va='center', fontsize=10,
                  fontweight='bold', color='#003377')

    # Map grid — perfectly square area
    map_ax = fig.add_axes([0.06, 0.03, 0.88, 0.87])
    map_ax.set_aspect('equal', adjustable='box')
    map_ax.set_xlim(-0.5, size + 0.5)
    map_ax.set_ylim(-0.5, size + 0.5)

    # Draw free-space background
    map_ax.add_patch(plt.Rectangle((-0.5, -0.5), size+1, size+1,
                                    facecolor=WHITE, zorder=0))

    # Grid lines
    for i in range(size + 1):
        map_ax.axhline(i - 0.5, color=GRID_COLOR, linewidth=0.15, zorder=1)
        map_ax.axvline(i - 0.5, color=GRID_COLOR, linewidth=0.15, zorder=1)

    # Obstacles
    for y in range(size):
        for x in range(size):
            if grid_32[y, x]:
                gy = size - 1 - y  # flip Y
                rect = plt.Rectangle((x - 0.5, gy - 0.5), 1, 1,
                                      facecolor=OBS_FILL,
                                      edgecolor=OBS_EDGE,
                                      linewidth=0.5, zorder=3)
                map_ax.add_patch(rect)

    # Channel highlights
    for gap in gaps_32:
        sr, er, sc, ec = gap
        gy_start = size - 1 - (er - 1)  # flip Y
        rect = plt.Rectangle((sc - 0.5, gy_start - 0.5),
                              ec - sc, er - sr,
                              facecolor=START_COLOR, alpha=0.18,
                              edgecolor=START_COLOR, linewidth=0.8,
                              linestyle='--', zorder=4)
        map_ax.add_patch(rect)

    # Start marker — centered in grid cell
    sx_idx = start_32[0]
    sy_idx = size - 1 - start_32[1]  # flip Y
    sx_cell = int(sx_idx)
    sy_cell = int(sy_idx)
    # Center of cell: (cell_x + 0.5, cell_y + 0.5)
    cx_s = sx_cell + 0.5
    cy_s = sy_cell + 0.5
    ms = 0.35  # half-size of marker in grid units
    start_rect = FancyBboxPatch((cx_s - ms, cy_s - ms), ms*2, ms*2,
                                 boxstyle='round,pad=0.02',
                                 facecolor=START_COLOR,
                                 edgecolor='white', linewidth=1.5,
                                 zorder=6)
    map_ax.add_patch(start_rect)
    map_ax.text(cx_s, cy_s - 0.75, 'S', ha='center', fontsize=8,
                color=START_COLOR, fontweight='bold', zorder=7)

    # Goal marker
    gx_idx = goal_32[0]
    gy_idx = size - 1 - goal_32[1]
    gx_cell = int(gx_idx)
    gy_cell = int(gy_idx)
    cx_g = gx_cell + 0.5
    cy_g = gy_cell + 0.5
    goal_rect = FancyBboxPatch((cx_g - ms, cy_g - ms), ms*2, ms*2,
                                boxstyle='round,pad=0.02',
                                facecolor=GOAL_COLOR,
                                edgecolor='white', linewidth=1.5,
                                zorder=6)
    map_ax.add_patch(goal_rect)
    map_ax.text(cx_g, cy_g - 0.75, 'G', ha='center', fontsize=8,
                color=GOAL_COLOR, fontweight='bold', zorder=7)

    # Legend — top-left inside grid
    legend_items = [
        (OBS_FILL, 'Obstacle', OBS_FILL),
        (START_COLOR, 'Start', START_COLOR),
        (GOAL_COLOR, 'Goal', GOAL_COLOR),
    ]
    for i, (patch_color, label, text_color) in enumerate(legend_items):
        ly = size - 0.8 - i * 1.3
        # Color swatch
        sw = FancyBboxPatch((0.3, ly - 0.3), 0.6, 0.6,
                             boxstyle='round,pad=0.02',
                             facecolor=patch_color,
                             edgecolor='white' if patch_color != OBS_FILL else OBS_EDGE,
                             linewidth=0.8, zorder=8)
        map_ax.add_patch(sw)
        map_ax.text(1.2, ly, label, ha='left', va='center', fontsize=7,
                    color=text_color, fontweight='bold', zorder=8)

    # Clean up
    map_ax.set_xticks([])
    map_ax.set_yticks([])
    for spine in map_ax.spines.values():
        spine.set_visible(False)

    # Black border around grid only
    border = plt.Rectangle((-0.5, -0.5), size+1, size+1,
                            facecolor='none', edgecolor=BLACK,
                            linewidth=2.0, zorder=20)
    map_ax.add_patch(border)

    # ============================================================
    # Save
    # ============================================================
    pdf_path = os.path.join(output_dir, f"{name}_map.pdf")
    png_path = os.path.join(output_dir, f"{name}_map.png")

    fig.savefig(png_path, format='png', dpi=300, facecolor='white',
                edgecolor='none', bbox_inches=None, pad_inches=0.2)
    try:
        fig.savefig(pdf_path, format='pdf', facecolor='white',
                    edgecolor='none', bbox_inches=None, pad_inches=0.2)
    except PermissionError:
        pdf_path = os.path.join(output_dir, f"{name}_map_v2.pdf")
        fig.savefig(pdf_path, format='pdf', facecolor='white',
                    edgecolor='none', bbox_inches=None, pad_inches=0.2)

    plt.close(fig)
    return pdf_path, png_path

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    output_dir = r"C:\Users\kohl\dg_rrt_star\figures"
    os.makedirs(output_dir, exist_ok=True)

    print("Building 20×20 maps from project source...")
    maps_data = build_maps_with_gaps()

    print("Upsampling and rendering...")
    for name, grid_20, start_20, goal_20, gaps_20 in maps_data:
        grid_32 = upsample_map(grid_20)
        start_32 = (scale(start_20[0]), scale(start_20[1]))
        goal_32 = (scale(goal_20[0]), scale(goal_20[1]))

        # Upsample gaps
        gaps_32 = []
        if name == "extreme_narrow":
            # For extreme_narrow: highlight the vertical corridor columns
            ch_cols = [3, 6, 9, 12, 15, 17]
            for c in ch_cols:
                sc = int(c / 20 * 32)
                ec = sc + max(1, int(1.0 / 20 * 32))
                gaps_32.append((1, 31, sc, ec))
        else:
            for (r20, cs20, ce20) in gaps_20:
                sr, er, sc, ec = upsample_gap(r20, cs20, ce20)
                gaps_32.append((sr, er, sc, ec))

        pdf_p, png_p = draw_map(name, grid_32, start_32, goal_32, gaps_32, output_dir)

        obs_pct = np.sum(grid_32) / (32 * 32) * 100
        print(f"  {name}: {obs_pct:.0f}% obstacles")
        print(f"    PDF: {os.path.basename(pdf_p)}")
        print(f"    PNG: {os.path.basename(png_p)}")

    print(f"\nDone! 6 files in: {output_dir}")
