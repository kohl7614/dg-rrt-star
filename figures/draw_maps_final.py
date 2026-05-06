"""
Generate 3 academic-quality 32×32 grid maps for DG-RRT*.
Data: data/generate_training_data.py lines 60-106.
Start/goal markers precisely centered at (col+0.5, row+0.5).
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

# ============================================================
# Color spec
# ============================================================
OBS_FILL   = '#E5E7EB'
OBS_EDGE   = '#4B5563'
FREE_BG    = '#FFFFFF'
GRID_LINE  = '#F3F4F6'
START_C    = '#22C55E'
GOAL_C     = '#EF4444'
WHITE      = '#FFFFFF'

OUTPUT_DIR = r'C:\Users\kohl\dg_rrt_star\figures'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# Step 1: Build 20×20 maps (exact project source)
# ============================================================
def _wall_h(m, row, gap_col, gap_width):
    m[row, :gap_col] = True
    m[row, gap_col + gap_width:] = True

def build_maps_20():
    maps = {}

    m1 = np.zeros((20, 20), dtype=bool)
    _wall_h(m1, 5, 7, 3)
    _wall_h(m1, 10, 12, 2)
    _wall_h(m1, 15, 6, 3)
    maps['narrow_passage'] = (m1, (3.0, 2.0), (17.0, 18.0))

    m2 = np.zeros((20, 20), dtype=bool)
    _wall_h(m2, 3, 14, 3)
    _wall_h(m2, 7, 3, 3)
    _wall_h(m2, 11, 14, 3)
    _wall_h(m2, 16, 5, 3)
    maps['maze'] = (m2, (2.0, 2.0), (18.0, 18.0))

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
    maps['extreme_narrow'] = (m3, (float(ch_cols[0]), 1.0),
                               (float(ch_cols[-1]), 18.0))
    return maps


# ============================================================
# Step 2: Upsample 20×20 → 32×32 (project nearest-neighbour)
# ============================================================
def upsample(m20, size=32):
    out = np.zeros((size, size), dtype=bool)
    for y in range(size):
        for x in range(size):
            sy = min(int(y / size * 20), 19)
            sx = min(int(x / size * 20), 19)
            out[y, x] = m20[sy, sx]
    return out


# ============================================================
# Step 3: Draw
# ============================================================
def draw_map(name, grid_32, start_world, goal_world):
    """
    grid_32 : 32×32 bool, True=obstacle.  grid_32[row][col].
    start_world, goal_world : (x, y) in 32-scale world coords.
    Grid index for a world coord = int(floor(coord)).
    Marker center = (col + 0.5, row + 0.5).
    """
    SZ = grid_32.shape[0]  # 32

    # Grid indices
    sc = int(np.floor(start_world[0]))
    sr = int(np.floor(start_world[1]))
    gc = int(np.floor(goal_world[0]))
    gr = int(np.floor(goal_world[1]))

    # Marker centers — locked to cell center
    sx_c = sc + 0.5
    sy_c = sr + 0.5
    gx_c = gc + 0.5
    gy_c = gr + 0.5

    # Figure — 1:1 square, 300 DPI
    fig, ax = plt.subplots(figsize=(6, 6), dpi=300)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlim(0, SZ)
    ax.set_ylim(0, SZ)

    # White background
    ax.add_patch(plt.Rectangle((0, 0), SZ, SZ, facecolor=FREE_BG,
                                edgecolor='none', zorder=0))

    # Grid lines (free-space reference)
    for i in range(1, SZ):
        ax.axhline(i, color=GRID_LINE, linewidth=0.3, zorder=1)
        ax.axvline(i, color=GRID_LINE, linewidth=0.3, zorder=1)

    # Obstacles — each cell drawn individually for crisp edges
    for row in range(SZ):
        for col in range(SZ):
            if grid_32[row, col]:
                rect = plt.Rectangle(
                    (col, row), 1, 1,
                    facecolor=OBS_FILL,
                    edgecolor=OBS_EDGE,
                    linewidth=1.0,
                    zorder=2,
                )
                ax.add_patch(rect)

    # Start marker — green solid circle, center of cell
    ax.scatter(sx_c, sy_c, c=START_C, s=150, zorder=5,
               edgecolors=WHITE, linewidths=1.0, label='Start')

    # "S" label above
    ax.annotate('S', (sx_c, sy_c - 1.1), ha='center', va='top',
                fontsize=7, color=START_C, fontweight='bold', zorder=6)

    # Goal marker — red solid circle, center of cell
    ax.scatter(gx_c, gy_c, c=GOAL_C, s=150, zorder=5,
               edgecolors=WHITE, linewidths=1.0, label='Goal')

    # "G" label above
    ax.annotate('G', (gx_c, gy_c - 1.1), ha='center', va='top',
                fontsize=7, color=GOAL_C, fontweight='bold', zorder=6)

    # Legend — bottom-right, no frame, transparent
    legend = ax.legend(
        loc='lower right',
        frameon=False,
        fontsize=10,
        handletextpad=0.4,
        markerscale=0.9,
        borderpad=0.3,
        labelspacing=0.3,
    )

    # Remove axes
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    plt.tight_layout(pad=0.3)

    # Save
    base = os.path.join(OUTPUT_DIR, f'{name}_map_optimized')
    fig.savefig(f'{base}.pdf', format='pdf', bbox_inches='tight',
                pad_inches=0.1, facecolor='white', edgecolor='none')
    fig.savefig(f'{base}.png', format='png', dpi=300, bbox_inches='tight',
                pad_inches=0.1, facecolor='white', edgecolor='none')
    plt.close(fig)

    return f'{base}.pdf', f'{base}.png'


# ============================================================
# Main
# ============================================================
if __name__ == '__main__':
    maps_20 = build_maps_20()
    print('Generating 3 academic maps...')
    for name, (g20, s20, g20_) in maps_20.items():
        g32 = upsample(g20)
        s32 = (s20[0] * 1.6, s20[1] * 1.6)
        g32_ = (g20_[0] * 1.6, g20_[1] * 1.6)
        pdf, png = draw_map(name, g32, s32, g32_)
        obs_pct = np.sum(g32) / (32 * 32) * 100
        print(f'  {name}: {obs_pct:.0f}% obs  start=({s32[0]:.1f},{s32[1]:.1f})→cell({int(s32[0])},{int(s32[1])})  goal=({g32_[0]:.1f},{g32_[1]:.1f})→cell({int(g32_[0])},{int(g32_[1])})')
        print(f'    PDF: {os.path.basename(pdf)}')
        print(f'    PNG: {os.path.basename(png)}')
    print(f'\nDone. 6 files in {OUTPUT_DIR}')
