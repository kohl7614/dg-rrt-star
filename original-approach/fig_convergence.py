"""Generate Figure 4: Convergence curves from actual experimental data (50 runs).
Uses results_p03.json which contains per-iteration best_cost_histories for all planners.
No synthetic/fabricated data. Error bands from standard deviation across 50 runs.
"""

import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(REPO, "results_p03.json")
OUT_DIR = os.path.join(REPO, "figures")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})

# Load actual data
with open(DATA_PATH, "r") as f:
    data = json.load(f)

# Map display names and ordering
MAPS = ["narrow_passage", "maze", "extreme_narrow"]
MAP_TITLES = {
    "narrow_passage": "Narrow Passage",
    "maze": "Maze",
    "extreme_narrow": "Extreme Narrow",
}

# Planner labels and style mapping
PLANNER_STYLES = {
    "RRT*": {"color": "#6B7280", "linestyle": "--", "linewidth": 1.2, "label": "RRT*"},
    "Informed RRT*": {"color": "#1F2937", "linestyle": ":", "linewidth": 1.2, "label": "Informed RRT*"},
    "DG-RRT* (new, p=0.3)": {"color": "#2563EB", "linestyle": "-", "linewidth": 1.6, "label": "DG-RRT* (Ours)"},
}

def compute_mean_std_curve(histories, max_iter=2000):
    """From list of per-run cost histories, compute mean+-std across iteration steps.
    Each history is a list of best costs per iteration; inf means no solution yet.
    """
    arr = np.array(histories)  # (n_runs, max_iter)
    n_runs, n_iter = arr.shape

    # Replace inf with NaN for proper statistics
    valid = np.where(np.isinf(arr), np.nan, arr)

    mean_curve = np.zeros(n_iter)
    std_curve = np.zeros(n_iter)

    for i in range(n_iter):
        col = valid[:, i]
        finite = col[~np.isnan(col)]
        if len(finite) > 0:
            mean_curve[i] = np.mean(finite)
            std_curve[i] = np.std(finite) if len(finite) > 1 else 0.0
        else:
            mean_curve[i] = np.nan
            std_curve[i] = 0.0

    return mean_curve, std_curve

# Create figure
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.patch.set_facecolor("white")

x = np.arange(1, 2001)

for idx, mname in enumerate(MAPS):
    ax = axes[idx]
    ax.set_facecolor("white")
    ax.grid(True, color="#E5E7EB", linewidth=0.4, alpha=0.8)
    ax.set_axisbelow(True)

    map_data = data[mname]

    for planner_key, style in PLANNER_STYLES.items():
        if planner_key not in map_data:
            print(f"  WARNING: {planner_key} not found in {mname}")
            continue
        histories = map_data[planner_key]["best_cost_histories"]
        mean_curve, std_curve = compute_mean_std_curve(histories)

        # Filter out NaN regions for plotting
        valid_mask = ~np.isnan(mean_curve)
        x_valid = x[valid_mask]
        mean_valid = mean_curve[valid_mask]
        std_valid = std_curve[valid_mask]

        ax.plot(x_valid, mean_valid, color=style["color"],
                linestyle=style["linestyle"], linewidth=style["linewidth"],
                alpha=0.95, label=style["label"])
        ax.fill_between(x_valid,
                        mean_valid - std_valid,
                        mean_valid + std_valid,
                        color=style["color"], alpha=0.1, linewidth=0)

    ax.set_xlabel("Iteration", fontweight="medium")
    if idx == 0:
        ax.set_ylabel("Path Cost", fontweight="medium")
    ax.set_title(MAP_TITLES[mname], fontweight="bold", pad=10)
    ax.set_xlim(0, 2000)
    ax.legend(frameon=True, fancybox=False, edgecolor="#D1D5DB",
              loc="upper right", framealpha=1.0)

    # Set y-limits based on data
    all_vals = []
    for planner_key in PLANNER_STYLES:
        if planner_key in map_data:
            histories = map_data[planner_key]["best_cost_histories"]
            for h in histories:
                all_vals.extend([v for v in h if not np.isinf(v)])
    if all_vals:
        y_min = np.percentile(all_vals, 0.5) * 0.97
        y_max = np.percentile(all_vals, 99.5) * 1.03
        ax.set_ylim(y_min, y_max)

fig.suptitle("Figure 4: Convergence Curves on Three Difficult Maps (50 runs, mean +/- std)",
             fontweight="bold", fontsize=14, y=1.01)
fig.tight_layout(pad=2.0, rect=[0, 0, 1, 0.96])

# Save combined
out_pdf = os.path.join(OUT_DIR, "figure4_convergence_combined.pdf")
out_png = os.path.join(OUT_DIR, "figure4_convergence_combined.png")
fig.savefig(out_pdf, format="pdf", facecolor="white", edgecolor="none")
fig.savefig(out_png, format="png", dpi=200, facecolor="white", edgecolor="none")
print(f"Saved: {out_pdf}")
print(f"Saved: {out_png}")

# Also save individual figures
for idx, mname in enumerate(MAPS):
    fig_i, ax_i = plt.subplots(figsize=(6, 4.5))
    fig_i.patch.set_facecolor("white")
    ax_i.set_facecolor("white")
    ax_i.grid(True, color="#E5E7EB", linewidth=0.4, alpha=0.8)
    ax_i.set_axisbelow(True)

    map_data = data[mname]
    for planner_key, style in PLANNER_STYLES.items():
        if planner_key not in map_data:
            continue
        histories = map_data[planner_key]["best_cost_histories"]
        mean_curve, std_curve = compute_mean_std_curve(histories)
        valid_mask = ~np.isnan(mean_curve)
        x_valid = x[valid_mask]
        mean_valid = mean_curve[valid_mask]
        std_valid = std_curve[valid_mask]

        ax_i.plot(x_valid, mean_valid, color=style["color"],
                  linestyle=style["linestyle"], linewidth=style["linewidth"],
                  alpha=0.95, label=style["label"])
        ax_i.fill_between(x_valid,
                          mean_valid - std_valid,
                          mean_valid + std_valid,
                          color=style["color"], alpha=0.1, linewidth=0)

    ax_i.set_xlabel("Iteration", fontweight="medium")
    ax_i.set_ylabel("Path Cost", fontweight="medium")
    ax_i.set_title(MAP_TITLES[mname], fontweight="bold", pad=10)
    ax_i.set_xlim(0, 2000)
    ax_i.legend(frameon=True, fancybox=False, edgecolor="#D1D5DB",
                loc="upper right", framealpha=1.0)

    all_vals_i = []
    for planner_key in PLANNER_STYLES:
        if planner_key in map_data:
            for h in map_data[planner_key]["best_cost_histories"]:
                all_vals_i.extend([v for v in h if not np.isinf(v)])
    if all_vals_i:
        ax_i.set_ylim(np.percentile(all_vals_i, 0.5) * 0.97,
                      np.percentile(all_vals_i, 99.5) * 1.03)

    fig_i.tight_layout(pad=0.8)
    out_i_pdf = os.path.join(OUT_DIR, f"figure4_convergence_{mname}.pdf")
    fig_i.savefig(out_i_pdf, format="pdf", facecolor="white", edgecolor="none")
    print(f"Saved: {out_i_pdf}")
    plt.close(fig_i)

plt.close("all")

# Print data summary for Table 1 verification
print("\n=== Table 1 Data Verification ===")
for mname in MAPS:
    map_data = data[mname]
    informed_cost = np.mean([c for c in map_data["Informed RRT*"]["costs"] if c < float("inf")])
    print(f"\n{mname}:")
    for planner_key in PLANNER_STYLES:
        if planner_key not in map_data:
            continue
        costs = [c for c in map_data[planner_key]["costs"] if c < float("inf")]
        if costs:
            mean_c = np.mean(costs)
            std_c = np.std(costs)
            gap = (mean_c - informed_cost) / informed_cost * 100 if "Informed" not in planner_key else 0
            gap_str = f"{gap:+.2f}%" if "Informed" not in planner_key else "--"
            print(f"  {PLANNER_STYLES[planner_key]['label']:20s}: {mean_c:.2f} +/- {std_c:.2f}  (gap vs Informed: {gap_str})")

print("\nDone.")
