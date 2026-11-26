p="analyze_ablation.py"
s=open(p,encoding="utf-8").read()
s=s.replace('''    txt = "\\n".join(out)''','''    # --- quality transfer: does prior quality predict the final cost? ----
    from scipy.stats import pearsonr, spearmanr
    own_ok = [r for r in by.get("tube_own", [])
              if r["success"] and r.get("prior_cost") and r.get("cost_short")]
    if len(own_ok) >= 20:
        pc = np.array([r["prior_cost"] for r in own_ok])
        fc = np.array([r["cost_short"] for r in own_ok])
        r_p = pearsonr(pc, fc)
        r_s = spearmanr(pc, fc)
        q = np.quantile(pc, [0.25, 0.5, 0.75])
        out.append("\\n## Quality transfer: does the prior's *quality* matter?\\n")
        out.append(f"n = {len(own_ok)} successful warm-start runs.  "
                   f"prior cost: {pc.mean():.2f} ± {pc.std():.2f} "
                   f"[{pc.min():.2f}, {pc.max():.2f}]\\n")
        out.append(f"- Pearson(prior, final) = **{r_p[0]:+.3f}** (p={r_p[1]:.2e})")
        out.append(f"- Spearman = **{r_s[0]:+.3f}** (p={r_s[1]:.2e})")
        slope, intercept = np.polyfit(pc, fc, 1)
        out.append(f"- linear fit: final ≈ {slope:.3f} × prior + {intercept:.2f} "
                   f"→ **only {slope*100:.0f}% of a prior's excess cost survives refinement**\\n")
        out.append("| prior quartile | n | prior cost | final cost |")
        out.append("|---|---|---|---|")
        for lo, hi, lab in ((0, q[0], "best 25%"), (q[0], q[1], "2nd"),
                            (q[1], q[2], "3rd"), (q[2], 1e9, "worst 25%")):
            m = (pc >= lo) & (pc < hi)
            out.append(f"| {lab} | {int(m.sum())} | {pc[m].mean():.2f} | "
                       f"{fc[m].mean():.2f} |")

    txt = "\\n".join(out)''')
s=s.replace('''    fig.savefig(os.path.join(FIGS, "prior_ablation.png"), dpi=150)''','''    fig.savefig(os.path.join(FIGS, "prior_ablation.png"), dpi=150)

    if len(own_ok) >= 20:
        fig2, ax = plt.subplots(figsize=(5.6, 4.2))
        ax.scatter(pc, fc, s=14, alpha=0.7, label="runs")
        xs = np.linspace(pc.min(), pc.max(), 50)
        ax.plot(xs, slope * xs + intercept, "r-", label=f"fit: {slope:.2f}x+{intercept:.1f}")
        ax.set_xlabel("prior path cost (rad)")
        ax.set_ylabel("final (shortened) path cost")
        ax.set_title(f"Quality transfer  r={r_p[0]:+.2f}")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig2.tight_layout()
        fig2.savefig(os.path.join(FIGS, "quality_transfer.png"), dpi=150)
        print("figure -> figures7d/quality_transfer.png")''')
open(p,"w",encoding="utf-8").write(s)
print("patched")
