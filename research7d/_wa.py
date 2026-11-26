p="analyze_ablation.py"
s=open(p,encoding="utf-8").read()
s=s.replace('''    from scipy.stats import wilcoxon as w
    _, pv = w([a[k] for k in keys], [b[k] for k in keys])
    return float(pv), len(keys)''',
'''    from scipy.stats import wilcoxon as w
    try:
        _, pv = w([a[k] for k in keys], [b[k] for k in keys])
        return float(pv), len(keys)
    except ValueError:
        # all paired differences are zero -> the two variants are identical
        return 1.0, len(keys)''')
open(p,"w",encoding="utf-8").write(s)
print("patched")
