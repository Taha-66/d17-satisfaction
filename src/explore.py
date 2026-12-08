from pathlib import Path
import pandas as pd
from scipy.stats import spearmanr, kruskal
ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data/processed/d17_clean.csv")
items = ["ease", "find", "speed", "access", "success", "clarity", "trust"]
print("satisfaction mean %.2f sd %.2f median %.0f; satisfied(4-5)=%.1f%%" % (
    df.satisfaction.mean(), df.satisfaction.std(), df.satisfaction.median(), 100*df.satisfied.mean()))
print("\nSpearman with satisfaction (pairwise complete):")
for c in items + ["freq"]:
    d = df[[c, "satisfaction"]].dropna(); r, p = spearmanr(d[c], d.satisfaction)
    print(f"  {c:8s} rho={r:+.2f} p={p:.4f} n={len(d)}")
for g in ["freq", "operation"]:
    print(f"\nSatisfaction by {g}:")
    print(df.groupby(g).satisfaction.agg(["count", "mean"]).round(2).to_string())
    groups = [x.satisfaction.values for _, x in df.groupby(g) if len(x) >= 3]
    print("  Kruskal-Wallis p=%.3f (groups n>=3)" % kruskal(*groups).pvalue)
