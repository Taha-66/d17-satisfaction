"""Figures for the compte rendu: figures 1-2 from the anonymised dataset only,
figure 4 from the saved logistic model (models/d17_model.joblib)."""
from pathlib import Path
import joblib, pandas as pd, matplotlib, matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data/processed/d17_clean.csv")
out = ROOT / "reports/figures"; out.mkdir(parents=True, exist_ok=True)
NAVY, GREY, RED = "#1F3A5F", "#9AA5B1", "#B03A2E"
lab = {"satisfaction": "Satisfaction", "speed": "Rapidité", "trust": "Confiance", "clarity": "Clarté",
       "find": "Trouver fonction", "ease": "Facilité", "access": "Accès", "success": "Opér. abouties", "freq": "Fréquence"}
fr = lambda x, d=2: f"{x:.{d}f}".replace(".", ",")
n = len(df)

# Figure 1 - distribution of overall satisfaction
c = df.satisfaction.value_counts().reindex([1, 2, 3, 4, 5], fill_value=0)
fig, ax = plt.subplots(figsize=(6, 3.4))
bars = ax.bar(c.index, c.values, color=[GREY]*3 + [NAVY]*2)
ax.bar_label(bars)
ax.set_xlabel("Satisfaction globale (1 = très insatisfait, 5 = très satisfait)"); ax.set_ylabel("Répondants")
ax.set_title(f"Distribution de la satisfaction (n = {n})", fontsize=11)
ax.legend(handles=[Patch(color=GREY, label=f"Non satisfait (1–3) : {int(c[[1, 2, 3]].sum())}"),
                   Patch(color=NAVY, label=f"Satisfait (4–5) : {int(c[[4, 5]].sum())}")],
          frameon=False, loc="upper left", fontsize=8)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(out / "hist_satisfaction.png", dpi=200); plt.close(fig)

# Figure 2 - Spearman matrix (pairwise complete observations)
cols = ["satisfaction", "speed", "trust", "clarity", "find", "ease", "access", "success", "freq"]
m = df[cols].corr(method="spearman")
fig, ax = plt.subplots(figsize=(6.2, 5.2))
im = ax.imshow(m, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(cols)), [lab[x] for x in cols], rotation=45, ha="right")
ax.set_yticks(range(len(cols)), [lab[x] for x in cols])
for i in range(len(cols)):
    for j in range(len(cols)):
        v = m.iloc[i, j]
        ax.text(j, i, fr(v), ha="center", va="center", fontsize=7, color="white" if abs(v) > 0.6 else "black")
fig.colorbar(im, ax=ax, shrink=0.8, label="ρ de Spearman (paires complètes)")
ax.set_title(f"Corrélations de Spearman (n = {n})", fontsize=11)
fig.tight_layout(); fig.savefig(out / "heatmap_spearman.png", dpi=200); plt.close(fig)
print(m["satisfaction"].round(2).to_dict())

# Figure 4 - coefficients of the final logistic regression (standardised criteria)
bundle = joblib.load(ROOT / "models/d17_model.joblib")
pipe = bundle["pipeline"]
names = pipe.named_steps["prep"].get_feature_names_out()
coef = pipe.named_steps["clf"].coef_[0]
lab2 = dict(lab, success="Opérations abouties", find="Trouver la fonction", trust="Confiance (données)",
            clarity="Clarté des écrans", ease="Facilité d'utilisation", access="Accès au service",
            freq="Fréquence d'usage")
rows = []
for nm, w in zip(names, coef):
    kind, key = nm.split("__", 1)
    rows.append(("Opération : " + key.split("_", 1)[1].replace("’", "'") if kind == "cat" else lab2[key], w))
rows.sort(key=lambda r: r[1])
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.barh([r[0] for r in rows], [r[1] for r in rows], color=[NAVY if r[1] > 0 else RED for r in rows])
for k, (_, w) in enumerate(rows):
    txt = fr(0) if abs(w) < 0.005 else ("+" if w > 0 else "−") + fr(abs(w))
    ax.text(w + (0.02 if w >= 0 else -0.02), k, txt,
            va="center", ha="left" if w >= 0 else "right", fontsize=7.5)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlim(min(r[1] for r in rows) - 0.25, max(r[1] for r in rows) + 0.25)
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fr(v, 1).replace("-", "−")))
ax.set_xlabel("Coefficient (log-odds)")
ax.set_title(f"Coefficients du modèle final (n = {n})", fontsize=11)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.tick_params(axis="y", labelsize=8)
fig.tight_layout(); fig.savefig(out / "coef_logistique.png", dpi=200); plt.close(fig)
print({r[0]: round(r[1], 3) for r in rows})
