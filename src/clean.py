"""Read the raw Google Forms export of the D17 survey and produce an anonymised, numeric dataset.

Source: the most recent export in data/raw/ (.xlsx preferred, else the older .csv.zip).
The raw file is never modified. Usage: python src/clean.py
"""
import hashlib
import io
import re
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw"
OUT = ROOT / "data/processed/d17_clean.csv"

COLS = ["timestamp", "freq", "operation", "ease", "find", "speed", "access",
        "success", "clarity", "trust", "satisfaction", "comment"]
ITEMS = ["ease", "find", "speed", "access", "success", "clarity", "trust", "satisfaction"]
FREQ = {"Moins d’une fois par mois": 1, "Une à trois fois par mois": 2,
        "Une à plusieurs fois par semaine": 3, "Tous les jours ou presque": 4}


def load_raw() -> pd.DataFrame:
    """Return the raw export as a DataFrame (latest .xlsx, else the .csv.zip)."""
    xlsx = sorted(RAW.glob("*.xlsx"))
    if xlsx:
        path = xlsx[-1]
        print("source", path.name, "sha256", hashlib.sha256(path.read_bytes()).hexdigest()[:16])
        return pd.read_excel(path)
    path = next(RAW.glob("*.csv.zip"))
    with zipfile.ZipFile(path) as z:
        members = z.infolist()
        assert len(members) == 1
        data = z.read(members[0])          # member name never used as a path
    print("source", path.name, "sha256", hashlib.sha256(data).hexdigest()[:16])
    return pd.read_csv(io.BytesIO(data), encoding="utf-8-sig")


def score(v) -> float:
    """'4 — Facile' -> 4.0 ; 'Non concerné / Je ne sais pas' -> NaN."""
    m = re.match(r"\s*([1-5])\s*—", str(v))
    return float(m.group(1)) if m else float("nan")


df = load_raw()
assert df.shape[1] == len(COLS), df.shape
df.columns = COLS

for c in ITEMS:
    df[c] = df[c].map(score)
df["freq"] = df["freq"].map(FREQ)
assert df["freq"].notna().all() and df["satisfaction"].notna().all()

# privacy: redact e-mails and digit runs (phone-like); timestamp replaced by a response id
df["comment"] = (df["comment"].fillna("").astype(str)
                 .str.replace(r"\S+@\S+", "[email]", regex=True)
                 .str.replace(r"\d[\d \.\-]{5,}\d", "[nombre]", regex=True))
# hors sujet : commentaire sans rapport avec l'application, vidé
df.loc[df["comment"].str.contains("massage", case=False), "comment"] = ""
print("collecte du", df["timestamp"].min(), "au", df["timestamp"].max())
df = df.drop(columns="timestamp")
print("lignes identiques (gardées, réponses distinctes):", int(df.duplicated().sum()))
df.insert(0, "id", range(1, len(df) + 1))
df["satisfied"] = (df["satisfaction"] >= 4).astype(int)   # 4-5 vs 1-3

OUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT, index=False, encoding="utf-8")
print(df.shape, "-> wrote", OUT.relative_to(ROOT))
print("manquants (Non concerné):", df.isna().sum()[lambda s: s > 0].to_dict())
print("satisfaits (4-5):", int(df.satisfied.sum()), "/", len(df))
