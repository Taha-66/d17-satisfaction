"""Per-prediction explanation for the logistic model.

Each answer's contribution = coef x standardised value (one-hot for the operation,
centred on the training mean). In log-odds these contributions sum exactly from the
average respondent to this respondent. For display they are converted to percentage
points along a cumulative path (strongest effect first), which also sums exactly."""
from pathlib import Path
import math
import joblib, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LABELS = {"freq": "Fréquence d'usage", "ease": "Facilité d'utilisation", "find": "Trouver la fonction",
          "speed": "Rapidité", "access": "Accès au service", "success": "Opérations abouties",
          "clarity": "Clarté des écrans", "trust": "Confiance (données)", "operation": "Type d'opération"}


def load(path=None):
    return joblib.load(path or ROOT / "models/d17_model.joblib")


def _sig(z):
    return 1.0 / (1.0 + math.exp(-z))


def predict_explain(bundle, answers: dict):
    """answers: numeric values (None = non concerné) + 'operation' string.

    Returns dict with p, base_p and steps [(key, label, delta_logit, delta_pp)],
    steps ordered by |effect| descending."""
    row = {c: answers.get(c) for c in bundle["num"]}
    row["operation"] = answers.get("operation", "Autre")
    X = pd.DataFrame([row])
    pipe = bundle["pipeline"]
    p = float(pipe.predict_proba(X)[0, 1])
    Z = pipe.named_steps["prep"].transform(X)
    Z = Z.toarray() if hasattr(Z, "toarray") else np.asarray(Z)
    coef = pipe.named_steps["clf"].coef_[0]
    names = pipe.named_steps["prep"].get_feature_names_out()
    contrib = {}
    for n, z, w in zip(names, Z[0], coef):
        key = n.split("__", 1)[1]
        key = "operation" if key.startswith("operation_") else key
        contrib[key] = contrib.get(key, 0.0) + float(z * w)
    contrib["operation"] -= bundle["cat_mean_contrib"]
    base = bundle["base_logit"]
    ordered = sorted(contrib.items(), key=lambda kv: -abs(kv[1]))
    steps, cum = [], base
    for key, d in ordered:
        before = _sig(cum); cum += d
        steps.append((key, LABELS[key], d, 100 * (_sig(cum) - before)))
    assert abs(_sig(cum) - p) < 1e-6
    return {"p": p, "base_p": _sig(base), "steps": steps}
