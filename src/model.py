"""Validation 3: baseline vs models, repeated stratified CV on target satisfied (4-5 vs 1-3).
Predictors exclude the target. Imputation/scaling are inside the pipeline (fit on train folds only)."""
from pathlib import Path
import json, joblib
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data/processed/d17_clean.csv")
NUM = ["freq", "ease", "find", "speed", "access", "success", "clarity", "trust"]
CAT = ["operation"]
X, y = df[NUM + CAT], df["satisfied"]

def prep():
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])

def pipe(clf): return Pipeline([("prep", prep()), ("clf", clf)])

models = {
    "baseline (majority)": DummyClassifier(strategy="most_frequent"),
    "logistic L2 (C=0.3)": LogisticRegression(C=0.3, max_iter=2000),
    "random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=0),
}
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
scoring = {"accuracy": "accuracy", "f1": "f1", "balanced_acc": "balanced_accuracy", "roc_auc": "roc_auc"}
res = {}
for name, clf in models.items():
    s = cross_validate(pipe(clf), X, y, cv=cv, scoring=scoring)
    res[name] = {k: (float(np.mean(s["test_" + k])), float(np.std(s["test_" + k]))) for k in scoring}
    print(f"{name:22s} " + "  ".join(f"{k}={m:.3f}±{sd:.3f}" for k, (m, sd) in res[name].items()))

# Hold-out check on a single split (20%), for the final reported number
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=7)
holdout = {}
for name, clf in models.items():
    p = pipe(clf).fit(Xtr, ytr)
    holdout[name] = {"accuracy": float(p.score(Xte, yte)), "f1": float(f1_score(yte, p.predict(Xte)))}
print("hold-out (n=%d):" % len(yte), holdout)

# final model: logistic regression (interpretable; per-prediction contributions are exact)
final = pipe(LogisticRegression(C=0.3, max_iter=2000)).fit(X, y)
(ROOT / "models").mkdir(exist_ok=True); (ROOT / "reports").mkdir(exist_ok=True)
# Reference point for explanations: the average training respondent (in log-odds).
Z = final.named_steps["prep"].transform(X)
Z = Z.toarray() if hasattr(Z, "toarray") else np.asarray(Z)
w = final.named_steps["clf"].coef_[0]
is_cat = np.array([n.startswith("cat__") for n in final.named_steps["prep"].get_feature_names_out()])
joblib.dump({"pipeline": final, "num": NUM, "cat": CAT, "n": len(df),
             "medians": X[NUM].median().to_dict(),
             "base_logit": float(final.decision_function(X).mean()),
             "cat_mean_contrib": float((Z[:, is_cat] @ w[is_cat]).mean())},
            ROOT / "models/d17_model.joblib")
(ROOT / "reports/model_results.json").write_text(json.dumps(
    {"n": len(df), "cv": res, "holdout": holdout, "class_balance": float(y.mean())}, indent=2))
