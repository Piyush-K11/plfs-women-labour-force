from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "processed" / "women_15plus_analysis.csv")

# ---- Sample and variables: same as the primary logit model (women 25-59) ----
EDU6 = {"Not literate": "Not literate", "Below primary": "Below secondary",
        "Primary": "Below secondary", "Upper primary": "Below secondary",
        "Secondary": "Secondary", "Higher secondary": "Higher secondary",
        "Diploma/certificate": "Diploma/certificate", "Graduate": "Graduate",
        "Postgraduate+": "Postgraduate+"}
df["edu6"] = df["edu"].map(EDU6)
df = df[(df["age"] >= 25) & (df["age"] <= 59)].copy()

NUM = ["age", "hh_size_c", "tech_edu", "mpce_q"]
CAT = ["edu6", "marital", "sector", "social_grp", "religion", "state"]
df = df.dropna(subset=NUM + CAT + ["in_lf", "mult"]).reset_index(drop=True)

y = df["in_lf"].astype(int).to_numpy()
w = (df["mult"] / df["mult"].mean()).to_numpy()
groups = pd.factorize(df["st"].astype(str) + "_" + df["sector"] + "_" + df["mfsu"].astype(str))[0]
df["age2"] = df["age"] ** 2
print(f"Women 25-59: n = {len(df):,} | weighted participation = {100*np.average(y, weights=w):.1f}%")

# ---- Feature matrices ----
# Logistic regression: one-hot categoricals, standardised numerics (+ age squared)
lr_num = NUM + ["age2"]
def make_lr():
    pre = ColumnTransformer([
        ("num", StandardScaler(), lr_num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000, C=1.0))])

# Gradient boosting: categoricals as integer codes, flagged as categorical
codes = {c: pd.Categorical(df[c]).categories for c in CAT}
Xg = df[NUM].copy()
for c in CAT:
    Xg[c] = pd.Categorical(df[c], categories=codes[c]).codes
cat_mask = [c in CAT for c in Xg.columns]
def make_gb():
    return HistGradientBoostingClassifier(
        learning_rate=0.08, max_iter=300, max_leaf_nodes=31, l2_regularization=1.0,
        categorical_features=cat_mask, random_state=0)

# ---- Cross-validation grouped by sampling unit (no village is in both train and test) ----
oof_lr = np.zeros(len(df)); oof_gb = np.zeros(len(df))
fold_rows = []
gkf = GroupKFold(n_splits=5)
for k, (tr, te) in enumerate(gkf.split(df, y, groups)):
    lr = make_lr().fit(df.iloc[tr], y[tr], clf__sample_weight=w[tr])
    gb = make_gb().fit(Xg.iloc[tr], y[tr], sample_weight=w[tr])
    oof_lr[te] = lr.predict_proba(df.iloc[te])[:, 1]
    oof_gb[te] = gb.predict_proba(Xg.iloc[te])[:, 1]
    fold_rows.append({"fold": k + 1,
                      "AUC_logit": roc_auc_score(y[te], oof_lr[te], sample_weight=w[te]),
                      "AUC_boosting": roc_auc_score(y[te], oof_gb[te], sample_weight=w[te])})
    print("fold", k + 1, "done")

print("\nAUC by fold (weighted):")
print(pd.DataFrame(fold_rows).round(3).to_string(index=False))

def metrics(p):
    return {"AUC": roc_auc_score(y, p, sample_weight=w),
            "AvgPrecision": average_precision_score(y, p, sample_weight=w),
            "Brier": brier_score_loss(y, p, sample_weight=w)}
base = np.full(len(y), np.average(y, weights=w))
summary = pd.DataFrame({"Baseline (mean)": metrics(base), "Logistic": metrics(oof_lr),
                        "Gradient boosting": metrics(oof_gb)}).round(3)
print("\nOut-of-fold performance (weighted):")
print(summary.to_string())

# ---- Does performance hold across subgroups? ----
print("\nWeighted AUC by subgroup (out-of-fold):")
rows = []
for col in ["sector", "edu6", "social_grp", "religion"]:
    for lv, idx in df.groupby(col).indices.items():
        if len(idx) > 500 and len(set(y[idx])) == 2:
            rows.append({"group": f"{col}={lv}", "n": len(idx),
                         "AUC_logit": roc_auc_score(y[idx], oof_lr[idx], sample_weight=w[idx]),
                         "AUC_boosting": roc_auc_score(y[idx], oof_gb[idx], sample_weight=w[idx])})
sub = pd.DataFrame(rows).round(3)
print(sub.to_string(index=False))

# ---- Which variables matter? Permutation importance on one held-out fold ----
tr, te = next(iter(gkf.split(df, y, groups)))
gb = make_gb().fit(Xg.iloc[tr], y[tr], sample_weight=w[tr])
rng = np.random.default_rng(0)
sub_idx = rng.choice(te, size=min(40000, len(te)), replace=False)
pi = permutation_importance(gb, Xg.iloc[sub_idx], y[sub_idx], scoring="roc_auc",
                            sample_weight=w[sub_idx], n_repeats=3, random_state=0)
imp = (pd.DataFrame({"feature": Xg.columns, "AUC_drop": pi.importances_mean})
         .sort_values("AUC_drop", ascending=False).round(4))
print("\nPermutation importance (drop in weighted AUC when the variable is shuffled):")
print(imp.to_string(index=False))

# ---- Education profile: do both models show the same pattern? ----
final_lr = make_lr().fit(df, y, clf__sample_weight=w)
final_gb = make_gb().fit(Xg, y, sample_weight=w)
order = ["Not literate", "Below secondary", "Secondary", "Higher secondary",
         "Diploma/certificate", "Graduate", "Postgraduate+"]
rows = []
for lv in order:
    d1 = df.copy(); d1["edu6"] = lv
    g1 = Xg.copy(); g1["edu6"] = list(codes["edu6"]).index(lv)
    rows.append({"education": lv,
                 "logit_%": 100 * np.average(final_lr.predict_proba(d1)[:, 1], weights=w),
                 "boosting_%": 100 * np.average(final_gb.predict_proba(g1)[:, 1], weights=w)})
print("\nAverage predicted participation if every woman had this education level (%):")
print(pd.DataFrame(rows).round(1).to_string(index=False))

out = ROOT / "reports"; out.mkdir(exist_ok=True)
summary.to_csv(out / "ml_performance.csv"); sub.to_csv(out / "ml_subgroup_auc.csv", index=False)
imp.to_csv(out / "ml_permutation_importance.csv", index=False)