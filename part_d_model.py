"""Part D: churn model, leakage check, model comparison, imbalance handling, rupee threshold, scoring."""
import json
import os

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "outputs")
os.makedirs(OUT, exist_ok=True)


def out_path(name):
    return os.path.join(OUT, name)


df = pd.read_csv(out_path("subscriber_features.csv"))                    # file order, never sorted
for c in ["tickets_90d", "high_priority_tickets"]:
    df[c] = df[c].fillna(0)
NUM = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay", "tickets_90d",
       "avg_resolution_hours", "high_priority_tickets", "usage_change_pct", "usage_3m_avg_gb"]
CANDS = NUM + ["line", "contract"]
X = pd.get_dummies(df[CANDS], columns=["line", "contract"], drop_first=True).astype(float)
y = df["churned"].astype(int)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
CV = StratifiedKFold(5, shuffle=True, random_state=SEED)


def pipe(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def lr(**kw):
    return LogisticRegression(max_iter=1000, random_state=SEED, **kw)


def dump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


# ---- 1 split and baseline ---------------------------------------------------------------
base = {"train_rows": len(X_tr), "test_rows": len(X_te), "train_churners": int(y_tr.sum()),
        "test_churners": int(y_te.sum()),
        "lazy_accuracy": float(accuracy_score(y_te, np.zeros(len(y_te), dtype=int))), "lazy_recall": 0.0}

# ---- 2 leakage --------------------------------------------------------------------------
leak = df[NUM].copy()
leak["avg_resolution_hours"] = leak["avg_resolution_hours"].fillna(leak["avg_resolution_hours"].median())
leak["retention_offer_declined"] = df["retention_offer_declined"]
leak["cancellation_reason"] = df["cancellation_reason"].notna().astype(int)
rows = []
for c in leak.columns:
    a = roc_auc_score(y, leak[c])
    a = max(a, 1 - a)
    rows.append((c, a, bool(a >= 0.90)))
pd.DataFrame(rows, columns=["feature", "single_feature_auc", "flagged"]).to_csv(out_path("leakage_scan.csv"), index=False)

X_leak = X.copy()
X_leak["retention_offer_declined"] = df["retention_offer_declined"].astype(float)
X_leak["cancellation_reason"] = df["cancellation_reason"].notna().astype(float)
out = []
for name, XX in [("clean", X), ("with_leaks", X_leak)]:
    Xa, Xb, ya, yb = train_test_split(XX, y, test_size=0.2, random_state=SEED, stratify=y)
    p = pipe(lr()).fit(Xa, ya)
    co = np.abs(p[-1].coef_[0])
    i = int(co.argmax())
    out.append((name, roc_auc_score(yb, p.predict_proba(Xb)[:, 1]), co[i], float(np.median(np.delete(co, i)))))
pd.DataFrame(out, columns=["variant", "test_auc", "largest_abs_coefficient", "median_abs_other_coefficients"]
             ).to_csv(out_path("leakage_model_comparison.csv"), index=False)

# ---- 3 model families -------------------------------------------------------------------
models = {"lr": lr()}
for k in (3, 5, 7, 9, 11):
    models["knn_k%d" % k] = KNeighborsClassifier(n_neighbors=k)
models["knn_k7_manhattan"] = KNeighborsClassifier(n_neighbors=7, p=1)
models["dt_entropy"] = DecisionTreeClassifier(criterion="entropy", random_state=SEED)
models["dt_gini"] = DecisionTreeClassifier(criterion="gini", random_state=SEED)
models["dt_entropy_d4"] = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED)
for n in (10, 20, 50, 100):
    models["rf_%d" % n] = RandomForestClassifier(n_estimators=n, random_state=SEED)
for r in (0.1, 0.5):
    models["gb_lr%s" % r] = GradientBoostingClassifier(learning_rate=r, max_depth=3, n_estimators=100, random_state=SEED)
mc = []
for name, m in models.items():
    r = cross_validate(pipe(m), X_tr, y_tr, cv=CV, scoring=["f1", "roc_auc", "accuracy"], return_train_score=True)
    a, s = r["test_roc_auc"].mean(), r["test_roc_auc"].std(ddof=1)
    mc.append((name, r["test_f1"].mean(), r["test_f1"].std(ddof=1), a, s, a - 2 * s, a + 2 * s,
               r["test_accuracy"].mean(), r["train_accuracy"].mean(), r["fit_time"].mean()))
pd.DataFrame(mc, columns=["model", "cv_f1_mean", "cv_f1_std", "cv_auc_mean", "cv_auc_std", "cv_auc_low", "cv_auc_high",
                          "cv_accuracy_mean", "train_accuracy_mean", "fit_seconds_mean"]
             ).to_csv(out_path("model_comparison.csv"), index=False)

# ---- 4 imbalance ------------------------------------------------------------------------
imp = SimpleImputer(strategy="median").fit(X_tr)
Ztr = imp.transform(X_tr)
sc = StandardScaler().fit(Ztr)
Ztr, Zte = sc.transform(Ztr), sc.transform(imp.transform(X_te))
Xs, ys = SMOTE(random_state=SEED).fit_resample(Ztr, y_tr)
base["smote_train_rows"], base["smote_train_churners"] = int(len(ys)), int(ys.sum())
dump(base, out_path("split_and_baseline.json"))
rows = []
for name, (A, b, kw) in {"none": (Ztr, y_tr, {}), "class_weight_balanced": (Ztr, y_tr, {"class_weight": "balanced"}),
                         "smote": (Xs, ys, {})}.items():
    m = lr(**kw).fit(A, b)
    pr, pp = m.predict(Zte), m.predict_proba(Zte)[:, 1]
    rows.append((name, accuracy_score(y_te, pr), precision_score(y_te, pr, zero_division=0),
                 recall_score(y_te, pr, zero_division=0), f1_score(y_te, pr), roc_auc_score(y_te, pp)))
pd.DataFrame(rows, columns=["strategy", "accuracy", "precision", "recall", "f1", "roc_auc"]
             ).to_csv(out_path("imbalance_comparison.csv"), index=False)

# ---- 5 threshold by money ---------------------------------------------------------------
plain = lr().fit(Ztr, y_tr)
prob = plain.predict_proba(Zte)[:, 1]
yt = y_te.to_numpy()


def table(cost):
    rows = []
    for t in np.round(np.arange(0.10, 0.701, 0.05), 2):
        c = prob >= t - 1e-12
        tp, fp, fn = int((c & (yt == 1)).sum()), int((c & (yt == 0)).sum()), int((~c & (yt == 1)).sum())
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn)
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        rows.append((float(t), tp, fp, fn, pr, rc, f1, tp * 0.35 * 4800 - (tp + fp) * cost))
    return pd.DataFrame(rows, columns=["threshold", "tp", "fp", "fn", "precision", "recall", "f1", "net_value_inr"])


tt = table(500)
tt.to_csv(out_path("threshold_table.csv"), index=False)
best = tt.loc[tt["net_value_inr"].idxmax()]
f1b = tt.loc[tt["f1"].round(10).idxmax()]                          # idxmax returns first (lowest) on a tie
dump({"threshold": float(best.threshold), "net_value_inr": float(best.net_value_inr),
      "f1_optimal_threshold": float(f1b.threshold), "net_value_at_f1_optimal_inr": float(f1b.net_value_inr)},
     out_path("chosen_threshold.json"))
t2 = table(1000)
t2.to_csv(out_path("threshold_table_cost_1000.csv"), index=False)

# ---- 6 coefficients and out-of-fold scores ----------------------------------------------
pd.DataFrame({"feature": X.columns, "coefficient": plain.coef_[0]}).to_csv(out_path("lr_coefficients.csv"), index=False)
oof = cross_val_predict(pipe(lr()), X, y, cv=CV, method="predict_proba")[:, 1].round(4)
T = float(best.threshold)
band = np.where(oof >= T, "High", np.where(oof >= T / 2, "Medium", "Low"))
pd.DataFrame({"subscriber_id": df["subscriber_id"], "churn_probability": oof, "risk_band": band}
             ).to_csv(out_path("churn_scores.csv"), index=False)
dump({"oof_roc_auc": float(roc_auc_score(y, oof)), "threshold": T,
      "rows_per_band": {b: int((band == b).sum()) for b in ["High", "Medium", "Low"]},
      "churn_rate_per_band": {b: float(y[band == b].mean()) for b in ["High", "Medium", "Low"]}},
     out_path("churn_scores_summary.json"))
print("part D done")
