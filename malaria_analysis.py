"""
================================================================================
MALARIA AUDIT-FIRST PIPELINE — FULL OUTPUT FOR CHAPTER 4 
================================================================================
Dataset : Malaria_iIlment_and_Grading_Dataset.xlsx  (Atoyebi et al., 2023 — Dryad)

Produces (and prints) everything Chapter 3 promises:
  • De-duplication counts (Table C.1)
  • Integrity audit: lab leakage, purity, facility agreement (Tables 4.1, C.2)
  • Season audit with exact season-only AUC
  • Repeated stratified CV + pooled OOF AUC with bootstrap 95% CIs
  • Held-out test metrics (Acc, Prec, Rec, F1, AUC) with bootstrap CIs
  • Paired bootstrap model comparisons (AUC difference + p)
  • Season ablation (exact AUCs + CIs)
  • Brier score, calibration slope & intercept
  • Threshold table (0.3–0.7) + rule baselines on the SAME 608 patients
  • Permutation importance + direction of association
  • Figures 4.1–4.4 (EDA, performance/ROC, confusion, ablation+calibration)

Settings match Appendix B: seed=42, B=1000 bootstrap, 5×5 CV, 20 perm repeats.
================================================================================
"""

# !pip install pandas numpy scikit-learn matplotlib seaborn openpyxl -q

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, brier_score_loss,
)
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")

# -------------------- thesis-aligned settings --------------------
RANDOM_SEED = 42
N_BOOT = 1000          # Appendix B
CV_SPLITS = 5
CV_REPEATS = 5         # 5×5
PERM_REPEATS = 20      # Appendix B
np.random.seed(RANDOM_SEED)

try:
    from google.colab import files  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

DATA_FILE = os.environ.get("MALARIA_DATA", "Malaria_iIlment_and_Grading_Dataset.xlsx")
OUT_DIR = os.environ.get("MALARIA_OUT", "thesis_outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def out(name):
    return os.path.join(OUT_DIR, name)


def show():
    if IN_COLAB:
        plt.show()
    else:
        plt.close()


print("Libraries loaded.\n")

# =====================================================================
# LOAD
# =====================================================================
if not os.path.exists(DATA_FILE):
    if IN_COLAB:
        print("Upload Malaria_iIlment_and_Grading_Dataset.xlsx")
        files.upload()
    else:
        raise FileNotFoundError(DATA_FILE)

df = pd.read_excel(DATA_FILE)
print("Raw shape:", df.shape)
df.columns = [str(c).strip() for c in df.columns]
df = df.dropna(subset=["Malaria Outcome Interpretation"]).copy()
df["target"] = (df["Malaria Outcome Interpretation"].str.strip() == "Positive").astype(int)
print("After removing totals row:", df.shape)

# =====================================================================
# DE-DUPLICATION  → Table C.1
# =====================================================================
print("\n" + "=" * 70)
print("TABLE C.1 — DUPLICATE STRUCTURE")
print("=" * 70)

raw_cols = [c for c in df.columns if c != "target"]
n_before = len(df)
dup_mask = df.duplicated(subset=raw_cols, keep="first")
copy_counts = df.groupby(raw_cols, dropna=False).size()
vc = copy_counts.value_counts().sort_index()

c1_rows = []
for n_copies, n_unique in vc.items():
    c1_rows.append({
        "Copies in spreadsheet": int(n_copies),
        "Unique records": int(n_unique),
        "Rows": int(n_copies * n_unique),
    })
c1_rows.append({
    "Copies in spreadsheet": "Total",
    "Unique records": int(copy_counts.size),
    "Rows": n_before,
})
c1 = pd.DataFrame(c1_rows)
print(c1.to_string(index=False))
c1.to_csv(out("Table_C1_duplicates.csv"), index=False)

print(f"\nExact repeats removed: {dup_mask.sum()} ({dup_mask.mean():.1%})")
df = df.loc[~dup_mask].reset_index(drop=True)
print(f"Unique analysis sample: {len(df)}")
print("Class balance:")
print(df["target"].value_counts().to_string())
print(df["target"].value_counts(normalize=True).round(4).to_string())
prev = df["target"].mean()

# =====================================================================
# INTEGRITY AUDIT  → Table 4.1, C.2
# =====================================================================
print("\n" + "=" * 70)
print("TABLE 4.1 — INTEGRITY AUDIT (purity on 608 unique records)")
print("=" * 70)


def find(sub):
    return [c for c in df.columns if sub.lower() in c.lower()][0]


rate_col = find("Rate of Malaria")
net_col = find("Treated Net")
loc_col = find("Location")
elec_col = find("Electricity")
lab_col = find("Laboratory")
doc_col = find("Doctor")
san_col = find("Sanit")
comp_col = find("Complicated")
season_col = find("Season")
preg_col = find("Pregnan")


def purity(series, target):
    g = pd.DataFrame({"v": series.astype(str), "y": target}).groupby("v")["y"].agg(["size", "mean"])
    return float((np.maximum(g["mean"], 1 - g["mean"]) * g["size"]).sum() / g["size"].sum())


def to_codes(series):
    s = series.astype(str).str.strip().str.lower().str.replace("not adequatel", "not adequate")
    return pd.factorize(s, sort=True)[0]


# Lab leakage
agree_lab = ((df[rate_col] >= 70).astype(int) == df["target"]).mean()
print(f"\nLab rate ≥ 70% vs outcome agreement: {agree_lab:.4f} ({agree_lab*100:.1f}%)")
print(pd.crosstab(df[rate_col] >= 70, df["target"]))

audit_items = [
    ("Rate of Malaria Infection (≥ 70%)", rate_col, True),
    ("Treated net availability", net_col, False),
    ("Complicated / Uncomplicated", comp_col, False),
    ("Electricity", elec_col, False),
    ("Lab equipment", lab_col, False),
    ("Doctor ratio", doc_col, False),
    ("Sanitation", san_col, False),
    ("Location (Urban / Rural)", loc_col, False),
    ("Season / rainfall–stagnant water", season_col, False),
    ("Pregnancies", preg_col, False),
]
audit_rows = []
for label, col, is_rate in audit_items:
    if is_rate:
        p = float(agree_lab)  # report agreement as purity-like for leakage col
        decision = "EXCLUDE – label leakage"
    else:
        p = purity(df[col], df["target"])
        decision = "EXCLUDE – near-deterministic" if p >= 0.98 else (
            "KEEP – retained for ablation" if "Season" in label else "KEEP"
        )
        if "Season" in label:
            decision = "KEEP – retained for ablation"
        if "Pregnan" in label:
            decision = "KEEP"
    audit_rows.append({"Column": label, "Purity": round(p, 3), "Decision": decision})

audit_df = pd.DataFrame(audit_rows)
print(audit_df.to_string(index=False))
audit_df.to_csv(out("Table_4_1_integrity_audit.csv"), index=False)

# Facility agreement → Table C.2
print("\n" + "=" * 70)
print("TABLE C.2 — FACILITY COLUMN REDUNDANCY")
print("=" * 70)
fac = {
    "Net": net_col, "Grade": comp_col, "Electr.": elec_col,
    "Lab equip.": lab_col, "Doctor": doc_col, "Sanit.": san_col, "Location": loc_col,
}
codes = {k: to_codes(df[c]) for k, c in fac.items()}
codes["Outcome"] = df["target"].to_numpy()
names = list(codes)
agree = pd.DataFrame(index=names, columns=names, dtype=float)
for a in names:
    for b in names:
        m = (codes[a] == codes[b]).mean()
        agree.loc[a, b] = max(m, 1 - m)
print(agree.round(3).to_string())
agree.to_csv(out("Table_C2_facility_agreement.csv"))

# Season audit (exact numbers for text)
print("\n" + "=" * 70)
print("SEASON AUDIT (exact counts for Chapter 4)")
print("=" * 70)
s = df[season_col].astype(int)
ct = pd.crosstab(s, df["target"])
print(ct)
print(pd.crosstab(s, df["target"], normalize="index").round(4))

# Counts
n_s1_pos = int(((s == 1) & (df["target"] == 1)).sum())
n_s1_neg = int(((s == 1) & (df["target"] == 0)).sum())
n_s0_pos = int(((s == 0) & (df["target"] == 1)).sum())
n_s0_neg = int(((s == 0) & (df["target"] == 0)).sum())
print(f"\nseason=1: {n_s1_pos} positive, {n_s1_neg} negative  "
      f"(positive rate = {n_s1_pos/(n_s1_pos+n_s1_neg):.3f})")
print(f"season=0: {n_s0_pos} positive, {n_s0_neg} negative  "
      f"(positive rate = {n_s0_pos/(n_s0_pos+n_s0_neg):.3f})")

season_auc = roc_auc_score(df["target"], s)
season_acc = accuracy_score(df["target"], s)
sens = n_s1_pos / (n_s1_pos + n_s0_pos)
spec = n_s0_neg / (n_s0_neg + n_s1_neg)
disagree = (s != df["target"]).mean()
print(f"Season-only AUC (raw indicator) = {season_auc:.3f}")
print(f"Season-rule accuracy            = {season_acc:.3f}")
print(f"Sensitivity (season=1→pos)      = {sens:.3f}")
print(f"Specificity                     = {spec:.3f}")
print(f"Disagreement rate               = {disagree:.1%}")

# =====================================================================
# FEATURES
# =====================================================================
print("\n" + "=" * 70)
print("FEATURE ENGINEERING")
print("=" * 70)
complaints_col = [c for c in df.columns if "Complaint" in c or "Symptom" in c][0]
symptoms_text = df[complaints_col].fillna("").astype(str).str.lower()


def has_symptom(text, keywords):
    return int(any(kw in text for kw in keywords))


KW = {
    "fever": ["fever", "febrile", "pyrexia"],
    "headache": ["headache", "head ache"],
    "vomiting": ["vomit", "emesis", "nausea"],
    "chills": ["chill", "rigor", "shiver"],
    "body_pain": ["pain", "ache", "myalgia", "joint"],
    "diarrhea": ["diarr", "loose stool"],
    "cough": ["cough", "catarrh"],
    "weakness": ["weak", "fatigue", "malaise", "tired"],
}
SYMPTOMS = list(KW)
for col, kws in KW.items():
    df[col] = symptoms_text.apply(lambda x, k=kws: has_symptom(x, k))

df["pregnancies"] = df[preg_col].fillna(0).astype(int)
df["season_rainfall"] = df[season_col].astype(int)
FEATURES_ALL = ["pregnancies", "season_rainfall"] + SYMPTOMS
X = df[FEATURES_ALL].copy()
y = df["target"].copy()
print("Feature matrix:", X.shape)
print("Symptom prevalence:")
for c in SYMPTOMS:
    print(f"  {c:12s} {df[c].mean():.3f}")

# =====================================================================
# HELPERS
# =====================================================================
MODELS = {
    "Logistic Regression": lambda: LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
    "Random Forest": lambda: RandomForestClassifier(
        n_estimators=200, max_depth=8, min_samples_leaf=5, random_state=RANDOM_SEED),
    "Gradient Boosting": lambda: GradientBoostingClassifier(
        n_estimators=100, max_depth=4, learning_rate=0.1, random_state=RANDOM_SEED),
}


def oof_predict(factory, Xd, yd):
    rskf = RepeatedStratifiedKFold(
        n_splits=CV_SPLITS, n_repeats=CV_REPEATS, random_state=RANDOM_SEED)
    pred = np.zeros(len(yd))
    cnt = np.zeros(len(yd))
    fold_auc = []
    for tr, te in rskf.split(Xd, yd):
        m = factory().fit(Xd.iloc[tr], yd.iloc[tr])
        p = m.predict_proba(Xd.iloc[te])[:, 1]
        pred[te] += p
        cnt[te] += 1
        fold_auc.append(roc_auc_score(yd.iloc[te], p))
    return pred / cnt, np.array(fold_auc)


def boot_auc(yv, pv, n_boot=N_BOOT, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    yv, pv = np.asarray(yv), np.asarray(pv)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(yv), len(yv))
        if yv[i].min() != yv[i].max():
            vals.append(roc_auc_score(yv[i], pv[i]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(roc_auc_score(yv, pv)), float(lo), float(hi)


def paired_boot_diff(yv, p1, p2, n_boot=N_BOOT, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    yv, p1, p2 = np.asarray(yv), np.asarray(p1), np.asarray(p2)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, len(yv), len(yv))
        if yv[i].min() != yv[i].max():
            d.append(roc_auc_score(yv[i], p1[i]) - roc_auc_score(yv[i], p2[i]))
    d = np.array(d)
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return float(roc_auc_score(yv, p1) - roc_auc_score(yv, p2)), float(lo), float(hi), float(p)


# =====================================================================
# SPLIT
# =====================================================================
print("\n" + "=" * 70)
print("TRAIN / TEST SPLIT")
print("=" * 70)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_SEED, stratify=y)
print(f"Train {len(X_train)} | Test {len(X_test)}")

raw_sig = df[raw_cols].apply(lambda r: "|".join(map(str, r.tolist())), axis=1)
overlap = set(raw_sig.loc[X_train.index]) & set(raw_sig.loc[X_test.index])
assert len(overlap) == 0
print("Leakage guard: PASSED (0 identical raw records across split)")

# =====================================================================
# MODEL EVALUATION  → main performance table
# =====================================================================
print("\n" + "=" * 70)
print("MODEL PERFORMANCE (all 10 features) — HEADLINE = POOLED OOF")
print("=" * 70)

results = {}
oof_all = {}
rows = []
for name, factory in MODELS.items():
    oof, fold_auc = oof_predict(factory, X, y)
    oof_all[name] = oof
    oof_auc, oof_lo, oof_hi = boot_auc(y, oof)

    model = factory().fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    t_auc, t_lo, t_hi = boot_auc(y_test, y_prob)
    t_acc = accuracy_score(y_test, y_pred)
    # bootstrap accuracy CI (simple)
    rng = np.random.default_rng(RANDOM_SEED)
    accs = []
    yt, yp = np.asarray(y_test), np.asarray(y_pred)
    for _ in range(N_BOOT):
        i = rng.integers(0, len(yt), len(yt))
        accs.append(accuracy_score(yt[i], yp[i]))
    a_lo, a_hi = np.percentile(accs, [2.5, 97.5])

    results[name] = {
        "model": model, "y_pred": y_pred, "y_prob": y_prob,
        "test_auc": t_auc, "oof_auc": oof_auc,
        "fold_auc_mean": fold_auc.mean(), "fold_auc_sd": fold_auc.std(),
        "oof_lo": oof_lo, "oof_hi": oof_hi,
        "t_lo": t_lo, "t_hi": t_hi,
        "test_acc": t_acc, "a_lo": a_lo, "a_hi": a_hi,
        "test_prec": precision_score(y_test, y_pred),
        "test_rec": recall_score(y_test, y_pred),
        "test_f1": f1_score(y_test, y_pred),
        "test_brier": brier_score_loss(y_test, y_prob),
    }
    rows.append({
        "Model": name,
        "CV AUC mean ± SD": f"{fold_auc.mean():.3f} ± {fold_auc.std():.3f}",
        "Pooled OOF AUC": round(oof_auc, 3),
        "OOF 95% CI": f"[{oof_lo:.3f}, {oof_hi:.3f}]",
        "Test Acc": round(t_acc, 3),
        "Test Acc 95% CI": f"[{a_lo:.3f}, {a_hi:.3f}]",
        "Test Prec": round(precision_score(y_test, y_pred), 3),
        "Test Rec": round(recall_score(y_test, y_pred), 3),
        "Test F1": round(f1_score(y_test, y_pred), 3),
        "Test AUC": round(t_auc, 3),
        "Test AUC 95% CI": f"[{t_lo:.3f}, {t_hi:.3f}]",
        "Test Brier": round(brier_score_loss(y_test, y_prob), 3),
    })

perf_df = pd.DataFrame(rows)
print(perf_df.to_string(index=False))
perf_df.to_csv(out("Table_4_2_model_performance.csv"), index=False)

print("\n--- Paired bootstrap AUC differences (pooled OOF) ---")
comp_rows = []
for a, b in [("Gradient Boosting", "Random Forest"),
             ("Gradient Boosting", "Logistic Regression"),
             ("Random Forest", "Logistic Regression")]:
    d, lo, hi, p = paired_boot_diff(y, oof_all[a], oof_all[b])
    comp_rows.append({
        "Comparison": f"{a} − {b}",
        "ΔAUC": round(d, 3),
        "95% CI": f"[{lo:.3f}, {hi:.3f}]",
        "p (bootstrap)": round(p, 3),
    })
comp_df = pd.DataFrame(comp_rows)
print(comp_df.to_string(index=False))
comp_df.to_csv(out("Table_model_comparisons.csv"), index=False)

best_name = max(oof_all, key=lambda k: results[k]["oof_auc"])
print(f"\nBest by pooled OOF AUC: {best_name}")

# =====================================================================
# ABLATION
# =====================================================================
print("\n" + "=" * 70)
print("TABLE 4.3 — SEASON ABLATION (pooled OOF AUC)")
print("=" * 70)

SETS = {
    "All 10 features": FEATURES_ALL,
    "Season only": ["season_rainfall"],
    "Without season (9)": [c for c in FEATURES_ALL if c != "season_rainfall"],
    "Symptoms only (8)": SYMPTOMS,
    "Fever only": ["fever"],
}
abl_rows = []
abl_oof = {}
for sname, cols in SETS.items():
    for mname, factory in MODELS.items():
        if sname in ("Season only", "Fever only") and mname != "Gradient Boosting":
            continue
        oof, fold_auc = oof_predict(factory, X[cols], y)
        if len(cols) == 1:
            c = cols[0]
            sign = 1.0 if y[X[c] == 1].mean() >= y[X[c] == 0].mean() else -1.0
            oof = sign * X[c].to_numpy(dtype=float)
        auc, lo, hi = boot_auc(y, oof)
        abl_oof[(sname, mname)] = oof
        abl_rows.append({
            "Feature set": sname,
            "Model": mname,
            "Pooled OOF AUC": round(auc, 3),
            "95% CI": f"[{lo:.3f}, {hi:.3f}]",
            "Fold mean ± SD": f"{fold_auc.mean():.3f} ± {fold_auc.std():.3f}",
        })
abl_df = pd.DataFrame(abl_rows)
print(abl_df.to_string(index=False))
abl_df.to_csv(out("Table_4_3_ablation.csv"), index=False)

d, lo, hi, p = paired_boot_diff(
    y,
    abl_oof[("All 10 features", "Gradient Boosting")],
    abl_oof[("Season only", "Gradient Boosting")],
)
print(f"\nGB all-10 − GB season-only: ΔAUC = {d:+.3f}  [{lo:.3f}, {hi:.3f}]  p = {p:.3f}")

# =====================================================================
# CALIBRATION + THRESHOLDS (same 608 patients)
# =====================================================================
print("\n" + "=" * 70)
print(f"CALIBRATION & THRESHOLDS ({best_name}, pooled OOF on all 608)")
print("=" * 70)

p_best = oof_all[best_name]
brier = brier_score_loss(y, p_best)
brier_ref = brier_score_loss(y, np.full(len(y), y.mean()))
logit = np.log(np.clip(p_best, 1e-4, 1 - 1e-4) / (1 - np.clip(p_best, 1e-4, 1 - 1e-4)))
cal = LogisticRegression(C=1e6, max_iter=1000).fit(logit.reshape(-1, 1), y)
slope = float(cal.coef_[0][0])
intercept = float(cal.intercept_[0])
print(f"Brier score          = {brier:.3f}")
print(f"No-skill Brier       = {brier_ref:.3f}")
print(f"Calibration slope    = {slope:.3f}  (ideal 1.0)")
print(f"Calibration intercept= {intercept:.3f}  (ideal 0.0)")


def rule_metrics(pred_pos, label, yv=y):
    pred_pos = np.asarray(pred_pos).astype(int)
    yv = np.asarray(yv)
    tp = ((pred_pos == 1) & (yv == 1)).sum()
    fp = ((pred_pos == 1) & (yv == 0)).sum()
    tn = ((pred_pos == 0) & (yv == 0)).sum()
    fn = ((pred_pos == 0) & (yv == 1)).sum()
    return {
        "Rule / threshold": label,
        "Sensitivity": round(tp / (tp + fn), 3) if tp + fn else np.nan,
        "Specificity": round(tn / (tn + fp), 3) if tn + fp else np.nan,
        "PPV": round(tp / (tp + fp), 3) if tp + fp else np.nan,
        "NPV": round(tn / (tn + fn), 3) if tn + fn else np.nan,
        "Accuracy": round((tp + tn) / len(yv), 3),
    }


thr_rows = [
    rule_metrics(p_best >= t, f"{best_name} p ≥ {t:.1f}")
    for t in (0.3, 0.4, 0.5, 0.6, 0.7)
]
thr_rows += [
    rule_metrics(np.ones(len(y)), "Baseline: everyone positive"),
    rule_metrics(X["fever"], "Baseline: fever = malaria"),
    rule_metrics(X["season_rainfall"], "Baseline: season = 1 → malaria"),
]
thr_df = pd.DataFrame(thr_rows)
print("\n" + thr_df.to_string(index=False))
thr_df.to_csv(out("Table_thresholds_rules.csv"), index=False)

# Fair comparison: models on test vs season rule on TEST only
print("\n--- Fair comparison on TEST set only (n = %d) ---" % len(y_test))
fair_rows = []
for name, r in results.items():
    fair_rows.append(rule_metrics(r["y_pred"], f"{name} (test)", yv=y_test))
fair_rows.append(rule_metrics(
    X_test["season_rainfall"].to_numpy(), "Season rule (test)", yv=y_test))
fair_df = pd.DataFrame(fair_rows)
print(fair_df.to_string(index=False))
fair_df.to_csv(out("Table_fair_test_comparison.csv"), index=False)

# =====================================================================
# PERMUTATION IMPORTANCE
# =====================================================================
print("\n" + "=" * 70)
print(f"PERMUTATION IMPORTANCE ({best_name}, test set, {PERM_REPEATS} repeats)")
print("=" * 70)
best_fitted = results[best_name]["model"]
perm = permutation_importance(
    best_fitted, X_test, y_test,
    n_repeats=PERM_REPEATS, random_state=RANDOM_SEED, scoring="roc_auc",
)
imp_df = pd.DataFrame({
    "feature": X.columns,
    "importance_mean": perm.importances_mean,
    "importance_std": perm.importances_std,
    "pos_rate_if_1": [y[X[c] == 1].mean() for c in X.columns],
    "pos_rate_if_0": [y[X[c] == 0].mean() for c in X.columns],
    "n_present": [int((X[c] == 1).sum()) for c in X.columns],
}).sort_values("importance_mean", ascending=False)
imp_df["direction"] = np.where(
    imp_df.pos_rate_if_1 > imp_df.pos_rate_if_0,
    "raises malaria rate", "LOWERS malaria rate",
)
print(imp_df.round(4).to_string(index=False))
imp_df.to_csv(out("Table_permutation_importance.csv"), index=False)

# =====================================================================
# FIGURES 4.1–4.4
# =====================================================================
print("\n" + "=" * 70)
print("FIGURES")
print("=" * 70)
sns.set_style("whitegrid")
colors = ["#5DA5DA", "#F15854", "#60BD68"]

# Figure 4.1 EDA
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
axes[0].bar(["Negative", "Positive"],
            [int((y == 0).sum()), int((y == 1).sum())],
            color=["#5DA5DA", "#F15854"], edgecolor="white")
axes[0].set_title(f"Class balance (n = {len(y)})")
axes[0].set_ylabel("Count")

ct_plot = pd.crosstab(df["season_rainfall"], df["target"])
ct_plot.plot(kind="bar", ax=axes[1], color=["#5DA5DA", "#F15854"], edgecolor="white")
axes[1].set_title("Outcome by season")
axes[1].set_xlabel("Season (0/1)")
axes[1].set_xticklabels([0, 1], rotation=0)
axes[1].legend(["Negative", "Positive"])

sym_prev = [df[c].mean() for c in SYMPTOMS]
axes[2].barh(SYMPTOMS, sym_prev, color="#4C78A8", edgecolor="white")
axes[2].set_xlim(0, 1)
axes[2].set_title("Symptom prevalence")
plt.tight_layout()
plt.savefig(out("Figure_4_1_EDA.png"), dpi=150, bbox_inches="tight")
show()
print("Saved Figure_4_1_EDA.png")

# Figure 4.2 performance + ROC
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
metric_names = ["Accuracy", "Precision", "Recall", "F1", "AUC"]
x = np.arange(len(metric_names))
width = 0.25
for i, ((name, r), col) in enumerate(zip(results.items(), colors)):
    vals = [r["test_acc"], r["test_prec"], r["test_rec"], r["test_f1"], r["test_auc"]]
    axes[0].bar(x + i * width, vals, width, label=name, color=col, edgecolor="white")
axes[0].set_xticks(x + width)
axes[0].set_xticklabels(metric_names)
axes[0].set_ylim(0.4, 1.0)
axes[0].set_title(f"Held-out test metrics (n = {len(y_test)})")
axes[0].legend(fontsize=8)

for (name, r), col in zip(results.items(), colors):
    fpr, tpr, _ = roc_curve(y_test, r["y_prob"])
    axes[1].plot(fpr, tpr, color=col, lw=2, label=f"{name} ({r['test_auc']:.3f})")
axes[1].plot([0, 1], [0, 1], "k--", alpha=0.4)
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].set_title("ROC curves (test set)")
axes[1].legend(loc="lower right", fontsize=8)
plt.tight_layout()
plt.savefig(out("Figure_4_2_Performance.png"), dpi=150, bbox_inches="tight")
show()
print("Saved Figure_4_2_Performance.png")

# Figure 4.3 confusion matrices
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, (name, r) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, r["y_pred"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Neg", "Pos"], yticklabels=["Neg", "Pos"],
                cbar=False, annot_kws={"size": 12})
    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.suptitle("Confusion matrices — held-out test set", y=1.02)
plt.tight_layout()
plt.savefig(out("Figure_4_3_Confusion.png"), dpi=150, bbox_inches="tight")
show()
print("Saved Figure_4_3_Confusion.png")

# Figure 4.4 ablation + calibration
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
gb_abl = abl_df[abl_df["Model"] == "Gradient Boosting"].copy()
lo_hi = gb_abl["95% CI"].str.strip("[]").str.split(",", expand=True).astype(float)
err = np.vstack([
    gb_abl["Pooled OOF AUC"] - lo_hi[0],
    lo_hi[1] - gb_abl["Pooled OOF AUC"],
])
axes[0].barh(gb_abl["Feature set"], gb_abl["Pooled OOF AUC"],
             xerr=err, color="#4C78A8", edgecolor="white")
axes[0].axvline(0.5, color="gray", ls="--")
axes[0].set_xlim(0.4, 1.0)
axes[0].set_xlabel("Pooled OOF AUC (95% bootstrap CI)")
axes[0].set_title("Season ablation (Gradient Boosting)")

frac_pos, mean_pred = calibration_curve(y, p_best, n_bins=10, strategy="uniform")
axes[1].plot(mean_pred, frac_pos, "o-", color="#F15854", label=best_name)
axes[1].plot([0, 1], [0, 1], "k--", alpha=0.4, label="Perfect")
axes[1].set_xlabel("Mean predicted probability")
axes[1].set_ylabel("Observed fraction positive")
axes[1].set_title("Calibration (out-of-fold)")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(out("Figure_4_4_Ablation_Calibration.png"), dpi=150, bbox_inches="tight")
show()
print("Saved Figure_4_4_Ablation_Calibration.png")

# =====================================================================
# COPY-PASTE BLOCK FOR CHAPTER 4
# =====================================================================
print("\n" + "=" * 70)
print("COPY-PASTE: KEY NUMBERS FOR CHAPTER 4 / ABSTRACT / CH 5")
print("=" * 70)
print(f"""
SAMPLE
  Raw rows (after totals removed): {n_before}
  Exact duplicates removed:        {int(dup_mask.sum())} ({dup_mask.mean():.1%})
  Unique records:                  {len(df)}
  Positive prevalence:             {prev:.1%}  ({int(y.sum())} / {len(y)})

SEASON RULE (all {len(y)} unique patients)
  season=1: {n_s1_pos} pos, {n_s1_neg} neg  (pos rate {n_s1_pos/(n_s1_pos+n_s1_neg):.3f})
  season=0: {n_s0_pos} pos, {n_s0_neg} neg  (pos rate {n_s0_pos/(n_s0_pos+n_s0_neg):.3f})
  Season-only AUC:                 {season_auc:.3f}
  Season-rule accuracy:            {season_acc:.3f}
  Sensitivity / Specificity:       {sens:.3f} / {spec:.3f}
  Disagreement:                    {disagree:.1%}

HEADLINE — POOLED OOF AUC [95% CI]  (use these in abstract as primary)
""")
for name, r in results.items():
    print(f"  {name:22s}  {r['oof_auc']:.3f}  [{r['oof_lo']:.3f}, {r['oof_hi']:.3f}]  "
          f"(CV {r['fold_auc_mean']:.3f} ± {r['fold_auc_sd']:.3f})")

print(f"""
HELD-OUT TEST (n = {len(y_test)}) — secondary
""")
for name, r in results.items():
    print(f"  {name:22s}  Acc {r['test_acc']:.3f} [{r['a_lo']:.3f}, {r['a_hi']:.3f}]  "
          f"AUC {r['test_auc']:.3f} [{r['t_lo']:.3f}, {r['t_hi']:.3f}]  "
          f"F1 {r['test_f1']:.3f}  Brier {r['test_brier']:.3f}")

print(f"""
CALIBRATION ({best_name}, OOF)
  Brier = {brier:.3f}   (no-skill = {brier_ref:.3f})
  Slope = {slope:.3f}   Intercept = {intercept:.3f}

ABLATION (GB pooled OOF) — see Table_4_3_ablation.csv for all rows
PAIRED COMPARISONS — see Table_model_comparisons.csv
THRESHOLDS & RULES (on all 608) — see Table_thresholds_rules.csv
FAIR TEST COMPARISON — see Table_fair_test_comparison.csv
PERMUTATION — see Table_permutation_importance.csv

Outputs folder: {os.path.abspath(OUT_DIR)}
""")
print("✅ Pipeline completed successfully.")