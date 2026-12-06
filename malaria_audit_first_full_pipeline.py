#!/usr/bin/env python3
"""
================================================================================
MALARIA AUDIT-FIRST PIPELINE — FULL MERGED SCRIPT
================================================================================
Dataset : Malaria_iIlment_and_Grading_Dataset.xlsx
          Atoyebi et al. (2023) — Dryad DOI 10.5061/dryad.4xgxd25gn

Thesis  : An Audit-First Study of Public Hospital Malaria Records:
          Finding Data Problems and Measuring What Machine Learning Can Really Predict
Author  : Donald Onduso Gekonge (125036867)

This script merges:
  A) Initial pipeline  — de-duplication, leakage/purity audit, feature matrix,
                         5x5 repeated stratified CV, models, OOF metrics,
                         ablation, permutation importance, core figures
  B) Expanded round-2  — season x facility, keyword fix + sensitivity,
                         100 random hold-outs, imbalance strategies,
                         duplication sensitivity, fold-wise purity,
                         OOF permutation by model, calibration all models

Settings (Appendix B):
  seed=42, B=1000 bootstrap, 5x5 CV, 20 permutation repeats,
  stratified 80/20 after de-duplication, purity cut-off 0.98,
  lab leakage cut-off rate >= 70

Outputs written to: ./thesis_outputs/  and  ./thesis_outputs_round2/
================================================================================
"""

# ---------------------------------------------------------------------------
# 0. Imports and global settings
# ---------------------------------------------------------------------------
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    RepeatedStratifiedKFold,
    StratifiedKFold,
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
    roc_curve,
    confusion_matrix,
)
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve
from sklearn.utils import resample

warnings.filterwarnings("ignore")
np.random.seed(42)

SEED = 42
N_BOOT = 1000
N_PERM = 20
OUT1 = "thesis_outputs"
OUT2 = "thesis_outputs_round2"
os.makedirs(OUT1, exist_ok=True)
os.makedirs(OUT2, exist_ok=True)

sns.set_style("whitegrid")
print("=" * 72)
print("MALARIA AUDIT-FIRST PIPELINE — FULL MERGED RUN")
print("=" * 72)

# ---------------------------------------------------------------------------
# 1. Load and basic clean
# ---------------------------------------------------------------------------
# Colab: from google.colab import files; files.upload()
# Local: place the xlsx next to this script or set DATA_PATH

DATA_PATH = "Malaria_iIlment_and_Grading_Dataset.xlsx"
if not os.path.exists(DATA_PATH):
    # try common alternates
    for alt in [
        "/content/Malaria_iIlment_and_Grading_Dataset.xlsx",
        "data/Malaria_iIlment_and_Grading_Dataset.xlsx",
    ]:
        if os.path.exists(alt):
            DATA_PATH = alt
            break

df_raw = pd.read_excel(DATA_PATH)
print(f"\n[1] Loaded: {DATA_PATH}  shape={df_raw.shape}")

# Drop non-patient totals row if present (last row often aggregate)
if df_raw.shape[0] >= 2122:
    df = df_raw.iloc[:-1].copy()
else:
    df = df_raw.copy()

df.columns = [str(c).strip() for c in df.columns]

# Outcome column (name may vary slightly across exports)
outcome_col = None
for c in df.columns:
    if "outcome" in c.lower() or "interpretation" in c.lower():
        outcome_col = c
        break
if outcome_col is None:
    raise ValueError("Could not find Malaria Outcome column")

df = df.dropna(subset=[outcome_col]).copy()
df["target"] = (df[outcome_col].astype(str).str.strip().str.lower() == "positive").astype(int)
print(f"    After dropna on outcome: {df.shape}  pos rate={df['target'].mean():.3f}")

# ---------------------------------------------------------------------------
# 2. Exact de-duplication  -> 608 unique records
# ---------------------------------------------------------------------------
print("\n[2] Exact de-duplication")
# Use all original columns except engineered target for identity
id_cols = [c for c in df.columns if c != "target"]
before = len(df)
df_unique = df.drop_duplicates(subset=id_cols, keep="first").copy()
after = len(df_unique)
print(f"    Rows before={before}  unique={after}  removed={before - after}")

# Copy-count table (Appendix C / Table 4.1 style)
# Count how many times each unique row appears in the full sheet
key = df[id_cols].astype(str).agg("||".join, axis=1)
counts = key.value_counts()
# map back
df["_rowkey"] = key
copy_map = counts.to_dict()
df["n_copies"] = df["_rowkey"].map(copy_map)

# unique-level copy distribution
uniq_keys = df_unique[id_cols].astype(str).agg("||".join, axis=1)
df_unique = df_unique.copy()
df_unique["n_copies"] = uniq_keys.map(copy_map)

copy_summary = (
    df_unique.groupby("n_copies")
    .agg(unique_records=("target", "size"), rows=("n_copies", lambda s: int(s.iloc[0] * len(s))))
    .reset_index()
    .rename(columns={"n_copies": "copies"})
)
# fix rows
copy_summary["rows"] = copy_summary["copies"] * copy_summary["unique_records"]
copy_summary.to_csv(f"{OUT1}/Table_C1_duplicates.csv", index=False)
print(copy_summary.to_string(index=False))

# Outcome by copy count
out_by_copy = (
    df_unique.groupby("n_copies")
    .agg(
        Negative=("target", lambda s: (s == 0).sum()),
        Positive=("target", lambda s: (s == 1).sum()),
        unique_records=("target", "size"),
    )
    .reset_index()
)
out_by_copy["Rows"] = out_by_copy["n_copies"] * out_by_copy["unique_records"]
out_by_copy["pct_positive"] = (
    out_by_copy["Positive"] / out_by_copy["unique_records"] * 100
).round(1)
out_by_copy.to_csv(f"{OUT2}/A_copies_by_outcome.csv", index=False)

# Working frame = unique records only
data = df_unique.drop(columns=[c for c in ["_rowkey"] if c in df_unique.columns]).copy()
print(f"    Analytic n={len(data)}  pos={data['target'].sum()}  "
      f"rate={data['target'].mean():.3f}")

# ---------------------------------------------------------------------------
# 3. Integrity audit: lab leakage + facility purity
# ---------------------------------------------------------------------------
print("\n[3] Integrity audit (leakage + purity)")

def find_col(df, *needles):
    for c in df.columns:
        cl = c.lower()
        if all(n.lower() in cl for n in needles):
            return c
    return None

lab_col = find_col(data, "rate", "malaria") or find_col(data, "infection")
net_col = find_col(data, "treated", "net") or find_col(data, "net")
grade_col = find_col(data, "complicated") or find_col(data, "grade")
elec_col = find_col(data, "electric")
labeq_col = find_col(data, "lab", "equip") or find_col(data, "equipment")
doc_col = find_col(data, "doctor")
san_col = find_col(data, "sanit")
loc_col = find_col(data, "location") or find_col(data, "urban")
season_col = find_col(data, "season") or find_col(data, "rain")
preg_col = find_col(data, "pregnan")
complaint_col = find_col(data, "complaint") or find_col(data, "diagnos") or find_col(data, "symptom")

print("    Column map:")
for name, col in [
    ("lab", lab_col), ("net", net_col), ("grade", grade_col), ("elec", elec_col),
    ("labeq", labeq_col), ("doctor", doc_col), ("sanit", san_col), ("loc", loc_col),
    ("season", season_col), ("preg", preg_col), ("complaint", complaint_col),
]:
    print(f"      {name:10s} -> {col}")

def purity_with_outcome(series, y):
    """Max of agreement if series is treated as predicted label (0/1 or thresholded)."""
    s = series.copy()
    if s.dtype == object:
        # binary-like strings
        su = s.astype(str).str.strip().str.lower()
        # try yes/no, available/not, urban/rural etc — map modal class alignment
        # simpler: factorize and test both polarities
        codes, uniques = pd.factorize(su)
        if len(uniques) <= 1:
            return 1.0
        pred = (codes == codes.max()).astype(int)  # arbitrary polarity
        acc1 = (pred == y.values).mean()
        acc2 = ((1 - pred) == y.values).mean()
        return max(acc1, acc2)
    # numeric
    if pd.api.types.is_numeric_dtype(s):
        # if looks like 0/1
        vals = s.dropna().unique()
        if set(np.unique(vals)).issubset({0, 1, 0.0, 1.0}):
            pred = s.fillna(0).astype(int)
            acc1 = (pred == y.values).mean()
            acc2 = ((1 - pred) == y.values).mean()
            return max(acc1, acc2)
        # threshold search for lab rate style
        best = 0.0
        for t in np.unique(s.dropna()):
            pred = (s >= t).astype(int)
            acc = (pred == y.values).mean()
            best = max(best, acc, 1 - acc)
        return best
    return np.nan

y = data["target"]

audit_rows = []
# Lab leakage at 70
if lab_col is not None:
    lab = pd.to_numeric(data[lab_col], errors="coerce")
    pred70 = (lab >= 70).astype(int)
    pur_lab = (pred70 == y.values).mean()
    audit_rows.append((lab_col, round(pur_lab, 3), "EXCLUDE – label leakage"))
    print(f"    Lab rate>=70 purity={pur_lab:.3f}")

facility_cols = {
    "net": net_col,
    "grade": grade_col,
    "electricity": elec_col,
    "lab_equipment": labeq_col,
    "doctor": doc_col,
    "sanitation": san_col,
    "location": loc_col,
}
for key, col in facility_cols.items():
    if col is None:
        continue
    pur = purity_with_outcome(data[col], y)
    decision = "EXCLUDE – near-deterministic" if pur >= 0.98 else "KEEP"
    audit_rows.append((col, round(pur, 3), decision))
    print(f"    {key:15s} purity={pur:.3f}  {decision}")

if season_col is not None:
    pur_s = purity_with_outcome(data[season_col], y)
    audit_rows.append((season_col, round(pur_s, 3), "KEEP – retained for ablation"))
    print(f"    season         purity={pur_s:.3f}  KEEP")

if preg_col is not None:
    pur_p = purity_with_outcome(data[preg_col], y)
    audit_rows.append((preg_col, round(pur_p, 3), "KEEP"))
    print(f"    pregnancy      purity={pur_p:.3f}  KEEP")

audit_df = pd.DataFrame(audit_rows, columns=["column", "purity", "decision"])
audit_df.to_csv(f"{OUT1}/Table_4_1_integrity_audit.csv", index=False)

# Facility agreement matrix (Appendix C2)
fac_present = [c for c in facility_cols.values() if c is not None]
if fac_present:
    # binary-ize facility cols for agreement
    fac_bin = pd.DataFrame(index=data.index)
    for c in fac_present:
        pur = purity_with_outcome(data[c], y)
        # align polarity to outcome
        s = data[c]
        if pd.api.types.is_numeric_dtype(s):
            pred = s.fillna(0).astype(int)
            if (pred == y.values).mean() < 0.5:
                pred = 1 - pred
        else:
            codes, _ = pd.factorize(s.astype(str).str.lower())
            pred = (codes == codes.max()).astype(int)
            if (pred == y.values).mean() < 0.5:
                pred = 1 - pred
        fac_bin[c] = pred
    fac_bin["outcome"] = y.values
    cols = list(fac_bin.columns)
    agree = pd.DataFrame(index=cols, columns=cols, dtype=float)
    for a in cols:
        for b in cols:
            agree.loc[a, b] = (fac_bin[a] == fac_bin[b]).mean()
    agree.to_csv(f"{OUT1}/Table_C2_facility_agreement.csv")

# ---------------------------------------------------------------------------
# 4. Season audit + season x facility (expanded)
# ---------------------------------------------------------------------------
print("\n[4] Season audit")
if season_col is None:
    raise ValueError("Season column not found")

# binary season
ss = data[season_col]
if pd.api.types.is_numeric_dtype(ss):
    season = (ss.fillna(0) > 0).astype(int)
else:
    # map high-risk season labels to 1 if possible; else factorize polarity by outcome
    codes, uniques = pd.factorize(ss.astype(str).str.strip().str.lower())
    season = pd.Series(codes, index=data.index)
    # pick polarity with higher malaria rate as 1
    rate0 = y[season == 0].mean() if (season == 0).any() else 0
    rate1 = y[season == 1].mean() if (season == 1).any() else 0
    if rate0 > rate1:
        season = 1 - season
    season = season.astype(int)

data["season_rainfall"] = season.values
n1 = int((season == 1).sum())
n0 = int((season == 0).sum())
pos1 = int(y[season == 1].sum())
pos0 = int(y[season == 0].sum())
print(f"    season=1: {pos1}/{n1} pos ({pos1/n1:.3f})")
print(f"    season=0: {pos0}/{n0} pos ({pos0/n0:.3f})")
print(f"    agreement={(season.values == y.values).mean():.3f}")

# Season x facility Cramér V
def cramers_v(x, y):
    from scipy.stats import chi2_contingency
    ct = pd.crosstab(x, y)
    chi2 = chi2_contingency(ct)[0]
    n = ct.values.sum()
    r, k = ct.shape
    return np.sqrt(chi2 / (n * (min(r - 1, k - 1))))

season_fac_rows = []
for key, col in facility_cols.items():
    if col is None:
        continue
    # binary facility aligned earlier logic
    s = data[col]
    if pd.api.types.is_numeric_dtype(s):
        fb = s.fillna(0).astype(int)
    else:
        codes, _ = pd.factorize(s.astype(str).str.lower())
        fb = pd.Series(codes, index=data.index)
    agree = (fb.values == season.values).mean()
    # try flipped
    agree = max(agree, ((1 - fb.values) == season.values).mean())
    try:
        v = cramers_v(season.values, fb.values)
    except Exception:
        v = np.nan
    season_fac_rows.append((key, round(agree, 3), round(float(v), 3) if pd.notna(v) else np.nan))
    print(f"    vs {key:15s} agree={agree:.3f}  V={v:.3f}")

pd.DataFrame(season_fac_rows, columns=["Facility column", "Agreement with season", "Cramer's V"]).to_csv(
    f"{OUT2}/B_season_vs_facility.csv", index=False
)

# ---------------------------------------------------------------------------
# 5. Symptom extraction (original + fixed) + optional manual metrics load
# ---------------------------------------------------------------------------
print("\n[5] Symptom extraction")
if complaint_col is None:
    # synthesize empty complaints
    data["_complaint"] = ""
    complaint_col = "_complaint"

text = data[complaint_col].astype(str).str.lower().fillna("")

# Original (broad) patterns — body_pain matches ache/pain freely
ORIG = {
    "fever": r"fever|febrile|pyrexia",
    "headache": r"head\s*ache|headache",
    "vomiting": r"vomit|emesis|nause",
    "chills": r"chill|rigor|shiver",
    "body_pain": r"pain|ache|myalgia|joint",
    "diarrhea": r"diarr|loose\s*stool",
    "cough": r"cough|catarrh",
    "weakness": r"weak|fatigue|malaise|tired",
}
# Fixed — tighter body_pain; word boundaries preferred
FIXED = {
    "fever": r"fever|febrile|pyrexia",
    "headache": r"head\s*ache|headache",
    "vomiting": r"vomit|emesis|nause",
    "chills": r"chill|rigor|shiver",
    "body_pain": r"body\s*pain|body\s*pains|joint\s*pain|myalgia|generalised\s*body|generalized\s*body|back\s*pain",
    "diarrhea": r"diarr|loose\s*stool",
    "cough": r"cough|catarrh",
    "weakness": r"weak|fatigue|malaise|tired|body\s*weak",
}

import re

def extract(series, patterns):
    out = pd.DataFrame(index=series.index)
    for name, pat in patterns.items():
        out[name] = series.str.contains(pat, regex=True, na=False).astype(int)
    return out

sym_old = extract(text, ORIG)
sym_new = extract(text, FIXED)

comp = []
for s in ORIG:
    o = sym_old[s].mean()
    n = sym_new[s].mean()
    changed = int((sym_old[s] != sym_new[s]).sum())
    comp.append((s, round(o, 3), round(n, 3), changed))
    print(f"    {s:12s} old={o:.3f}  fixed={n:.3f}  changed={changed}")
pd.DataFrame(comp, columns=["Symptom", "Prevalence (original)", "Prevalence (fixed)", "Records that changed"]).to_csv(
    f"{OUT2}/C_extractor_comparison.csv", index=False
)

# Use FIXED symptoms in primary feature matrix
for s in FIXED:
    data[s] = sym_new[s].values

# Pregnancy
if preg_col is not None:
    pr = data[preg_col]
    if pd.api.types.is_numeric_dtype(pr):
        data["pregnancies"] = (pr.fillna(0) > 0).astype(int)
    else:
        data["pregnancies"] = pr.astype(str).str.lower().str.contains("yes|1|true|pregnan").astype(int)
else:
    data["pregnancies"] = 0

FEATURE_COLS = [
    "season_rainfall", "pregnancies",
    "fever", "headache", "vomiting", "chills",
    "body_pain", "diarrhea", "cough", "weakness",
]
print(f"    Feature matrix columns: {FEATURE_COLS}")

# ---------------------------------------------------------------------------
# 6. Train/test split AFTER de-duplication
# ---------------------------------------------------------------------------
print("\n[6] Stratified 80/20 split (seed=42)")
X = data[FEATURE_COLS].astype(float).values
y_arr = data["target"].values
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y_arr, data.index.values,
    test_size=0.20, stratify=y_arr, random_state=SEED,
)
print(f"    Train={len(y_train)}  Test={len(y_test)}  "
      f"train pos={y_train.mean():.3f}  test pos={y_test.mean():.3f}")

# ---------------------------------------------------------------------------
# 7. Models
# ---------------------------------------------------------------------------
def make_models():
    return {
        "Logistic Regression": LogisticRegression(
            penalty="l2", C=1.0, solver="lbfgs", max_iter=1000, random_state=SEED
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_features="sqrt", random_state=SEED, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=3, random_state=SEED
        ),
    }

# ---------------------------------------------------------------------------
# 8. Repeated stratified CV + pooled OOF
# ---------------------------------------------------------------------------
print("\n[8] 5x5 repeated stratified CV + pooled OOF AUC")
rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)

def bootstrap_ci(y_true, y_score, metric_fn, n_boot=N_BOOT, seed=SEED):
    rng = np.random.RandomState(seed)
    stats = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        stats.append(metric_fn(y_true[idx], y_score[idx]))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(np.mean(stats)), float(lo), float(hi)

results = {}
for name, model in make_models().items():
    oof = np.zeros(len(y_train))
    fold_aucs = []
    for fold, (tr, va) in enumerate(rskf.split(X_train, y_train)):
        m = make_models()[name]
        m.fit(X_train[tr], y_train[tr])
        prob = m.predict_proba(X_train[va])[:, 1]
        oof[va] += prob
        fold_aucs.append(roc_auc_score(y_train[va], prob))
    # average OOF over repeats (each sample appears n_repeats times)
    # With RepeatedStratifiedKFold, each index appears n_repeats times in va
    # Simpler approach: collect list of predictions — here we accumulated sums;
    # divide by n_repeats
    oof = oof / 5.0  # n_repeats=5
    oof_auc = roc_auc_score(y_train, oof)
    _, oof_lo, oof_hi = bootstrap_ci(
        y_train, oof, roc_auc_score, n_boot=N_BOOT, seed=SEED
    )
    # held-out test
    final = make_models()[name]
    final.fit(X_train, y_train)
    test_prob = final.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= 0.5).astype(int)
    test_auc = roc_auc_score(y_test, test_prob)
    test_acc = accuracy_score(y_test, test_pred)
    test_prec = precision_score(y_test, test_pred, zero_division=0)
    test_rec = recall_score(y_test, test_pred, zero_division=0)
    test_f1 = f1_score(y_test, test_pred, zero_division=0)
    test_brier = brier_score_loss(y_test, test_prob)
    _, t_lo, t_hi = bootstrap_ci(y_test, test_prob, roc_auc_score, n_boot=N_BOOT, seed=SEED)
    _, a_lo, a_hi = bootstrap_ci(
        y_test, test_pred, lambda yt, yp: accuracy_score(yt, yp), n_boot=N_BOOT, seed=SEED
    )
    results[name] = {
        "model": final,
        "oof": oof,
        "oof_auc": oof_auc,
        "oof_lo": oof_lo,
        "oof_hi": oof_hi,
        "fold_auc_mean": float(np.mean(fold_aucs)),
        "fold_auc_sd": float(np.std(fold_aucs)),
        "test_prob": test_prob,
        "test_pred": test_pred,
        "test_auc": test_auc,
        "t_lo": t_lo,
        "t_hi": t_hi,
        "test_acc": test_acc,
        "a_lo": a_lo,
        "a_hi": a_hi,
        "test_prec": test_prec,
        "test_rec": test_rec,
        "test_f1": test_f1,
        "test_brier": test_brier,
    }
    print(f"    {name:22s}  OOF AUC={oof_auc:.3f} [{oof_lo:.3f},{oof_hi:.3f}]  "
          f"Test AUC={test_auc:.3f}  Acc={test_acc:.3f}")

perf_rows = []
for name, r in results.items():
    perf_rows.append({
        "Model": name,
        "CV AUC mean ± SD": f"{r['fold_auc_mean']:.3f} ± {r['fold_auc_sd']:.3f}",
        "Pooled OOF AUC": round(r["oof_auc"], 3),
        "OOF 95% CI": f"[{r['oof_lo']:.3f}, {r['oof_hi']:.3f}]",
        "Test Acc": round(r["test_acc"], 3),
        "Test AUC": round(r["test_auc"], 3),
        "Test Brier": round(r["test_brier"], 3),
    })
pd.DataFrame(perf_rows).to_csv(f"{OUT1}/Table_4_2_model_performance.csv", index=False)
pd.DataFrame(perf_rows).to_csv(f"{OUT2}/D_pooled_oof_auc.csv", index=False)

# ---------------------------------------------------------------------------
# 9. Paired bootstrap model comparisons
# ---------------------------------------------------------------------------
print("\n[9] Paired bootstrap OOF AUC comparisons")
names = list(results.keys())
pair_rows = []
rng = np.random.RandomState(SEED)
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        a, b = names[i], names[j]
        # actually compare each pair both ways in table as GB-RF etc
        pass
# explicit order
pairs = [
    ("Gradient Boosting", "Random Forest"),
    ("Gradient Boosting", "Logistic Regression"),
    ("Random Forest", "Logistic Regression"),
]
for a, b in pairs:
    sa, sb = results[a]["oof"], results[b]["oof"]
    deltas = []
    n = len(y_train)
    for _ in range(N_BOOT):
        idx = rng.randint(0, n, n)
        if len(np.unique(y_train[idx])) < 2:
            continue
        deltas.append(roc_auc_score(y_train[idx], sa[idx]) - roc_auc_score(y_train[idx], sb[idx]))
    deltas = np.array(deltas)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    # two-sided p: proportion of bootstrap deltas crossing 0, doubled one-tail style
    p = 2 * min((deltas <= 0).mean(), (deltas >= 0).mean())
    pair_rows.append({
        "Comparison": f"{a} − {b}",
        "AUC difference": round(float(np.mean(deltas)), 3),
        "95% CI": f"[{lo:.3f}, {hi:.3f}]",
        "Bootstrap p": round(float(p), 3),
    })
    print(f"    {a} − {b}: Δ={np.mean(deltas):.3f} [{lo:.3f},{hi:.3f}] p={p:.3f}")
pd.DataFrame(pair_rows).to_csv(f"{OUT1}/Table_model_comparisons.csv", index=False)
pd.DataFrame(pair_rows).to_csv(f"{OUT2}/D_pairwise_comparisons.csv", index=False)

# ---------------------------------------------------------------------------
# 10. Ablation: season only / without season / symptoms only
# ---------------------------------------------------------------------------
print("\n[10] Feature-set ablation (pooled OOF)")

def oof_auc_for_features(cols):
    Xs = data.loc[data.index.isin(idx_train), cols].astype(float).values
    ys = data.loc[data.index.isin(idx_train), "target"].values
    # align with y_train order
    # rebuild using same split indices on full data order is safer
    # Use X_train columns by name
    col_idx = [FEATURE_COLS.index(c) for c in cols]
    Xs = X_train[:, col_idx]
    ys = y_train
    out = {}
    for name in make_models():
        oof = np.zeros(len(ys))
        for tr, va in rskf.split(Xs, ys):
            m = make_models()[name]
            if Xs.shape[1] == 1:
                m.fit(Xs[tr], ys[tr])
                oof[va] += m.predict_proba(Xs[va])[:, 1]
            else:
                m.fit(Xs[tr], ys[tr])
                oof[va] += m.predict_proba(Xs[va])[:, 1]
        oof /= 5.0
        out[name] = roc_auc_score(ys, oof)
    return out

symptom_cols = ["fever", "headache", "vomiting", "chills", "body_pain", "diarrhea", "cough", "weakness"]
sets = {
    "All ten features": FEATURE_COLS,
    "Season only": ["season_rainfall"],
    "Without season": [c for c in FEATURE_COLS if c != "season_rainfall"],
    "Symptoms only": symptom_cols,
}
abl_rows = []
for set_name, cols in sets.items():
    aucs = oof_auc_for_features(cols)
    row = {"Feature set": set_name}
    for k, v in aucs.items():
        row[k] = round(v, 3)
        print(f"    {set_name:20s} {k:22s} AUC={v:.3f}")
    abl_rows.append(row)
pd.DataFrame(abl_rows).to_csv(f"{OUT1}/Table_4_3_ablation.csv", index=False)

# Season-only AUC on full unique (rule)
season_rule_acc = ((data["season_rainfall"].values == 1) == (data["target"].values == 1)).mean()
# actually accuracy of predict positive when season=1
sr_pred = data["season_rainfall"].values
season_acc = (sr_pred == data["target"].values).mean()
season_auc = roc_auc_score(data["target"].values, sr_pred.astype(float))
print(f"    Season rule on all 608: acc={season_acc:.3f}  auc={season_auc:.3f}")

# ---------------------------------------------------------------------------
# 11. Thresholds + rule baselines
# ---------------------------------------------------------------------------
print("\n[11] Thresholds and rule baselines")
best_name = max(results, key=lambda n: results[n]["oof_auc"])
oof = results[best_name]["oof"]
thr_rows = []
for thr in [0.3, 0.4, 0.5, 0.6, 0.7]:
    pred = (oof >= thr).astype(int)
    tp = ((pred == 1) & (y_train == 1)).sum()
    tn = ((pred == 0) & (y_train == 0)).sum()
    fp = ((pred == 1) & (y_train == 0)).sum()
    fn = ((pred == 0) & (y_train == 1)).sum()
    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    ppv = tp / (tp + fp) if (tp + fp) else np.nan
    npv = tn / (tn + fn) if (tn + fn) else np.nan
    acc = (tp + tn) / len(y_train)
    thr_rows.append({
        "Rule or threshold": f"{best_name} p ≥ {thr}",
        "Sensitivity": round(sens, 3),
        "Specificity": round(spec, 3),
        "PPV": round(ppv, 3),
        "NPV": round(npv, 3),
        "Accuracy": round(acc, 3),
    })

# Full-cohort rules on 608
yt = data["target"].values
# everyone positive
thr_rows.append({
    "Rule or threshold": "Baseline: everyone positive",
    "Sensitivity": 1.0, "Specificity": 0.0,
    "PPV": round(yt.mean(), 3), "NPV": np.nan,
    "Accuracy": round(yt.mean(), 3),
})
# fever only
fever_pred = data["fever"].values
thr_rows.append({
    "Rule or threshold": "Baseline: fever = malaria",
    "Sensitivity": round(((fever_pred == 1) & (yt == 1)).sum() / max((yt == 1).sum(), 1), 3),
    "Specificity": round(((fever_pred == 0) & (yt == 0)).sum() / max((yt == 0).sum(), 1), 3),
    "PPV": round(((fever_pred == 1) & (yt == 1)).sum() / max((fever_pred == 1).sum(), 1), 3),
    "NPV": round(((fever_pred == 0) & (yt == 0)).sum() / max((fever_pred == 0).sum(), 1), 3),
    "Accuracy": round((fever_pred == yt).mean(), 3),
})
# season rule
sp = data["season_rainfall"].values
thr_rows.append({
    "Rule or threshold": "Baseline: season = 1 → malaria",
    "Sensitivity": round(((sp == 1) & (yt == 1)).sum() / max((yt == 1).sum(), 1), 3),
    "Specificity": round(((sp == 0) & (yt == 0)).sum() / max((yt == 0).sum(), 1), 3),
    "PPV": round(((sp == 1) & (yt == 1)).sum() / max((sp == 1).sum(), 1), 3),
    "NPV": round(((sp == 0) & (yt == 0)).sum() / max((sp == 0).sum(), 1), 3),
    "Accuracy": round((sp == yt).mean(), 3),
})
pd.DataFrame(thr_rows).to_csv(f"{OUT1}/Table_thresholds_rules.csv", index=False)

# Fair test comparison
fair_rows = []
for name, r in results.items():
    pred = r["test_pred"]
    fair_rows.append({
        "Rule/model": name,
        "Sensitivity": round(recall_score(y_test, pred), 3),
        "Specificity": round(((pred == 0) & (y_test == 0)).sum() / max((y_test == 0).sum(), 1), 3),
        "PPV": round(precision_score(y_test, pred, zero_division=0), 3),
        "NPV": round(((pred == 0) & (y_test == 0)).sum() / max((pred == 0).sum(), 1), 3),
        "Accuracy": round(accuracy_score(y_test, pred), 3),
    })
# season on test indices
# map test rows
test_season = data.loc[idx_test, "season_rainfall"].values
fair_rows.append({
    "Rule/model": "Season rule (test)",
    "Sensitivity": round(recall_score(y_test, test_season), 3),
    "Specificity": round(((test_season == 0) & (y_test == 0)).sum() / max((y_test == 0).sum(), 1), 3),
    "PPV": round(precision_score(y_test, test_season, zero_division=0), 3),
    "NPV": round(((test_season == 0) & (y_test == 0)).sum() / max((test_season == 0).sum(), 1), 3),
    "Accuracy": round(accuracy_score(y_test, test_season), 3),
})
pd.DataFrame(fair_rows).to_csv(f"{OUT1}/Table_fair_test_comparison.csv", index=False)

# ---------------------------------------------------------------------------
# 12. Permutation importance (OOF-style on held-out for speed + report)
# ---------------------------------------------------------------------------
print("\n[12] Permutation importance")
for name, r in results.items():
    m = r["model"]
    imp = permutation_importance(
        m, X_test, y_test, n_repeats=N_PERM, scoring="roc_auc", random_state=SEED, n_jobs=-1
    )
    imp_df = pd.DataFrame({
        "feature": FEATURE_COLS,
        "importance_mean": imp.importances_mean,
        "importance_std": imp.importances_std,
    }).sort_values("importance_mean", ascending=False)
    # direction: positive rate present vs absent on full unique
    dirs = []
    for f in FEATURE_COLS:
        present = data.loc[data[f] == 1, "target"].mean()
        absent = data.loc[data[f] == 0, "target"].mean()
        dirs.append("raises malaria rate" if present >= absent else "LOWERS malaria rate")
    imp_df["direction"] = [dirs[FEATURE_COLS.index(f)] for f in imp_df["feature"]]
    imp_df.to_csv(f"{OUT1}/Table_permutation_importance.csv" if name == best_name else
                  f"{OUT2}/J_perm_oof_{name.replace(' ', '_')}.csv", index=False)
    print(f"    {name} top feature: {imp_df.iloc[0]['feature']}  "
          f"ΔAUC={imp_df.iloc[0]['importance_mean']:.3f}")

# ---------------------------------------------------------------------------
# 13. Expanded: 100 random hold-outs
# ---------------------------------------------------------------------------
print("\n[13] 100 repeated random hold-outs")
hold_rows = []
for name in list(make_models().keys()) + ["Season rule"]:
    aucs = []
    for rep in range(100):
        Xtr, Xte, ytr, yte, _, ite = train_test_split(
            X, y_arr, data.index.values, test_size=0.2, stratify=y_arr, random_state=1000 + rep
        )
        if name == "Season rule":
            sp = data.loc[ite, "season_rainfall"].values.astype(float)
            if len(np.unique(yte)) < 2:
                continue
            aucs.append(roc_auc_score(yte, sp))
        else:
            m = make_models()[name]
            m.fit(Xtr, ytr)
            pr = m.predict_proba(Xte)[:, 1]
            if len(np.unique(yte)) < 2:
                continue
            aucs.append(roc_auc_score(yte, pr))
    aucs = np.array(aucs)
    hold_rows.append({
        "Model/rule": name,
        "Mean AUC": round(float(aucs.mean()), 3),
        "SD": round(float(aucs.std()), 3),
        "2.5th percentile": round(float(np.percentile(aucs, 2.5)), 3),
        "97.5th percentile": round(float(np.percentile(aucs, 97.5)), 3),
        "Minimum": round(float(aucs.min()), 3),
        "Maximum": round(float(aucs.max()), 3),
    })
    print(f"    {name:22s} mean={aucs.mean():.3f} sd={aucs.std():.3f}")
pd.DataFrame(hold_rows).to_csv(f"{OUT2}/F_repeated_holdout.csv", index=False)

# ---------------------------------------------------------------------------
# 14. Expanded: imbalance strategies (in-fold)
# ---------------------------------------------------------------------------
print("\n[14] Class-imbalance sensitivity (in-fold)")
try:
    from imblearn.over_sampling import RandomOverSampler, SMOTE
    HAS_IMB = True
except ImportError:
    HAS_IMB = False
    print("    imblearn not installed — skipping SMOTE/oversample (pip install imbalanced-learn)")

imb_rows = []
strategies = ["No resampling (adopted)"]
if HAS_IMB:
    strategies += ["Class weight = balanced", "Random over-sampling (in fold)", "SMOTE (in fold)"]
else:
    strategies += ["Class weight = balanced"]

for name in make_models():
    for strat in strategies:
        oof = np.zeros(len(y_train))
        for tr, va in rskf.split(X_train, y_train):
            Xtr, ytr = X_train[tr], y_train[tr]
            if strat == "Class weight = balanced":
                if "Logistic" in name:
                    m = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs",
                                           max_iter=1000, class_weight="balanced", random_state=SEED)
                elif "Random" in name:
                    m = RandomForestClassifier(n_estimators=200, max_features="sqrt",
                                               class_weight="balanced", random_state=SEED, n_jobs=-1)
                else:
                    # GB has no class_weight in older sklearn — sample_weight
                    m = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1,
                                                   max_depth=3, random_state=SEED)
                    sw = np.where(ytr == 1, 1.0, (ytr == 1).sum() / max((ytr == 0).sum(), 1))
                    m.fit(Xtr, ytr, sample_weight=sw)
                    oof[va] += m.predict_proba(X_train[va])[:, 1]
                    continue
            elif strat.startswith("Random over") and HAS_IMB:
                ros = RandomOverSampler(random_state=SEED)
                Xtr, ytr = ros.fit_resample(Xtr, ytr)
                m = make_models()[name]
            elif strat.startswith("SMOTE") and HAS_IMB:
                sm = SMOTE(random_state=SEED)
                Xtr, ytr = sm.fit_resample(Xtr, ytr)
                m = make_models()[name]
            else:
                m = make_models()[name]
            m.fit(Xtr, ytr)
            oof[va] += m.predict_proba(X_train[va])[:, 1]
        oof /= 5.0
        auc = roc_auc_score(y_train, oof)
        brier = brier_score_loss(y_train, oof)
        # crude calibration slope via logit linear fit
        from sklearn.linear_model import LinearRegression
        eps = 1e-6
        logit = np.log(np.clip(oof, eps, 1 - eps) / np.clip(1 - oof, eps, 1 - eps))
        lr = LinearRegression().fit(logit.reshape(-1, 1), y_train)
        slope, intercept = float(lr.coef_[0]), float(lr.intercept_)
        pred = (oof >= 0.5).astype(int)
        sens = recall_score(y_train, pred)
        spec = ((pred == 0) & (y_train == 0)).sum() / max((y_train == 0).sum(), 1)
        imb_rows.append({
            "Model": name, "Strategy": strat,
            "Pooled OOF AUC": round(auc, 3),
            "Brier": round(brier, 3),
            "Cal. slope": round(slope, 3),
            "Cal. intercept": round(intercept, 3),
            "Sensitivity": round(sens, 3),
            "Specificity": round(spec, 3),
        })
        print(f"    {name:20s} {strat:30s} AUC={auc:.3f} Brier={brier:.3f}")
pd.DataFrame(imb_rows).to_csv(f"{OUT2}/G_imbalance_comparison.csv", index=False)

# ---------------------------------------------------------------------------
# 15. Expanded: duplication sensitivity (row-level vs unique)
# ---------------------------------------------------------------------------
print("\n[15] Duplication sensitivity (summary experiments)")
# Full 2121 with engineered features only (no leak cols)
# Rebuild features on full df before unique
text_full = df[complaint_col].astype(str).str.lower().fillna("") if complaint_col in df.columns else pd.Series("", index=df.index)
sym_full = extract(text_full, FIXED)
df_eng = df.copy()
for s in FIXED:
    df_eng[s] = sym_full[s].values
# season on full
ss_full = df[season_col] if season_col in df.columns else 0
if pd.api.types.is_numeric_dtype(ss_full):
    df_eng["season_rainfall"] = (ss_full.fillna(0) > 0).astype(int)
else:
    codes, _ = pd.factorize(ss_full.astype(str).str.lower())
    df_eng["season_rainfall"] = codes
if preg_col in df.columns:
    pr = df[preg_col]
    df_eng["pregnancies"] = (pr.fillna(0) > 0).astype(int) if pd.api.types.is_numeric_dtype(pr) else 0
else:
    df_eng["pregnancies"] = 0

dup_rows = []
for label, frame in [("All 2121 rows (with repeats)", df_eng), ("608 unique rows", data)]:
    Xd = frame[FEATURE_COLS].astype(float).values
    yd = frame["target"].values
    for mname, mfactory in [
        ("Random Forest", lambda: RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)),
        ("Gaussian NB", lambda: GaussianNB()),
        ("Gradient Boosting", lambda: GradientBoostingClassifier(n_estimators=100, random_state=SEED)),
    ]:
        aucs, accs = [], []
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        for tr, te in skf.split(Xd, yd):
            m = mfactory()
            m.fit(Xd[tr], yd[tr])
            pr = m.predict_proba(Xd[te])[:, 1]
            pred = (pr >= 0.5).astype(int)
            if len(np.unique(yd[te])) < 2:
                continue
            aucs.append(roc_auc_score(yd[te], pr))
            accs.append(accuracy_score(yd[te], pred))
        dup_rows.append({
            "Rows": label,
            "Feature set": "Final 10 engineered features (the study's feature set)",
            "Model": mname,
            "Accuracy (mean ± SD)": f"{np.mean(accs):.3f} ± {np.std(accs):.3f}",
            "AUC (mean ± SD)": f"{np.mean(aucs):.3f} ± {np.std(aucs):.3f}",
        })
        print(f"    {label[:20]:20s} {mname:18s} AUC={np.mean(aucs):.3f}")
pd.DataFrame(dup_rows).to_csv(f"{OUT2}/H_duplication_sensitivity.csv", index=False)

# ---------------------------------------------------------------------------
# 16. Figures
# ---------------------------------------------------------------------------
print("\n[16] Figures")
# Fig 4.1 EDA
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
data["target"].value_counts().sort_index().plot(kind="bar", ax=axes[0], color=["#5DA5DA", "#F15854"])
axes[0].set_title("Outcome distribution (n=608)")
axes[0].set_xticklabels(["Negative", "Positive"], rotation=0)
pd.crosstab(data["season_rainfall"], data["target"], normalize="index").plot(
    kind="bar", ax=axes[1], color=["#5DA5DA", "#F15854"]
)
axes[1].set_title("Outcome rate by season")
axes[1].set_xlabel("season_rainfall")
sym_prev = data[symptom_cols].mean().sort_values()
sym_prev.plot(kind="barh", ax=axes[2], color="#4C78A8")
axes[2].set_title("Symptom prevalence")
plt.tight_layout()
fig.savefig(f"{OUT1}/Figure_4_1_EDA.png", dpi=150, bbox_inches="tight")
plt.close()

# Fig 4.2 Performance + ROC
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
metric_names = ["Accuracy", "Precision", "Recall", "F1", "AUC"]
x = np.arange(len(metric_names))
width = 0.25
colors = ["#5DA5DA", "#F15854", "#60BD68"]
for i, (name, col) in enumerate(zip(results.keys(), colors)):
    r = results[name]
    vals = [r["test_acc"], r["test_prec"], r["test_rec"], r["test_f1"], r["test_auc"]]
    axes[0].bar(x + i * width, vals, width, label=name, color=col)
axes[0].set_xticks(x + width)
axes[0].set_xticklabels(metric_names)
axes[0].set_ylim(0.7, 1.0)
axes[0].set_title("Held-out test metrics")
axes[0].legend(fontsize=8)
for name, col in zip(results.keys(), colors):
    fpr, tpr, _ = roc_curve(y_test, results[name]["test_prob"])
    axes[1].plot(fpr, tpr, color=col, lw=2,
                 label=f"{name} ({results[name]['test_auc']:.3f})")
axes[1].plot([0, 1], [0, 1], "k--", alpha=0.4)
axes[1].set_title("ROC curves (test)")
axes[1].set_xlabel("FPR")
axes[1].set_ylabel("TPR")
axes[1].legend(fontsize=8)
plt.tight_layout()
fig.savefig(f"{OUT1}/Figure_4_2_Performance.png", dpi=150, bbox_inches="tight")
plt.close()

# Fig 4.3 Confusion
fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
for ax, (name, col) in zip(axes, zip(results.keys(), colors)):
    cm = confusion_matrix(y_test, results[name]["test_pred"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False)
    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Observed")
plt.tight_layout()
fig.savefig(f"{OUT1}/Figure_4_3_Confusion.png", dpi=150, bbox_inches="tight")
plt.close()

# Fig ablation + calibration (GB)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
# simple bar of ablation for GB
abl_df = pd.DataFrame(abl_rows).set_index("Feature set")
if "Gradient Boosting" in abl_df.columns:
    abl_df["Gradient Boosting"].plot(kind="barh", ax=axes[0], color="#4C78A8")
axes[0].set_title("Ablation (GB OOF AUC)")
axes[0].set_xlim(0.45, 0.9)
# calibration
prob_true, prob_pred = calibration_curve(y_train, results[best_name]["oof"], n_bins=8, strategy="quantile")
axes[1].plot(prob_pred, prob_true, "s-", label=best_name)
axes[1].plot([0, 1], [0, 1], "k--", alpha=0.5)
axes[1].set_title(f"Calibration (OOF) — {best_name}")
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("Observed")
axes[1].legend()
plt.tight_layout()
fig.savefig(f"{OUT1}/Figure_4_4_Ablation_Calibration.png", dpi=150, bbox_inches="tight")
plt.close()

# Forest plot
fig, ax = plt.subplots(figsize=(7, 3.5))
ypos = np.arange(len(results))
for i, name in enumerate(results):
    r = results[name]
    ax.errorbar(r["oof_auc"], i, xerr=[[r["oof_auc"] - r["oof_lo"]], [r["oof_hi"] - r["oof_auc"]]],
                fmt="o", color=colors[i], capsize=4, label=name)
ax.set_yticks(ypos)
ax.set_yticklabels(list(results.keys()))
ax.set_xlabel("Pooled OOF AUC")
ax.set_title("Model comparison (OOF AUC ± 95% CI)")
ax.set_xlim(0.7, 0.9)
plt.tight_layout()
fig.savefig(f"{OUT2}/E_fig_model_comparison_forest.png", dpi=150, bbox_inches="tight")
plt.close()

print("    Saved figures to", OUT1, "and", OUT2)

# ---------------------------------------------------------------------------
# 17. Versions
# ---------------------------------------------------------------------------
import sklearn
import scipy
ver = (
    f"Python {'.'.join(map(str, __import__('sys').version_info[:3]))} | "
    f"pandas {pd.__version__} | numpy {np.__version__} | "
    f"scikit-learn {sklearn.__version__} | scipy {scipy.__version__} | "
    f"matplotlib {__import__('matplotlib').__version__}"
)
with open(f"{OUT2}/K_versions.txt", "w") as f:
    f.write(ver + "\n")
print("\n[17]", ver)

# ---------------------------------------------------------------------------
# FINAL SUMMARY
# ---------------------------------------------------------------------------
print("\n" + "=" * 72)
print("FINAL SUMMARY")
print("=" * 72)
print(f"Unique records analysed          : {len(data)}  (removed {before - after} exact repeats)")
print(f"Best model (pooled OOF AUC)      : {best_name}  {results[best_name]['oof_auc']:.3f}")
print(f"Season-only AUC (ablation)       : see Table_4_3_ablation.csv")
print(f"Season-rule accuracy (n=608)     : {season_acc:.3f}")
print(f"\nOutputs: {os.path.abspath(OUT1)}")
print(f"         {os.path.abspath(OUT2)}")
print("\n✅ Pipeline completed successfully.")
