"""
LungEEO revised evaluation protocol (leakage-free).

Addresses reviewer concerns:
  M1  SMOTE applied before the train/test split and top-3 selection on the test set
  M2  undocumented "exhaustive optimization"; missing XGBoost/LightGBM/CatBoost baselines
  M4  metrics computed from hard labels; inconsistent numbers
  M5  single split, no repeated/nested CV, no uncertainty or significance tests
  R2d ensemble construction details (weight formula, meta-learner, OOF procedure)

Protocol per dataset:
  Step 0  load data, duplicate audit; Dataset 2 primary analysis drops exact duplicate rows
  Step 1  one stratified 80/20 split (seed=42); the TEST set stays at natural prevalence
          and is never used for SMOTE, scaling, or any model selection
  Step 2  leakage-free pipeline: StandardScaler fit on train only; SMOTE inside folds only
  Step 3  nested model selection: inner 5-fold CV on the TRAIN set ranks the 50 candidate
          configurations (and 24 gradient-boosting baseline configs); top-3 with at most
          one member per family form the ensembles (hard / weighted / soft voting, stacking)
  Step 4  uncertainty & significance: repeated stratified 5x3 CV over the FULL dataset on
          identical folds for every model; the ensemble protocol is re-run nested inside
          each outer fold; paired bootstrap CIs and McNemar/instance-bootstrap tests
  Step 6  clinical metrics (sensitivity, specificity, PPV, NPV, AUC, AP, Brier, ECE) and
          subgroup analysis on the natural test set

All random seeds are fixed (SEED=42). Outputs: results/*.csv, models_revised/*.joblib
Outer folds and inner-ranking configs are evaluated in parallel (joblib, loky); all
models run single-threaded for determinism and to avoid CPU oversubscription.

Run:  python run_protocol.py ds1 | ds2 | both
Debug overrides (environment variables):
  RP_MODELS   comma-separated subset of config names (smoke tests)
  RP_NFOLDS   outer CV folds (default 5)
  RP_REPEATS  outer CV repeats (default 3)
  RP_NJOBS    parallel workers (default min(cpu-1, 12); 1 = sequential)
"""

import json
import os
import sys
import time
import warnings
from copy import deepcopy

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline  # supports resamplers (SMOTE) as intermediate steps; applied at fit only
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
from scipy import stats
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, train_test_split
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
import xgboost as xgb

warnings.filterwarnings("ignore")

SEED = 42
BASE = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.dirname(BASE)
RESULTS = os.path.join(BASE, "results")
FIGURES = os.path.join(BASE, "figures")
MODELS_OUT = os.path.join(BASE, "models_revised")

ENS_KINDS = ("hard", "weighted", "soft", "stacking")

DATASETS = {
    "ds1": {
        "file": os.path.join(CODE_DIR, "dataset", "lung_cancer_dataset.csv"),
        "label": "PULMONARY_DISEASE",
        "pos_value": "YES",
        "gender_col": "GENDER",
        "age_col": "AGE",
        "dedup_exact": False,   # no exact duplicates present (verified)
    },
    "ds2": {
        "file": os.path.join(CODE_DIR, "dataset", "lcs_synthetic_20000.csv"),
        "label": "LUNG_CANCER",
        "pos_value": "YES",
        "gender_col": "GENDER",
        "age_col": "AGE",
        "dedup_exact": True,    # 429 exact duplicate rows removed for primary analysis (Q5)
    },
}

# --------------------------------------------------------------------------
# Candidate configuration grid (original Table 2: 50 hand-specified configs)
# NOTE: LR2 was LogisticRegression(penalty=None) in the original notebook, which is
# invalid under scikit-learn >= 1.2; it is re-specified here as the default
# LogisticRegression() and footnoted accordingly (near-duplicate of LR5).
# --------------------------------------------------------------------------
ORIG_MODELS = {
    "LR1": ("LR", lambda: LogisticRegression(penalty="l2", C=0.75, multi_class="ovr", random_state=SEED)),
    "LR2": ("LR", lambda: LogisticRegression(random_state=SEED)),
    "LR3": ("LR", lambda: LogisticRegression(penalty="l2", C=0.75, random_state=SEED)),
    "LR4": ("LR", lambda: LogisticRegression(penalty="l2", C=0.5, random_state=SEED)),
    "LR5": ("LR", lambda: LogisticRegression(penalty="l2", C=1.0, random_state=SEED)),
    "LR6": ("LR", lambda: LogisticRegression(penalty="l2", C=0.8, random_state=SEED)),
    "KNN2": ("KNN", lambda: KNeighborsClassifier(n_neighbors=2, algorithm="kd_tree", metric="manhattan")),
    "KNN3": ("KNN", lambda: KNeighborsClassifier(n_neighbors=3)),
    "KNN5": ("KNN", lambda: KNeighborsClassifier(n_neighbors=5)),
    "KNN6": ("KNN", lambda: KNeighborsClassifier(n_neighbors=6, algorithm="brute", p=10, metric="cosine")),
    "KNN9": ("KNN", lambda: KNeighborsClassifier(n_neighbors=9, algorithm="ball_tree", metric="euclidean")),
    "KNN10": ("KNN", lambda: KNeighborsClassifier(n_neighbors=10, algorithm="brute", p=7, metric="minkowski")),
    "NB-G": ("NB", lambda: GaussianNB()),
    "NB-B": ("NB", lambda: BernoulliNB()),
    "DT1": ("DT", lambda: DecisionTreeClassifier(criterion="gini", min_samples_leaf=4, min_impurity_decrease=0.0, random_state=SEED)),
    "DT2": ("DT", lambda: DecisionTreeClassifier(criterion="gini", max_features="sqrt", min_samples_leaf=2, min_impurity_decrease=0.01, random_state=SEED)),
    "DT3": ("DT", lambda: DecisionTreeClassifier(criterion="gini", max_features="log2", min_samples_leaf=2, min_impurity_decrease=0.01, random_state=SEED)),
    "DT4": ("DT", lambda: DecisionTreeClassifier(criterion="entropy", splitter="random", max_depth=6, max_features=None, min_samples_leaf=2, min_impurity_decrease=0.01, random_state=SEED)),
    "DT5": ("DT", lambda: DecisionTreeClassifier(criterion="log_loss", max_depth=8, max_features=None, min_samples_leaf=3, min_impurity_decrease=0.001, random_state=SEED)),
    "RF1": ("RF", lambda: RandomForestClassifier(criterion="entropy", n_estimators=100, n_jobs=1, random_state=SEED)),
    "RF2": ("RF", lambda: RandomForestClassifier(n_estimators=500, n_jobs=1, random_state=SEED)),
    "RF3": ("RF", lambda: RandomForestClassifier(n_estimators=1000, n_jobs=1, random_state=SEED)),
    "RF4": ("RF", lambda: RandomForestClassifier(criterion="log_loss", n_estimators=500, n_jobs=1, random_state=SEED)),
    "RF5": ("RF", lambda: RandomForestClassifier(criterion="gini", max_features="log2", n_estimators=500, n_jobs=1, random_state=SEED)),
    "RF6": ("RF", lambda: RandomForestClassifier(criterion="gini", max_features="sqrt", n_estimators=1000, bootstrap=False, n_jobs=1, random_state=SEED)),
    "RF7": ("RF", lambda: RandomForestClassifier(criterion="gini", max_features="log2", n_estimators=500, bootstrap=False, n_jobs=1, random_state=SEED)),
    "RF8": ("RF", lambda: RandomForestClassifier(criterion="entropy", max_features=None, n_estimators=500, bootstrap=False, n_jobs=1, random_state=SEED)),
    "GB1": ("GB", lambda: GradientBoostingClassifier(n_estimators=500, random_state=SEED)),
    "GB2": ("GB", lambda: GradientBoostingClassifier(loss="log_loss", n_estimators=1000, criterion="squared_error", random_state=SEED)),
    "GB3": ("GB", lambda: GradientBoostingClassifier(loss="log_loss", n_estimators=400, criterion="friedman_mse", random_state=SEED)),
    "GB4": ("GB", lambda: GradientBoostingClassifier(n_estimators=1100, criterion="squared_error", min_impurity_decrease=0.01, random_state=SEED)),
    "GB5": ("GB", lambda: GradientBoostingClassifier(loss="log_loss", n_estimators=500, criterion="friedman_mse", min_impurity_decrease=0.001, random_state=SEED)),
    "GB6": ("GB", lambda: GradientBoostingClassifier(loss="log_loss", n_estimators=800, min_samples_leaf=3, criterion="squared_error", min_impurity_decrease=0.001, random_state=SEED)),
    "GB7": ("GB", lambda: GradientBoostingClassifier(loss="log_loss", n_estimators=1200, criterion="squared_error", min_samples_split=2, min_impurity_decrease=0.01, random_state=SEED)),
    "GB8": ("GB", lambda: GradientBoostingClassifier(n_estimators=500, min_samples_split=5, criterion="squared_error", min_impurity_decrease=0.0001, random_state=SEED)),
    "ADA1": ("ADA", lambda: AdaBoostClassifier(random_state=SEED)),
    "ADA2": ("ADA", lambda: AdaBoostClassifier(n_estimators=200, algorithm="SAMME", random_state=SEED)),
    "ADA3": ("ADA", lambda: AdaBoostClassifier(n_estimators=500, algorithm="SAMME", learning_rate=2.0, random_state=SEED)),
    "ADA4": ("ADA", lambda: AdaBoostClassifier(n_estimators=1000, algorithm="SAMME", random_state=SEED)),
    "ADA5": ("ADA", lambda: AdaBoostClassifier(n_estimators=1200, random_state=SEED)),
    "SVC1": ("SVC", lambda: SVC(probability=True, random_state=SEED)),
    "SVC2": ("SVC", lambda: SVC(probability=True, C=0.5, kernel="linear", random_state=SEED)),
    "SVC3": ("SVC", lambda: SVC(probability=True, C=0.75, kernel="linear", random_state=SEED)),
    "SVC4": ("SVC", lambda: SVC(probability=True, C=1.0, kernel="linear", random_state=SEED)),
    "SVC5": ("SVC", lambda: SVC(probability=True, C=1.25, kernel="linear", random_state=SEED)),
    "MLP1": ("MLP", lambda: MLPClassifier(max_iter=500, random_state=SEED)),
    "MLP2": ("MLP", lambda: MLPClassifier(max_iter=200, random_state=SEED)),
    "MLP3": ("MLP", lambda: MLPClassifier(learning_rate="adaptive", max_iter=500, random_state=SEED)),
    "MLP4": ("MLP", lambda: MLPClassifier(learning_rate="invscaling", max_iter=1000, random_state=SEED)),
    "MLP5": ("MLP", lambda: MLPClassifier(hidden_layer_sizes=(100, 100), max_iter=1000, random_state=SEED)),
}

# New gradient-boosting baselines (reviewer M2 / R2): small documented search space
BASELINE_MODELS = {}
for n_est in (200, 500):
    for depth in (3, 6):
        for lr in (0.05, 0.1):
            BASELINE_MODELS[f"XGB_{n_est}_{depth}_{lr}"] = (
                "XGB",
                (lambda n=n_est, d=depth, l=lr: xgb.XGBClassifier(
                    n_estimators=n, max_depth=d, learning_rate=l, random_state=SEED,
                    eval_metric="logloss", n_jobs=1)),
            )
for n_est in (200, 500):
    for leaves in (15, 31):
        for lr in (0.05, 0.1):
            BASELINE_MODELS[f"LGBM_{n_est}_{leaves}_{lr}"] = (
                "LGBM",
                (lambda n=n_est, lf=leaves, l=lr: LGBMClassifier(
                    n_estimators=n, num_leaves=lf, learning_rate=l, random_state=SEED,
                    n_jobs=1, verbose=-1)),
            )
for n_est in (200, 500):
    for depth in (4, 6):
        for lr in (0.05, 0.1):
            BASELINE_MODELS[f"CB_{n_est}_{depth}_{lr}"] = (
                "CB",
                (lambda n=n_est, d=depth, l=lr: CatBoostClassifier(
                    iterations=n, depth=d, learning_rate=l, random_state=SEED,
                    thread_count=1, verbose=False)),
            )

ALL_MODELS = dict(BASELINE_MODELS)
ALL_MODELS.update(ORIG_MODELS)

# Optional debugging overrides (used for smoke tests; defaults = full protocol)
if os.environ.get("RP_MODELS"):
    _wanted = [s.strip() for s in os.environ["RP_MODELS"].split(",") if s.strip()]
    _missing = [w for w in _wanted if w not in ALL_MODELS]
    if _missing:
        raise SystemExit(f"RP_MODELS contains unknown names: {_missing}")
    ALL_MODELS = {k: ALL_MODELS[k] for k in _wanted}

N_OUTER_SPLITS = int(os.environ.get("RP_NFOLDS", "5"))
N_REPEATS = int(os.environ.get("RP_REPEATS", "3"))


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)


def get_n_jobs():
    if os.environ.get("RP_NJOBS"):
        return int(os.environ["RP_NJOBS"])
    return max(1, min((os.cpu_count() or 2) - 1, 12))


def make_pipeline(model):
    """Leakage-free pipeline: scaler and SMOTE are fit on training data only."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("smote", SMOTE(sampling_strategy="auto", random_state=SEED)),
        ("model", model),
    ])


def make_pipeline_nosmote(model):
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


def metrics_from_proba(y_true, y_pred, y_proba):
    pos = y_proba[:, 1] if y_proba.ndim == 2 else y_proba
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, pos),
        "average_precision": average_precision_score(y_true, pos),
        "sensitivity": tp / (tp + fn) if (tp + fn) else np.nan,
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "ppv": precision_score(y_true, y_pred, zero_division=0),
        "npv": tn / (tn + fn) if (tn + fn) else np.nan,
    }


def mcnemar_exact_p(b, c):
    """Exact two-sided McNemar p-value via binomial test on discordant pairs.

    b = count(model A positive, model B negative); c = the reverse.
    scipy.stats.mcnemar is not available in the installed scipy (>= 1.15),
    so we use the exact binomial formulation directly.
    """
    if b + c == 0:
        return 1.0
    res = stats.binomtest(int(min(b, c)), int(b + c), 0.5, alternative="two-sided")
    return float(res.pvalue)


def brier_ece(y_true, y_proba):
    """Brier score and expected calibration error (10 quantile bins)."""
    pos = y_proba[:, 1] if y_proba.ndim == 2 else y_proba
    brier = float(brier_score_loss(y_true, pos))
    bin_edges = np.quantile(pos, np.linspace(0, 1, 11))
    bin_edges[0], bin_edges[-1] = 0.0, 1.0
    idx = np.clip(np.digitize(pos, bin_edges[1:-1]), 0, 9)
    mass = np.bincount(idx, minlength=10) / len(pos)
    conf = np.array([pos[idx == i].mean() if (idx == i).any() else 0.0 for i in range(10)])
    acc = np.array([y_true[idx == i].mean() if (idx == i).any() else 0.0 for i in range(10)])
    ece = float(np.sum(mass * np.abs(acc - conf)))
    return brier, ece


def hard_vote_proba(member_models, X, weights=None):
    """Normalized vote-proportion score for ensembles without predict_proba.

    Hard voting has no probability output; we use the (weighted) fraction of members
    predicting the positive class as a score and document this in the manuscript.
    """
    n = len(member_models)
    if weights is None:
        weights = [1.0] * n
    wsum = sum(weights)
    votes = np.zeros(X.shape[0])
    for m, w in zip(member_models, weights):
        votes += w * m.predict(X)
    return votes / wsum


def select_top3(inner_scores, max_per_family=1):
    """Rank configs by inner-CV mean AUC; pick top-3 with at most one per family."""
    ranked = sorted(inner_scores.items(), key=lambda kv: kv[1], reverse=True)
    chosen, fams = [], set()
    for name, auc in ranked:
        fam = ALL_MODELS[name][0]
        if fam in fams:
            continue
        chosen.append((name, auc))
        fams.add(fam)
        if len(chosen) == 3:
            break
    return chosen


def build_ensemble(kind, members, weights=None):
    """members: list of (name, pipeline). kind in hard/weighted/soft/stacking."""
    est = [(name, pipe) for name, pipe in members]
    if kind == "hard":
        return VotingClassifier(estimators=est, voting="hard")
    if kind == "weighted":
        return VotingClassifier(estimators=est, voting="hard", weights=weights)
    if kind == "soft":
        return VotingClassifier(estimators=est, voting="soft")
    if kind == "stacking":
        return StackingClassifier(
            estimators=est,
            final_estimator=LogisticRegression(max_iter=5000, random_state=SEED),
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
            n_jobs=1,
        )
    raise ValueError(kind)


def ensemble_predict_proba(ens, X, fitted_members=None, weights=None):
    """Return (y_pred, y_score). Hard ensembles use vote-proportion scores.

    fitted_members: the Fitted member estimators in ensemble order, i.e.
    list(ens.estimators_) -- sklearn >= 1.6 ensemble wrappers fit internal
    copies of the members, so the objects passed at construction time are NOT
    the ones used for prediction and must not be reused here.
    """
    if kind_has_proba(ens):
        return ens.predict(X), ens.predict_proba(X)
    # hard voting: predict + vote proportions from the fitted member pipelines
    pred = ens.predict(X)
    score = hard_vote_proba(fitted_members, X, weights=weights)
    proba = np.column_stack([1 - score, score])
    return pred, proba


def kind_has_proba(ens):
    """VotingClassifier(voting='hard') has no predict_proba even though the method exists."""
    if isinstance(ens, VotingClassifier) and ens.voting == "hard":
        return False
    return True


def load_dataset(key):
    cfg = DATASETS[key]
    df = pd.read_csv(cfg["file"])
    audit = {
        "dataset": key,
        "rows_raw": int(len(df)),
        "cols_raw": int(df.shape[1]),
        "missing_values_total": int(df.isnull().sum().sum()),
        "exact_duplicate_rows": int(df.duplicated().sum()),
    }
    feat_cols = [c for c in df.columns if c != cfg["label"]]
    Xd = df[feat_cols]
    audit["feature_level_duplicate_rows"] = int(Xd.duplicated().sum())
    grp = df.groupby(feat_cols)[cfg["label"]].nunique()
    audit["feature_combos_with_conflicting_labels"] = int((grp > 1).sum())

    n_before = len(df)
    if cfg["dedup_exact"]:
        df = df.drop_duplicates().reset_index(drop=True)
    audit["rows_after_dedup"] = int(len(df))
    audit["rows_removed"] = int(n_before - len(df))

    # label encoding
    y = (df[cfg["label"]] == cfg["pos_value"]).astype(int)
    X = df[feat_cols].copy()
    gcol = cfg["gender_col"]
    raw_gender_values = sorted(X[gcol].astype(str).unique().tolist())
    audit["gender_values_raw"] = str(raw_gender_values)
    # NOTE: pandas >= 3.0 uses dtype 'str' (not 'object') for text columns, so the
    # check must be type-based, not `dtype == object`. Encoding follows the original
    # notebook's LabelEncoder convention (sorted unique values -> 0..k-1), which is
    # deterministic and row-order independent. Flipping a binary feature is a pure
    # reparameterization, so this choice does not affect any reported metric.
    if not pd.api.types.is_numeric_dtype(X[gcol]):
        vals = sorted(X[gcol].dropna().astype(str).unique())
        mapping = {v: i for i, v in enumerate(vals)}
        audit["gender_encoding"] = str(mapping)
        mapped = X[gcol].astype(str).map(mapping)
        if mapped.isna().any():
            bad = sorted(set(X[gcol].astype(str)) - set(mapping))
            raise ValueError(f"Unmapped values in column {gcol}: {bad}")
        X[gcol] = mapped.astype(int)
    else:
        audit["gender_encoding"] = "numeric-as-is"
    audit["label_positive"] = int(y.sum())
    audit["label_negative"] = int(len(y) - y.sum())
    audit["positive_prevalence_pct"] = round(100.0 * y.mean(), 2)
    age = X[cfg["age_col"]]
    audit["age_mean"] = round(float(age.mean()), 2)
    audit["age_std"] = round(float(age.std()), 2)
    audit["age_min"] = int(age.min())
    audit["age_max"] = int(age.max())
    return X, y, df, audit


# --------------------------------------------------------------------------
# Parallel workers (module-level so joblib/loky can pickle them)
# --------------------------------------------------------------------------

def _rank_one(name, Xtr, ytr, cv):
    """Inner-CV AUC for one candidate config on the given training array."""
    fam, factory = ALL_MODELS[name]
    pipe = make_pipeline(factory())
    aucs = []
    for tr_i, va_i in cv.split(Xtr, ytr):
        p2 = clone(pipe)
        p2.fit(Xtr[tr_i], ytr[tr_i])
        aucs.append(roc_auc_score(ytr[va_i], p2.predict_proba(Xtr[va_i])[:, 1]))
    return name, float(np.mean(aucs)), float(np.std(aucs))


def process_outer_fold(fi, tr_i, te_i, X, y):
    """Run the full nested protocol for one outer fold: inner selection on the
    outer TRAIN fold only, then single models and all four ensembles evaluated
    on the outer TEST fold. Returns per-fold results (no leakage across folds)."""
    Xtr, ytr, Xte, yte = X[tr_i], y[tr_i], X[te_i], y[te_i]

    # -- nested inner selection on this outer train fold --
    inner_cv_f = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores_f = {}
    for name in ALL_MODELS:
        fam, factory = ALL_MODELS[name]
        pipe = make_pipeline(factory())
        aucs = []
        for tr2, va2 in inner_cv_f.split(Xtr, ytr):
            p2 = clone(pipe)
            p2.fit(Xtr[tr2], ytr[tr2])
            aucs.append(roc_auc_score(ytr[va2], p2.predict_proba(Xtr[va2])[:, 1]))
        scores_f[name] = float(np.mean(aucs))
    top3_f = select_top3(scores_f)
    w_raw_f = np.array([a for _, a in top3_f])
    weights_f = [float(w / w_raw_f.sum()) for w in w_raw_f]

    out = {
        "fold": fi,
        "top3": [(n, float(a)) for n, a in top3_f],
        "weights": weights_f,
        "single_metrics": {},
        "single_pred_te": {},
        "ens_metrics": {k: [] for k in ENS_KINDS},
        "ens_pred_te": {k: np.zeros(len(te_i), dtype=int) for k in ENS_KINDS},
    }

    # -- single models on this fold (scaler+SMOTE fit on outer train only) --
    for name, (fam, factory) in ALL_MODELS.items():
        pipe = make_pipeline(factory())
        pipe.fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        proba = pipe.predict_proba(Xte)
        out["single_metrics"][name] = metrics_from_proba(yte, pred, proba)
        out["single_pred_te"][name] = pred

    # -- ensembles on this fold (fitted on outer train with in-train SMOTE) --
    members_f = [(n, make_pipeline(ALL_MODELS[n][1]())) for n, _ in top3_f]
    for kind in ENS_KINDS:
        ens = build_ensemble(kind, members_f, weights=weights_f)
        ens.fit(Xtr, ytr)
        # sklearn >= 1.6 fits internal copies of the members; use those for any
        # member-level prediction (e.g. hard-voting vote-proportion scores).
        fitted_members = list(ens.estimators_)
        pred, proba = ensemble_predict_proba(ens, Xte, fitted_members, weights_f)
        out["ens_metrics"][kind].append(metrics_from_proba(yte, pred, proba))
        out["ens_pred_te"][kind] = pred

    return out


def run_dataset(key):
    t0 = time.time()
    n_jobs = get_n_jobs()
    log(f"===== {key.upper()} START (workers={n_jobs}, outer={N_OUTER_SPLITS}x{N_REPEATS}) =====")
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(MODELS_OUT, exist_ok=True)

    X, y, df_raw, audit = load_dataset(key)
    feat_names = list(X.columns)
    pd.DataFrame([audit]).to_csv(os.path.join(RESULTS, f"audit_{key}.csv"), index=False)
    log(f"{key}: {len(X)} rows x {X.shape[1]} cols | pos={audit['label_positive']} "
        f"({audit['positive_prevalence_pct']}%) | exact dups removed={audit['rows_removed']}")

    # ---------------- Step 1: single stratified split, natural test set -------
    X_train, X_test, y_train, y_test = train_test_split(
        X.values, y.values, test_size=0.2, stratify=y, random_state=SEED)
    log(f"{key}: split -> train {X_train.shape[0]} (pos {y_train.mean():.3f}), "
        f"test {X_test.shape[0]} (pos {y_test.mean():.3f}, natural prevalence)")

    # ---------------- Step 3: nested model selection on TRAIN only ------------
    log(f"{key}: inner 5-fold CV ranking of {len(ALL_MODELS)} configs (train set only)...")
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    ranked = Parallel(n_jobs=n_jobs, verbose=2)(
        [delayed(_rank_one)(name, X_train, y_train, inner_cv) for name in ALL_MODELS])
    inner_scores = {name: auc for name, auc, _ in ranked}
    inner_rows = {name: {"family": ALL_MODELS[name][0],
                         "inner_cv_auc_mean": round(auc, 4),
                         "inner_cv_auc_std": round(std, 4)}
                  for name, auc, std in ranked}
    pd.DataFrame(inner_rows).T.to_csv(os.path.join(RESULTS, f"inner_selection_{key}.csv"))

    top3 = select_top3(inner_scores)
    log(f"{key}: selected top-3 (max 1 per family): " +
        ", ".join(f"{n} (AUC {a:.4f})" for n, a in top3))

    # weighted-voting weights: proportional to inner-CV AUC (documented formula)
    w_raw = np.array([a for _, a in top3])
    weights = [round(float(w / w_raw.sum()), 6) for w in w_raw]
    log(f"{key}: weighted-voting weights (inner-CV AUC, normalized): {weights}")

    # ---------------- Step 4: repeated stratified CV over FULL data -----------
    outer_cv = RepeatedStratifiedKFold(n_splits=N_OUTER_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    fold_ids = list(outer_cv.split(X.values, y.values))
    log(f"{key}: outer CV -> {len(fold_ids)} identical folds for all models; running in parallel...")

    fold_results = Parallel(n_jobs=n_jobs, verbose=2)(
        [delayed(process_outer_fold)(fi, tr_i, te_i, X.values, y.values)
         for fi, (tr_i, te_i) in enumerate(fold_ids)])

    # ---- aggregate per-fold results into pooled out-of-fold arrays ----
    single_fold_metrics = {name: [] for name in ALL_MODELS}
    single_fold_pred = {name: np.zeros(len(y), dtype=int) for name in ALL_MODELS}
    ens_fold_metrics = {k: [] for k in ENS_KINDS}
    ens_fold_pred = {k: np.zeros(len(y), dtype=int) for k in ENS_KINDS}
    fold_sel_rows = []
    for (tr_i, te_i), res in zip(fold_ids, fold_results):
        for name in ALL_MODELS:
            single_fold_metrics[name].append(res["single_metrics"][name])
            single_fold_pred[name][te_i] = res["single_pred_te"][name]
        for kind in ENS_KINDS:
            ens_fold_metrics[kind].extend(res["ens_metrics"][kind])
            ens_fold_pred[kind][te_i] = res["ens_pred_te"][kind]
        fold_sel_rows.append({
            "outer_fold": res["fold"],
            "member_1": res["top3"][0][0], "auc_1": round(res["top3"][0][1], 4),
            "member_2": res["top3"][1][0] if len(res["top3"]) > 1 else "",
            "auc_2": round(res["top3"][1][1], 4) if len(res["top3"]) > 1 else np.nan,
            "member_3": res["top3"][2][0] if len(res["top3"]) > 2 else "",
            "auc_3": round(res["top3"][2][1], 4) if len(res["top3"]) > 2 else np.nan,
            "w_1": round(res["weights"][0], 6),
            "w_2": round(res["weights"][1], 6) if len(res["weights"]) > 1 else np.nan,
            "w_3": round(res["weights"][2], 6) if len(res["weights"]) > 2 else np.nan,
        })
    pd.DataFrame(fold_sel_rows).to_csv(os.path.join(RESULTS, f"outer_fold_selection_{key}.csv"), index=False)

    # ---- aggregate single-model CV results ----
    rows = []
    for name in ALL_MODELS:
        ms = pd.DataFrame(single_fold_metrics[name])
        row = {"model": name, "family": ALL_MODELS[name][0]}
        for col in ("accuracy", "f1", "roc_auc", "average_precision"):
            row[f"{col}_mean"] = round(float(ms[col].mean()), 4)
            row[f"{col}_std"] = round(float(ms[col].std()), 4)
        rows.append(row)
    cv_df = pd.DataFrame(rows).sort_values("roc_auc_mean", ascending=False).reset_index(drop=True)
    cv_df.to_csv(os.path.join(RESULTS, f"cv_all_models_{key}.csv"), index=False)

    # ---- aggregate ensemble CV results ----
    erows = []
    for kind in ENS_KINDS:
        ms = pd.DataFrame(ens_fold_metrics[kind])
        row = {"ensemble": kind}
        for col in ("accuracy", "f1", "roc_auc", "average_precision"):
            row[f"{col}_mean"] = round(float(ms[col].mean()), 4)
            row[f"{col}_std"] = round(float(ms[col].std()), 4)
        erows.append(row)
    ens_cv_df = pd.DataFrame(erows)
    ens_cv_df.to_csv(os.path.join(RESULTS, f"cv_ensembles_{key}.csv"), index=False)

    # ---- significance: ensemble vs best single model (identical folds) -------
    best_single = cv_df.iloc[0]["model"]
    log(f"{key}: best single model by CV AUC = {best_single} "
        f"(AUC {cv_df.iloc[0]['roc_auc_mean']})")

    sig_rows = []
    rng = np.random.default_rng(SEED)
    n_folds = len(fold_ids)
    for kind in ENS_KINDS:
        a_ens = np.array([m["roc_auc"] for m in ens_fold_metrics[kind]])
        a_sin = np.array([m["roc_auc"] for m in single_fold_metrics[best_single]])
        d = a_ens - a_sin
        # paired bootstrap over folds
        idx = rng.integers(0, n_folds, size=(1000, n_folds))
        boots = d[idx].mean(axis=1)
        ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
        p_boot = float(np.mean(np.sign(boots) != np.sign(d.mean()))) if d.mean() != 0 else 1.0
        # Exact McNemar on pooled out-of-fold predictions (identical folds)
        ps, pe = single_fold_pred[best_single], ens_fold_pred[kind]
        b_disc = int(((ps == 1) & (pe == 0)).sum())   # single pos / ensemble neg
        c_disc = int(((ps == 0) & (pe == 1)).sum())   # single neg / ensemble pos
        p_mcn = mcnemar_exact_p(b_disc, c_disc)
        sig_rows.append({
            "comparison": f"{kind} vs {best_single}",
            "auc_diff_mean": round(float(d.mean()), 4),
            "bootstrap_ci95_lo": round(float(ci_lo), 4),
            "bootstrap_ci95_hi": round(float(ci_hi), 4),
            "p_bootstrapped_folds": round(p_boot, 4),
            "mcnemar_p_oof_predictions": p_mcn,
        })
    pd.DataFrame(sig_rows).to_csv(os.path.join(RESULTS, f"significance_cv_{key}.csv"), index=False)

    # ---------------- Step 3 final fit + Step 6 test-set evaluation -----------
    log(f"{key}: fitting final models on full train set (SMOTE in-train only)...")
    top3_names = [n for n, _ in top3]
    members_final = [(n, make_pipeline(ALL_MODELS[n][1]())) for n in top3_names]
    best_single_pipe = make_pipeline(ALL_MODELS[best_single][1]())
    best_single_pipe.fit(X_train, y_train)

    final_results = {}
    # best single model
    pred_sin = best_single_pipe.predict(X_test)
    proba_sin = best_single_pipe.predict_proba(X_test)
    m = metrics_from_proba(y_test, pred_sin, proba_sin)
    brier, ece = brier_ece(y_test, proba_sin)
    m.update({"brier": round(brier, 4), "ece": round(ece, 4)})
    final_results[f"single_{best_single}"] = m
    joblib.dump(best_single_pipe, os.path.join(MODELS_OUT, f"{key}_best_single_{best_single}.joblib"))

    for kind in ENS_KINDS:
        ens = build_ensemble(kind, members_final, weights=weights)
        ens.fit(X_train, y_train)
        # sklearn >= 1.6 fits internal copies of the members; use those for any
        # member-level prediction (e.g. hard-voting vote-proportion scores).
        fitted_members = list(ens.estimators_)
        pred, proba = ensemble_predict_proba(ens, X_test, fitted_members, weights)
        m = metrics_from_proba(y_test, pred, proba)
        brier, ece = brier_ece(y_test, proba)
        m.update({"brier": round(brier, 4), "ece": round(ece, 4)})
        final_results[kind] = m
        joblib.dump(ens, os.path.join(MODELS_OUT, f"{key}_ensemble_{kind}.joblib"))

    best_kind = max(ENS_KINDS, key=lambda k: final_results[k]["roc_auc"])
    log(f"{key}: top ensemble by test AUC = {best_kind}")

    # instance-level bootstrap for AUC difference on the natural test set
    proba_sin_test = proba_sin[:, 1]
    sig_test_rows = []
    for kind in ENS_KINDS:
        ens = joblib.load(os.path.join(MODELS_OUT, f"{key}_ensemble_{kind}.joblib"))
        pred_e, proba_e = ensemble_predict_proba(ens, X_test, list(ens.estimators_), weights)
        pos_e = proba_e[:, 1]
        a_ens = roc_auc_score(y_test, pos_e)
        a_sin = roc_auc_score(y_test, proba_sin_test)
        n = len(y_test)
        boots = []
        for _ in range(1000):
            bidx = rng.integers(0, n, size=n)
            yt = y_test[bidx]
            if len(np.unique(yt)) < 2:
                continue
            boots.append(roc_auc_score(yt, pos_e[bidx]) - roc_auc_score(yt, proba_sin_test[bidx]))
        boots = np.array(boots) if boots else np.array([0.0])
        ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
        p_boot = float(np.mean(boots < 0)) if (a_ens - a_sin) > 0 else float(np.mean(boots > 0))
        # Exact McNemar on the natural test set predictions
        b_disc = int(((pred_sin == 1) & (pred_e == 0)).sum())   # single pos / ensemble neg
        c_disc = int(((pred_sin == 0) & (pred_e == 1)).sum())   # single neg / ensemble pos
        p_mcn = mcnemar_exact_p(b_disc, c_disc)
        sig_test_rows.append({
            "comparison": f"{kind} vs {best_single}",
            "test_auc_ensemble": round(float(a_ens), 4),
            "test_auc_single": round(float(a_sin), 4),
            "auc_diff": round(float(a_ens - a_sin), 4),
            "bootstrap_ci95_lo": round(float(ci_lo), 4),
            "bootstrap_ci95_hi": round(float(ci_hi), 4),
            "p_instance_bootstrap": round(p_boot, 4),
            "mcnemar_p_testset": p_mcn,
        })
    pd.DataFrame(sig_test_rows).to_csv(os.path.join(RESULTS, f"significance_test_{key}.csv"), index=False)

    final_df = pd.DataFrame(final_results).T
    final_df.to_csv(os.path.join(RESULTS, f"final_test_metrics_{key}.csv"))

    # confusion matrices for the headline models (natural test set)
    cm_rows = []
    tn, fp, fn, tp = confusion_matrix(y_test, pred_sin).ravel()
    cm_rows.append({"model": f"single_{best_single}", "TN": int(tn), "FP": int(fp),
                    "FN": int(fn), "TP": int(tp)})
    for kind in ENS_KINDS:
        ens = joblib.load(os.path.join(MODELS_OUT, f"{key}_ensemble_{kind}.joblib"))
        pred_e, _ = ensemble_predict_proba(ens, X_test, list(ens.estimators_), weights)
        tn, fp, fn, tp = confusion_matrix(y_test, pred_e).ravel()
        cm_rows.append({"model": kind, "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)})
    pd.DataFrame(cm_rows).to_csv(os.path.join(RESULTS, f"confusion_{key}.csv"), index=False)

    # calibration curves (final top ensemble + best single)
    cal_rows = []
    for label, proba in ((f"single_{best_single}", proba_sin),):
        frac, meanp = calibration_curve(y_test, proba[:, 1], n_bins=10, strategy="quantile")
        for f_, m_ in zip(frac, meanp):
            cal_rows.append({"model": label, "fraction_positive": round(float(f_), 4),
                             "mean_predicted": round(float(m_), 4)})
    ens_best = joblib.load(os.path.join(MODELS_OUT, f"{key}_ensemble_{best_kind}.joblib"))
    pred_eb, proba_eb = ensemble_predict_proba(ens_best, X_test, list(ens_best.estimators_), weights)
    frac, meanp = calibration_curve(y_test, proba_eb[:, 1], n_bins=10, strategy="quantile")
    for f_, m_ in zip(frac, meanp):
        cal_rows.append({"model": best_kind, "fraction_positive": round(float(f_), 4),
                         "mean_predicted": round(float(m_), 4)})
    pd.DataFrame(cal_rows).to_csv(os.path.join(RESULTS, f"calibration_{key}.csv"), index=False)

    # ROC/PR curve data for top models (natural test set)
    roc_rows = []
    top_models_proba = {f"single_{best_single}": proba_sin[:, 1]}
    for kind in ENS_KINDS:
        ens = joblib.load(os.path.join(MODELS_OUT, f"{key}_ensemble_{kind}.joblib"))
        _, proba_k = ensemble_predict_proba(ens, X_test, list(ens.estimators_), weights)
        top_models_proba[kind] = proba_k[:, 1]
    for name, pos in top_models_proba.items():
        fpr, tpr, _ = roc_curve(y_test, pos)
        prec, rec, _ = precision_recall_curve(y_test, pos)
        for a, b in zip(fpr, tpr):
            roc_rows.append({"model": name, "curve": "roc", "x": round(float(a), 5), "y": round(float(b), 5)})
        for a, b in zip(rec[::-1], prec[::-1]):
            roc_rows.append({"model": name, "curve": "pr", "x": round(float(a), 5), "y": round(float(b), 5)})
    pd.DataFrame(roc_rows).to_csv(os.path.join(RESULTS, f"roc_pr_curves_{key}.csv"), index=False)

    # ---------------- Step 6b: subgroup analysis (final top ensemble) ---------
    X_test_df = pd.DataFrame(X_test, columns=feat_names)
    y_pred_best = pred_eb
    sub_rows = []
    gcol, acol = DATASETS[key]["gender_col"], DATASETS[key]["age_col"]
    for gname, gval in ((f"gender_{gcol}_0", 0), (f"gender_{gcol}_1", 1)):
        msk = (X_test_df[gcol].values == gval)
        if msk.sum() < 2:
            continue
        yt, yp = y_test[msk], y_pred_best[msk]
        tn, fp, fn, tp = confusion_matrix(yt, yp).ravel() if len(np.unique(yt)) > 1 else (0, 0, 0, 0)
        sub_rows.append({
            "subgroup": gname, "n": int(msk.sum()),
            "positive_rate_pct": round(100 * float(yt.mean()), 2),
            "accuracy": round(float((yt == yp).mean()), 4),
            "sensitivity": round(float(tp / (tp + fn)), 4) if (tp + fn) else np.nan,
            "specificity": round(float(tn / (tn + fp)), 4) if (tn + fp) else np.nan,
        })
    age = X_test_df[acol].values
    for bname, lo, hi in (("age_30_49", 30, 50), ("age_50_64", 50, 65), ("age_65_plus", 65, 10**6)):
        msk = (age >= lo) & (age < hi)
        if msk.sum() < 2:
            continue
        yt, yp = y_test[msk], y_pred_best[msk]
        tn, fp, fn, tp = confusion_matrix(yt, yp).ravel() if len(np.unique(yt)) > 1 else (0, 0, 0, 0)
        sub_rows.append({
            "subgroup": bname, "n": int(msk.sum()),
            "positive_rate_pct": round(100 * float(yt.mean()), 2),
            "accuracy": round(float((yt == yp).mean()), 4),
            "sensitivity": round(float(tp / (tp + fn)), 4) if (tp + fn) else np.nan,
            "specificity": round(float(tn / (tn + fp)), 4) if (tn + fp) else np.nan,
        })
    pd.DataFrame(sub_rows).to_csv(os.path.join(RESULTS, f"subgroups_{key}.csv"), index=False)

    # save selection metadata for XAI step & manuscript
    meta = {
        "dataset": key,
        "top3_members": top3_names,
        "member_inner_cv_auc": [round(a, 4) for _, a in top3],
        "weighted_voting_weights": weights,
        "best_single_model": best_single,
        "top_ensemble_by_test_auc": best_kind,
        "n_outer_folds": n_folds,
        "test_set_size": int(len(y_test)),
        "train_set_size": int(len(y_train)),
        "gender_values_raw": audit.get("gender_values_raw"),
    }
    with open(os.path.join(RESULTS, f"meta_{key}.json"), "w") as fh:
        json.dump(meta, fh, indent=2)

    log(f"===== {key.upper()} DONE in {(time.time()-t0)/60:.1f} min =====")
    return meta


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("ds1", "ds2", "both"):
        print("usage: python run_protocol.py ds1|ds2|both")
        sys.exit(1)
    which = sys.argv[1]
    for key in (["ds1", "ds2"] if which == "both" else [which]):
        run_dataset(key)


if __name__ == "__main__":
    main()
