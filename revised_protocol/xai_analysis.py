"""
XAI analysis for the revised LungEEO protocol.

Addresses reviewer requests for explainability that is (a) computed on the
leakage-free final models, (b) reproducible, and (c) checked for agreement
and faithfulness rather than shown as a single unverified plot.

For each dataset and each target model (best single model + 4 ensembles):

  1. SHAP global attributions (KernelExplainer, model-agnostic so that all
     models -- including pipelines with an internal StandardScaler and the
     hard-voting ensemble without predict_proba -- are explained in ORIGINAL
     feature units):
       - background: stratified sample of the TRAIN partition reduced to
         100 k-means cluster centers (training distribution, never test data)
       - explained instances: stratified 100 samples from the natural test set
       - fixed random_state for reproducibility
  2. LIME local attributions (TabularExplainer):
       - 10 representative instances per class (k-means within each class on
         the test set) -> 20 instances total
       - num_samples=5000, 20 independent repeats per instance (seeds vary)
  3. SHAP-LIME agreement: Spearman + Kendall tau between the global importance
     rankings; per-instance rank correlation on the representative instances.
  4. LIME repeat stability: mean pairwise Kendall tau of the 20 feature
     rankings per instance, averaged over instances.
  5. Permutation faithfulness: shuffling the SHAP top-5 features should drop
     model AUC/accuracy more than shuffling 5 random features (5 repeats each).

All randomness is seeded (SEED=42 base). Outputs: results/xai_*.csv,
results/xai_shap_values_{key}_{model}.npz, results/meta_xai_{key}.json.

Run:  python xai_analysis.py ds1 | ds2 | both
"""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
import shap

import run_protocol as rp

SEED = rp.SEED
RESULTS = rp.RESULTS

N_BG_SAMPLE = 500          # stratified sample from train partition
N_BG_CLUSTERS = 100        # k-means reduction of the background
N_EXPLAIN_INSTANCES = 100  # stratified test instances for SHAP
N_REP_PER_CLASS = 10       # k-means representative instances per test class
LIME_NUM_SAMPLES = 5000
LIME_REPEATS = 20
PERM_FEATURES = 5
PERM_REPEATS = 5


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def make_background(X_train, y_train):
    """Stratified sample of the TRAIN partition reduced to k-means centers."""
    rng = np.random.default_rng(SEED)
    idx_parts = []
    for c in (0, 1):
        ci = np.where(y_train == c)[0]
        idx_parts.append(rng.choice(ci, size=min(N_BG_SAMPLE // 2, len(ci)), replace=False))
    idx = np.concatenate(idx_parts)
    Xs = X_train[idx]
    km = KMeans(n_clusters=min(N_BG_CLUSTERS, len(Xs)), n_init=10, random_state=SEED)
    km.fit(Xs)
    return km.cluster_centers_


def make_score_fn(model_obj, fitted_members=None, weights=None):
    """Vectorized f(X_original_units) -> P(positive).

    Pipelines take original-scale inputs (the scaler is an internal step), so
    every attribution produced downstream is in original feature units.
    Hard-voting ensembles have no predict_proba; the weighted vote proportion
    is used as the score (documented in the manuscript, same as run_protocol).
    """
    if rp.kind_has_proba(model_obj):
        def f(X):
            return model_obj.predict_proba(np.asarray(X))[:, 1]
        return f

    fm = fitted_members
    w = np.asarray(weights, dtype=float)

    def f(X):
        X = np.asarray(X)
        votes = np.zeros(len(X))
        for m, wi in zip(fm, w):
            votes += wi * m.predict(X)
        return votes / w.sum()
    return f


def representative_instances(X_test, y_test):
    """k-means representatives: N_REP_PER_CLASS per class on the test set."""
    reps = []
    for c in (0, 1):
        ci = np.where(y_test == c)[0]
        if len(ci) < N_REP_PER_CLASS:
            reps.append((c, ci))
            continue
        km = KMeans(n_clusters=N_REP_PER_CLASS, n_init=10, random_state=SEED)
        km.fit(X_test[ci])
        # one instance per cluster: the cluster's own center index is not an
        # original row; take the closest real row to each center
        from scipy.spatial.distance import cdist
        d = cdist(km.cluster_centers_, X_test[ci])
        for j in range(N_REP_PER_CLASS):
            reps.append((c, ci[d[j].argmin()]))
    return reps


def shap_global(f, bg, X_expl, feat_names):
    """Kernel SHAP values (n_instances, n_features) for single-output f."""
    explainer = shap.KernelExplainer(f, bg, link="identity", random_state=SEED)
    sv = explainer.shap_values(X_expl, nsamples=4096, silent=True)
    if isinstance(sv, list):  # multi-output fallback (not expected here)
        sv = sv[1]
    return np.asarray(sv)


def lime_weights(f, bg, X_rep, feat_names):
    """Mean LIME weight per feature + per-repeat matrix for the reps.

    Returns (mean_abs_global [n_features], repeat_weights [n_reps, n_rep_inst, n_features]).
    """
    explainer = LimeTabularExplainer(
        bg, feature_names=list(feat_names), mode="classification",
        discretize_continuous=False, sample_around_instance=True, random_state=SEED)
    # this lime version requires predict_fn to return (n_samples, n_classes)
    # probability rows summing to 1; wrap the scalar P(positive) accordingly
    def f2(X):
        p = f(np.asarray(X))
        return np.column_stack([1.0 - p, p])
    n_feat = len(feat_names)
    n_rep_inst = X_rep.shape[0]
    repeat_w = np.zeros((LIME_REPEATS, n_rep_inst, n_feat))
    for i in range(n_rep_inst):
        for r in range(LIME_REPEATS):
            # installed lime version has no random_state kwarg on explain_instance;
            # LIME draws its samples from the global numpy RNG, so seed that instead
            np.random.seed(SEED + 1000 * i + r)
            exp = explainer.explain_instance(
                X_rep[i], f2, num_features=n_feat,
                num_samples=LIME_NUM_SAMPLES)
            # local_exp maps class label -> list of (feature_idx, weight)
            w = np.zeros(n_feat)
            for feat_idx, weight in exp.local_exp[1]:
                w[feat_idx] = weight
            repeat_w[r, i] = w
    mean_abs_global = np.abs(repeat_w).mean(axis=(0, 1))
    return mean_abs_global, repeat_w


def stability_kendall(repeat_w):
    """Mean pairwise Kendall tau of the feature rankings across repeats."""
    n_rep, n_inst, n_feat = repeat_w.shape
    taus = []
    for i in range(n_inst):
        rank = np.argsort(np.abs(repeat_w[:, i]), axis=0)  # [n_rep, n_feat]
        for a in range(n_rep):
            for b in range(a + 1, n_rep):
                tau, _ = stats.kendalltau(rank[a], rank[b])
                if not np.isnan(tau):
                    taus.append(tau)
    return float(np.mean(taus)) if taus else np.nan


def permutation_faithfulness(f, X_test, y_test, feat_names, shap_importance):
    """AUC/accuracy drop when permuting SHAP top-k vs random k features."""
    rng = np.random.default_rng(SEED)
    base_auc = roc_auc_score(y_test, f(X_test))
    base_acc = accuracy_score(y_test, (f(X_test) >= 0.5).astype(int))

    def drop_for(cols):
        aucs, accs = [], []
        for _ in range(PERM_REPEATS):
            Xp = X_test.copy()
            for c in cols:
                Xp[:, c] = rng.permutation(X_test[:, c])
            p = f(Xp)
            aucs.append(roc_auc_score(y_test, p))
            accs.append(accuracy_score(y_test, (p >= 0.5).astype(int)))
        return base_auc - np.mean(aucs), base_acc - np.mean(accs)

    top5 = list(np.argsort(shap_importance)[::-1][:PERM_FEATURES])
    rand_cols = []
    while len(rand_cols) < PERM_FEATURES:
        c = int(rng.integers(0, len(feat_names)))
        if c not in rand_cols and c not in top5:
            rand_cols.append(c)
    d_top = drop_for(top5)
    d_rand = drop_for(rand_cols)
    return {
        "base_auc": round(float(base_auc), 4),
        "top5_features": ";".join(feat_names[c] for c in top5),
        "top5_auc_drop": round(float(d_top[0]), 4),
        "top5_acc_drop": round(float(d_top[1]), 4),
        "random5_auc_drop": round(float(d_rand[0]), 4),
        "random5_acc_drop": round(float(d_rand[1]), 4),
    }


def _setup(key):
    """Deterministic per-dataset setup (identical in every worker process)."""
    X, y, _, _ = rp.load_dataset(key)
    feat_names = list(X.columns)
    X_train, X_test, y_train, y_test = train_test_split(
        X.values, y.values, test_size=0.2, stratify=y, random_state=SEED)
    meta = json.load(open(os.path.join(RESULTS, f"meta_{key}.json")))

    bg = make_background(X_train, y_train)

    # stratified explained instances from the natural test set
    rng = np.random.default_rng(SEED)
    ex_idx = []
    for c in (0, 1):
        ci = np.where(y_test == c)[0]
        ex_idx.append(rng.choice(ci, size=N_EXPLAIN_INSTANCES // 2, replace=False))
    ex_idx = np.concatenate(ex_idx)
    X_expl = X_test[ex_idx]

    rep_list = representative_instances(X_test, y_test)
    X_rep = np.array([X_test[i] for _, i in rep_list])
    return (feat_names, X_train, y_train, X_test, y_test,
            meta, bg, ex_idx, X_expl, rep_list, X_rep)


def _load_target(key, tag, meta):
    """Load one target model artifact; return (model_obj, fitted_members, weights)."""
    if tag.startswith("single_"):
        name = tag[len("single_"):]
        pipe = rp.joblib.load(
            os.path.join(rp.MODELS_OUT, f"{key}_best_single_{name}.joblib"))
        return pipe, None, None
    ens = rp.joblib.load(os.path.join(rp.MODELS_OUT, f"{key}_ensemble_{tag}.joblib"))
    fitted_members = list(ens.estimators_)  # sklearn >= 1.6 fits internal copies
    return ens, fitted_members, meta["weighted_voting_weights"]


def _model_worker(task):
    """Full XAI analysis for one (dataset, model) pair.

    Runs in a worker process (or inline under XAI_SEQUENTIAL=1). Every random
    draw is seeded deterministically and independently of other workers, so
    outputs are identical to the original sequential loop.
    """
    key, tag = task
    t0 = time.time()
    log(f"{key}: [{tag}] SHAP + LIME ...")
    (feat_names, X_train, y_train, X_test, y_test,
     meta, bg, ex_idx, X_expl, rep_list, X_rep) = _setup(key)
    model_obj, fitted_members, weights = _load_target(key, tag, meta)
    f = make_score_fn(model_obj, fitted_members, weights)

    sv = shap_global(f, bg, X_expl, feat_names)
    np.savez(os.path.join(RESULTS, f"xai_shap_values_{key}_{tag}.npz"),
             shap=sv, instance_index=ex_idx, features=np.array(feat_names), X=X_expl)
    shap_imp = np.abs(sv).mean(axis=0)
    shap_rows = [{"model": tag, "feature": name,
                  "mean_abs_shap": round(float(shap_imp[j]), 6)}
                 for j, name in enumerate(feat_names)]

    lime_imp, repeat_w = lime_weights(f, bg, X_rep, feat_names)
    lime_rows = [{"model": tag, "feature": name,
                  "mean_abs_lime": round(float(lime_imp[j]), 6),
                  "mean_signed_lime": round(float(repeat_w[:, :, j].mean()), 6)}
                 for j, name in enumerate(feat_names)]

    # SHAP values at the exact LIME representative instances (matched pairs)
    sv_rep = shap_global(f, bg, X_rep, feat_names)

    # agreement: global rankings + per-instance rank correlation
    rho_g, _ = stats.spearmanr(shap_imp, lime_imp)
    tau_g, _ = stats.kendalltau(shap_imp, lime_imp)
    per_inst_rho = []
    for i in range(X_rep.shape[0]):
        rho_i, _ = stats.spearmanr(np.abs(sv_rep[i]), np.abs(repeat_w[:, i]).mean(axis=0))
        per_inst_rho.append(rho_i)
    agree_row = {
        "model": tag,
        "spearman_global": round(float(rho_g), 4),
        "kendall_global": round(float(tau_g), 4),
        "mean_spearman_per_instance": round(float(np.mean(per_inst_rho)), 4),
    }
    stab_row = {"model": tag,
                "mean_pairwise_kendall_lime_repeats": stability_kendall(repeat_w)}

    perm = permutation_faithfulness(f, X_test, y_test, feat_names, shap_imp)
    perm["model"] = tag
    top3 = ", ".join(feat_names[j] for j in np.argsort(shap_imp)[::-1][:3])
    log(f"{key}: [{tag}] done in {(time.time() - t0) / 60:.1f} min (shap imp top3: {top3})")
    return {"shap_rows": shap_rows, "lime_rows": lime_rows,
            "agree_row": agree_row, "stab_row": stab_row, "perm_row": perm}


def analyze_dataset(key):
    t0 = time.time()
    log(f"===== XAI {key.upper()} START =====")
    os.makedirs(RESULTS, exist_ok=True)

    meta = json.load(open(os.path.join(RESULTS, f"meta_{key}.json")))
    # target models: best single + 4 ensembles (final fits on the train split)
    tags = [f"single_{meta['best_single_model']}"] + list(rp.ENS_KINDS)

    if os.environ.get("XAI_SEQUENTIAL") == "1":
        results = [_model_worker((key, tag)) for tag in tags]
    else:
        # independent per-model workers; each is single-threaded internally, so
        # running all five at once uses ~5 of the machine's 12 cores
        n_workers = min(len(tags), max(1, (os.cpu_count() or 4) // 2))
        log(f"{key}: {len(tags)} models in parallel ({n_workers} workers)")
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            results = list(ex.map(_model_worker, [(key, t) for t in tags]))

    shap_rows = [r for res in results for r in res["shap_rows"]]
    lime_rows = [r for res in results for r in res["lime_rows"]]
    agree_rows = [res["agree_row"] for res in results]
    stab_rows = [res["stab_row"] for res in results]
    perm_rows = [res["perm_row"] for res in results]

    pd.DataFrame(shap_rows).to_csv(os.path.join(RESULTS, f"xai_shap_global_{key}.csv"), index=False)
    pd.DataFrame(lime_rows).to_csv(os.path.join(RESULTS, f"xai_lime_global_{key}.csv"), index=False)
    pd.DataFrame(agree_rows).to_csv(os.path.join(RESULTS, f"xai_agreement_{key}.csv"), index=False)
    pd.DataFrame(stab_rows).to_csv(os.path.join(RESULTS, f"xai_stability_{key}.csv"), index=False)
    pd.DataFrame(perm_rows).to_csv(os.path.join(RESULTS, f"xai_permutation_{key}.csv"), index=False)

    with open(os.path.join(RESULTS, f"meta_xai_{key}.json"), "w") as fh:
        json.dump({
            "dataset": key,
            "background": f"{N_BG_SAMPLE}-sample stratified train subset -> {N_BG_CLUSTERS} k-means centers",
            "shap_nsamples": 4096,
            "n_shap_instances": int(N_EXPLAIN_INSTANCES),
            "lime_num_samples": LIME_NUM_SAMPLES,
            "lime_repeats": LIME_REPEATS,
            "n_lime_representative_instances": int(2 * N_REP_PER_CLASS),
        }, fh, indent=2)

    log(f"===== XAI {key.upper()} DONE in {(time.time()-t0)/60:.1f} min =====")


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("ds1", "ds2", "both"):
        print("usage: python xai_analysis.py ds1|ds2|both")
        sys.exit(1)
    which = sys.argv[1]
    for key in (["ds1", "ds2"] if which == "both" else [which]):
        analyze_dataset(key)


if __name__ == "__main__":
    main()
