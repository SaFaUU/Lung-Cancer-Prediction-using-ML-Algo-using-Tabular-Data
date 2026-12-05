"""
Figure generation for the revised LungEEO paper.

Reads the CSV/npz outputs of run_protocol.py and xai_analysis.py and writes
publication-ready PNGs (300 dpi) to figures/. All curves are computed on the
natural-prevalence test set unless labelled otherwise.

Figures:
  fig_confusion_{key}.png        best single + 4 ensembles, natural test set
  fig_roc_pr_{key}.png           ROC and PR curves (top models), natural test set
  fig_class_distribution_{key}.png  prevalence in train/test partitions
  fig_correlation_{key}.png      feature correlation heatmap (Pearson / phi)
  fig_calibration_{key}.png      reliability diagram, best single + top ensemble
  fig_cv_comparison_{key}.png    CV AUC mean +/- SD, best single vs ensembles
  fig_shap_beeswarm_{key}_{tag}.png   global SHAP (top ensemble)
  fig_lime_bars_{key}_{tag}.png       mean signed LIME weights (top ensemble)

Run:  python make_figures.py ds1 | ds2 | both
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

import run_protocol as rp

FIGURES = rp.FIGURES
RESULTS = rp.RESULTS


def log(msg):
    print(f"[{msg}]", flush=True)


# ----------------------------------------------------------------------
# Protocol figures
# ----------------------------------------------------------------------

def fig_confusion(key):
    cm = pd.read_csv(os.path.join(RESULTS, f"confusion_{key}.csv"))
    meta = json.load(open(os.path.join(RESULTS, f"meta_{key}.json")))
    labels = [f"single: {meta['best_single_model']}"] + list(rp.ENS_KINDS)
    fig, axes = plt.subplots(1, len(cm), figsize=(3.0 * len(cm), 3.2))
    if len(cm) == 1:
        axes = [axes]
    for ax, row, lab in zip(axes, cm.itertuples(index=False), labels):
        m = np.array([[row.TN, row.FP], [row.FN, row.TP]], dtype=float)
        im = ax.imshow(m / m.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(int(m[i, j])), ha="center", va="center",
                        color="white" if m[i, j] / m.sum(axis=1)[i] > 0.5 else "black",
                        fontsize=13)
        ax.set_xticks([0, 1], ["Predicted\nNegative", "Predicted\nPositive"])
        ax.set_yticks([0, 1], ["Actual\nNegative", "Actual\nPositive"])
        acc = (row.TN + row.TP) / (row.TN + row.FP + row.FN + row.TP)
        ax.set_title(f"{lab}\n(acc {acc:.3f})", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(f"Confusion matrices -- natural-prevalence test set ({key.upper()})", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, f"fig_confusion_{key}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_roc_pr(key):
    df = pd.read_csv(os.path.join(RESULTS, f"roc_pr_curves_{key}.csv"))
    meta = json.load(open(os.path.join(RESULTS, f"meta_{key}.json")))
    models = [f"single: {meta['best_single_model']}"] + list(rp.ENS_KINDS)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.4))
    for m in models:
        roc = df[(df.model == m) & (df.curve == "roc")]
        pr = df[(df.model == m) & (df.curve == "pr")]
        ax1.plot(roc.x, roc.y, label=m)
        ax2.plot(pr.x, pr.y, label=m)
    ax1.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax1.set_xlabel("False positive rate"); ax1.set_ylabel("True positive rate")
    ax1.set_title(f"ROC ({key.upper()} natural test set)")
    ax2.set_xlabel("Recall"); ax2.set_ylabel("Precision")
    ax2.set_title(f"Precision--recall ({key.upper()} natural test set)")
    for ax in (ax1, ax2):
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, f"fig_roc_pr_{key}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_class_distribution(key):
    audit = pd.read_csv(os.path.join(RESULTS, f"audit_{key}.csv")).iloc[0]
    meta = json.load(open(os.path.join(RESULTS, f"meta_{key}.json")))
    n_train, n_test = meta["train_set_size"], meta["test_set_size"]
    pos_rate_full = audit["positive_prevalence_pct"] / 100.0
    # stratified split -> both partitions share the full-data prevalence
    cats = ["Full data", "Train (80%)", "Test (20%)\nnatural prevalence"]
    rates = [pos_rate_full, pos_rate_full, pos_rate_full]
    counts_pos = [int(audit["label_positive"]), int(round(n_train * pos_rate_full)),
                  int(round(n_test * pos_rate_full))]
    counts_neg = [int(audit["label_negative"]), n_train - counts_pos[1], n_test - counts_pos[2]]
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    x = np.arange(len(cats))
    b1 = ax.bar(x, counts_neg, label="No disease", color="#8fb8de")
    b2 = ax.bar(x, counts_pos, bottom=counts_neg, label="Lung cancer (label)", color="#e07b54")
    for xi, p, n in zip(x, counts_pos, counts_neg):
        ax.text(xi, n + p + 0.01 * max(counts_pos + counts_neg), f"{100*p/(p+n):.1f}%\npositive",
                ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, cats)
    ax.set_ylabel("Samples")
    ax.set_title(f"Class distribution ({key.upper()}) -- stratified split keeps natural prevalence")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, f"fig_class_distribution_{key}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def cramers_v(x, y):
    import pandas as pd
    ct = pd.crosstab(x, y).values.astype(float)
    n = ct.sum()
    if n == 0:
        return np.nan
    chi2 = 0.0
    row, col = ct.sum(axis=1), ct.sum(axis=0)
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            e = row[i] * col[j] / n
            if e > 0:
                chi2 += (ct[i, j] - e) ** 2 / e
    return float(np.sqrt(chi2 / (n * (min(ct.shape) - 1))))


def fig_correlation(key):
    X, _, df_raw, _ = rp.load_dataset(key)
    feat_names = list(X.columns)
    n = len(feat_names)
    C = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = X.iloc[:, i], X.iloc[:, j]
            if a.nunique() <= 2 and b.nunique() <= 2:
                v = cramers_v(a, b)          # phi coefficient for binary pairs
            else:
                v = pearsonr(a, b)[0]
            C[i, j] = C[j, i] = v
    import matplotlib.colors as mcolors
    fig, ax = plt.subplots(figsize=(8.5, 7.0))
    im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(n), feat_names, rotation=90, fontsize=8)
    ax.set_yticks(range(n), feat_names, fontsize=8)
    for i in range(n):
        for j in range(n):
            if abs(C[i, j]) >= 0.5:
                ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if abs(C[i, j]) > 0.7 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title(f"Feature correlation ({key.upper()})\nPearson r; phi (Cramer's V) for binary pairs")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, f"fig_correlation_{key}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_calibration(key):
    cal = pd.read_csv(os.path.join(RESULTS, f"calibration_{key}.csv"))
    meta = json.load(open(os.path.join(RESULTS, f"meta_{key}.json")))
    models = [f"single: {meta['best_single_model']}", meta["top_ensemble_by_test_auc"]]
    fig, ax = plt.subplots(figsize=(5.0, 4.6))
    for m in models:
        d = cal[cal.model == m]
        ax.plot(d.fraction_positive, d.mean_predicted, "o-", label=m)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Perfect calibration")
    ax.set_xlabel("Fraction of positives in bin"); ax.set_ylabel("Mean predicted probability")
    ax.set_title(f"Calibration ({key.upper()} natural test set)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, f"fig_calibration_{key}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_cv_comparison(key):
    cv_all = pd.read_csv(os.path.join(RESULTS, f"cv_all_models_{key}.csv"))
    cv_ens = pd.read_csv(os.path.join(RESULTS, f"cv_ensembles_{key}.csv"))
    meta = json.load(open(os.path.join(RESULTS, f"meta_{key}.json")))
    best = meta["best_single_model"]
    rows = [{"model": f"single: {best}", "mean": cv_all.loc[cv_all.model == best, "roc_auc_mean"].iloc[0],
             "std": cv_all.loc[cv_all.model == best, "roc_auc_std"].iloc[0]}]
    for _, r in cv_ens.iterrows():
        rows.append({"model": r.ensemble, "mean": r.roc_auc_mean, "std": r.roc_auc_std})
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    x = np.arange(len(df))
    ax.bar(x, df["mean"], yerr=df["std"], capsize=4, color="#5b8db8", alpha=0.9)
    for xi, (m, s) in zip(x, zip(df["mean"], df["std"])):
        ax.text(xi, m + s + 0.002, f"{m:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x, df.model)
    ax.set_ylabel("AUC (repeated stratified CV, mean +/- SD)")
    ax.set_title(f"Nested-CV AUC: best single model vs ensembles ({key.upper()})")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, f"fig_cv_comparison_{key}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------
# XAI figures (only if xai_analysis.py has produced its outputs)
# ----------------------------------------------------------------------

def fig_shap_beeswarm(key, tag):
    p = os.path.join(RESULTS, f"xai_shap_values_{key}_{tag}.npz")
    if not os.path.exists(p):
        return
    import shap
    d = np.load(p, allow_pickle=True)
    plt.figure(figsize=(7.5, 5.0))
    shap.summary_plot(d["shap"], d["X"], feature_names=list(d["features"]), show=False)
    plt.title(f"Global SHAP -- {tag} ({key.upper()})", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES, f"fig_shap_beeswarm_{key}_{tag}.png"), dpi=300, bbox_inches="tight")
    plt.close("all")


def fig_lime_bars(key, tag):
    p = os.path.join(RESULTS, f"xai_lime_global_{key}.csv")
    if not os.path.exists(p):
        return
    df = pd.read_csv(p)
    d = df[df.model == tag].copy()
    d = d.reindex(d.mean_signed_lime.abs().sort_values(ascending=False).index).head(10)
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    colors = ["#e07b54" if v >= 0 else "#5b8db8" for v in d.mean_signed_lime]
    ax.barh(d.feature[::-1], d.mean_signed_lime[::-1], color=colors[::-1])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Mean signed LIME weight (20 reps x 20 representative instances)")
    ax.set_title(f"LIME feature weights -- {tag} ({key.upper()})")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, f"fig_lime_bars_{key}_{tag}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_for(key):
    os.makedirs(FIGURES, exist_ok=True)
    log(f"== figures for {key} ==")
    fig_confusion(key)
    fig_roc_pr(key)
    fig_class_distribution(key)
    fig_correlation(key)
    fig_calibration(key)
    fig_cv_comparison(key)
    meta = json.load(open(os.path.join(RESULTS, f"meta_{key}.json")))
    top_tag = meta["top_ensemble_by_test_auc"]
    fig_shap_beeswarm(key, top_tag)
    fig_lime_bars(key, top_tag)
    log(f"== {key} figures done ==")


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("ds1", "ds2", "both"):
        print("usage: python make_figures.py ds1|ds2|both")
        sys.exit(1)
    which = sys.argv[1]
    for key in (["ds1", "ds2"] if which == "both" else [which]):
        make_for(key)


if __name__ == "__main__":
    main()
