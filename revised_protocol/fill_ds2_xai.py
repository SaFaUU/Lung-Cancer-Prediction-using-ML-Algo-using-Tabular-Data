# -*- coding: utf-8 -*-
"""fill_ds2_xai.py — fill the [DS2-TBD] markers in sn-article-revised.tex
from the DS2 XAI CSVs produced by xai_analysis.py (run #5, DS2 leg).

Run AFTER the DS2 XAI run completes:
    python -X utf8 fill_ds2_xai.py

Behaviour:
  * reads results/xai_{shap_global,lime_global,agreement,stability,permutation}_ds2.csv
  * generates LaTeX fragments in the exact style of the Dataset-1 subsubsection
  * replaces each marker with a strict single-occurrence assertion (fails loudly
    if a marker is missing or duplicated)
  * writes results/ds2_xai_numbers_sheet.txt for verification against the PDF
  * asserts zero [TBD] / [DS2-TBD] markers remain in the .tex afterwards

The script is idempotency-guarded: if any marker has already been replaced it
raises, so it can only ever run successfully once.
"""
import os
import statistics
import sys
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(BASE, "results")
TEX = os.path.normpath(os.path.join(
    BASE, "..", "..", "Latex", "sn-article-revised.tex"))

MODELS = ["single_SVC1", "hard", "weighted", "soft", "stacking"]
PROSE_NAME = {
    "single_SVC1": "SVC1",
    "hard": "hard voting",
    "weighted": "weighted voting",
    "soft": "soft voting",
    "stacking": "stacking",
}
ROW_LABEL = {
    "single_SVC1": "SVC1 (best single)",
    "hard": "Hard voting",
    "weighted": "Weighted voting",
    "soft": "Soft voting",
    "stacking": "Stacking (LR meta)",
}


def row_line(label, cells):
    """Table line with the label column left-justified to width 20, as in the .tex."""
    return f"{label:<20}& " + " & ".join(cells) + r" \\"


def tt(feature):
    return r"\texttt{" + feature.strip().replace("_", r"\_") + "}"


def join_and(items):
    """'A and B', 'A, B, and C'."""
    items = list(items)
    if len(items) <= 2:
        return " and ".join(items)
    return ", ".join(items[:-1]) + ", and " + items[-1]


def f4(v):
    s = f"{v:.4f}"
    return "0.0000" if s == "-0.0000" else s  # never render -0.0000


def main():
    # ------------------------------------------------------------------ load
    shap = pd.read_csv(os.path.join(RESULTS, "xai_shap_global_ds2.csv"))
    lime = pd.read_csv(os.path.join(RESULTS, "xai_lime_global_ds2.csv"))
    agree = pd.read_csv(os.path.join(RESULTS, "xai_agreement_ds2.csv"))
    stab = pd.read_csv(os.path.join(RESULTS, "xai_stability_ds2.csv"))
    perm = pd.read_csv(os.path.join(RESULTS, "xai_permutation_ds2.csv"))

    for df, name in ((shap, "shap"), (lime, "lime"), (agree, "agreement"),
                     (stab, "stability"), (perm, "permutation")):
        assert list(df["model"].unique()) == MODELS or set(df["model"]) == set(MODELS), \
            f"{name}: unexpected model set {list(df['model'].unique())}"
    # DS2 feature names contain spaces/trailing whitespace (data artifact); normalize for display
    shap["feature"] = shap["feature"].str.strip()
    lime["feature"] = lime["feature"].str.strip()
    n_feat = shap[shap["model"] == MODELS[0]]["feature"].nunique()
    assert len(shap) == 5 * n_feat, \
        f"shap rows: {len(shap)} (expected {5 * n_feat} for {n_feat} features)"
    assert len(lime) == 5 * n_feat, \
        f"lime rows: {len(lime)} (expected {5 * n_feat} for {n_feat} features)"

    # ------------------------------------------------- per-model dataframes
    shap_rank = {}  # model -> full ranking [(feature, mean_abs_shap)] desc
    for m in MODELS:
        d = shap[shap["model"] == m].sort_values(
            "mean_abs_shap", ascending=False).reset_index(drop=True)
        shap_rank[m] = list(zip(d["feature"], d["mean_abs_shap"]))
    shap_top = {m: shap_rank[m][:5] for m in MODELS}

    lime_rank = {}  # model -> full ranking [(feature, abs, signed)] by abs desc
    for m in MODELS:
        d = lime[lime["model"] == m].copy()
        d["abs"] = d["mean_abs_lime"]
        d = d.sort_values("abs", ascending=False).reset_index(drop=True)
        lime_rank[m] = list(zip(d["feature"], d["abs"], d["mean_signed_lime"]))
    lime_top = {m: lime_rank[m][:5] for m in MODELS}

    agr = {r["model"]: r for _, r in agree.iterrows()}
    stb = {r["model"]: r["mean_pairwise_kendall_lime_repeats"]
           for _, r in stab.iterrows()}
    prm = {r["model"]: r for _, r in perm.iterrows()}

    # ------------------------------------------------------------- numbers
    # max SHAP importance overall, and which model/feature achieves it
    best_val, best_model = -1.0, None
    best_feat = None
    for m in MODELS:
        v = shap_top[m][0][1]
        if v > best_val:
            best_val, best_model, best_feat = v, m, shap_top[m][0][0]

    top5_sets = {m: [f_ for f_, _ in shap_top[m]] for m in MODELS}
    shared_all = set.intersection(*[set(s) for s in top5_sets.values()])

    lime_top1 = {m: lime_top[m][0] for m in MODELS}
    lime_max_val = max(lime_rank[m][0][1] for m in MODELS)
    lime_neg = [(f_, s, m) for m in MODELS for f_, a, s in lime_rank[m] if s < 0]
    largest_neg = max(lime_neg, key=lambda t: -t[1]) if lime_neg else None

    # hard vs weighted LIME identity (6 decimals), as on Dataset 1
    hw_identical = all(
        abs(a - b) < 5e-7
        for a, b in zip(
            lime[lime["model"] == "hard"].sort_values("feature")["mean_abs_lime"],
            lime[lime["model"] == "weighted"].sort_values("feature")["mean_abs_lime"]))

    sp_vals = {m: agr[m]["spearman_global"] for m in MODELS}
    ke_vals = {m: agr[m]["kendall_global"] for m in MODELS}
    pi_vals = {m: agr[m]["mean_spearman_per_instance"] for m in MODELS}
    sp_min_m = min(MODELS, key=lambda m: sp_vals[m])
    sp_max_m = max(MODELS, key=lambda m: sp_vals[m])

    stb_vals = [stb[m] for m in MODELS]
    stb_near_zero = all(abs(v) < 0.1 for v in stb_vals)

    t5_auc = [prm[m]["top5_auc_drop"] for m in MODELS]
    t5_acc = [prm[m]["top5_acc_drop"] for m in MODELS]
    r5_auc = [prm[m]["random5_auc_drop"] for m in MODELS]
    r5_acc = [prm[m]["random5_acc_drop"] for m in MODELS]
    base_aucs = [prm[m]["base_auc"] for m in MODELS]
    t5_ge_r5_all = all(t >= r for t, r in zip(t5_auc, r5_auc))
    max_gap = max(t - r for t, r in zip(t5_auc, r5_auc))

    # ------------------------------------------------------------ fragments
    # (a) SHAP global prose
    all_shap_vals = [v for m in MODELS for _, v in shap_rank[m]]
    med_shap = statistics.median(all_shap_vals)
    if best_val >= 3 * med_shap:
        shap_lead = (f"are dominated by {tt(best_feat)} (mean $|\\mathrm{{SHAP}}|$ "
                     f"${f4(best_val)}$ for {PROSE_NAME[best_model]}; at least three times "
                     f"the median over all ${len(all_shap_vals)}$ model--feature values, though "
                     f"still far below the $0.1034$--$0.1960$ range of Dataset~1's top-ranked "
                     f"features")
    else:
        shap_lead = (f"are small and diffuse across all five models (largest mean "
                     f"$|\\mathrm{{SHAP}}|$ ${f4(best_val)}$, {tt(best_feat)} for "
                     f"{PROSE_NAME[best_model]}; far below the $0.1034$--$0.1960$ range of "
                     f"Dataset~1's top-ranked features")
    per_model_top5 = "; ".join(
        f"{PROSE_NAME[m]} ({', '.join(tt(f_) for f_ in top5_sets[m])})"
        for m in MODELS)
    if len(shared_all) == 0:
        shared_txt = ("are largely model-specific --- " + per_model_top5 +
                      " --- and no feature appears in all five top-$5$ sets")
    elif len(shared_all) >= 3:
        shared_txt = ("overlap heavily across models --- " + per_model_top5 +
                      " --- with " + join_and([tt(f_) for f_ in sorted(shared_all)]) +
                      " appearing in all five top-$5$ sets")
    else:
        shared_txt = ("partly overlap across models --- " + per_model_top5 +
                      " --- with only " + join_and([tt(f_) for f_ in sorted(shared_all)]) +
                      " appearing in all five top-$5$ sets")
    shap_prose = (
        f"Kernel SHAP importances on Dataset~2 {shap_lead}. The per-model top-$5$ sets "
        f"{shared_txt}. At chance level "
        f"(test AUC ${f4(min(base_aucs))}$--${f4(max(base_aucs))}$, Section~\\ref{{subsubsec:impact_of_ensemble_configuration_on_dataset_2}}), "
        f"these rankings are diagnostics of what noise-level models attend to rather "
        f"than a decision mechanism; the permutation checks below test that reading directly."
    )

    # (b) LIME global prose
    if hw_identical:
        hw_txt = ("The hard and weighted voting ensembles produce identical LIME "
                  "importances (to six decimals), mirroring their identical test-set "
                  "predictions, as on Dataset~1.")
    else:
        hw_txt = ("The hard and weighted voting ensembles produce similar but not "
                  "identical LIME importances, consistent with small differences in "
                  "their probability outputs.")
    n_neg = len(lime_neg)
    if largest_neg is not None:
        others_txt = ("and all other signed means are positive." if n_neg == 1
                      else f"one of {n_neg} negative signed means across the five models.")
        neg_txt = (f"Signed weights are mixed: the largest negative mean weight is "
                   f"${f4(largest_neg[1])}$ ({tt(largest_neg[0])} for "
                   f"{PROSE_NAME[largest_neg[2]]}), {others_txt}")
    else:
        neg_txt = "All mean signed LIME weights are positive."
    distinct_top1 = {m: lime_top1[m][0] for m in MODELS}
    if len(set(distinct_top1.values())) == 1:
        lime_lead = f"all five models rank {tt(next(iter(distinct_top1.values())))} first"
    else:
        # group models by their top-1 feature, largest group first
        groups = {}
        for m in MODELS:
            groups.setdefault(distinct_top1[m], []).append(PROSE_NAME[m])
        ordered = sorted(groups.items(), key=lambda kv: -len(kv[1]))
        if len(ordered) == 2:
            (f_a, ms_a), (f_b, ms_b) = ordered
            lime_lead = (f"the top-ranked feature differs across models --- "
                         f"{tt(f_a)} for {join_and(ms_a)}, but {tt(f_b)} for {join_and(ms_b)}")
        else:
            lime_lead = ("the top-ranked feature differs across models (" +
                         "; ".join(f"{tt(f_)} for {join_and(ms)}" for f_, ms in ordered) + ")")
    lime_prose = (
        f"LIME global importances show the same diffuse pattern: {lime_lead}; the "
        f"largest mean absolute weight over all models is only ${f4(lime_max_val)}$. "
        f"{neg_txt} {hw_txt}"
    )

    # (c) agreement table rows
    agree_rows = "\n".join(
        row_line(ROW_LABEL[m], [f4(sp_vals[m]), f4(ke_vals[m]), f4(pi_vals[m])])
        for m in MODELS)

    # (d) agreement + stability prose
    sp_min, sp_max = min(sp_vals.values()), max(sp_vals.values())
    ke_min, ke_max = min(ke_vals.values()), max(ke_vals.values())
    pi_min, pi_max = min(pi_vals.values()), max(pi_vals.values())
    if sp_max < 0:
        agree_strength = ("show no meaningful agreement in their global rankings --- "
                          "indeed a slightly negative correlation")
    elif sp_min >= 0.7:
        agree_strength = "agree strongly in their global rankings"
    elif sp_min >= 0.4:
        agree_strength = "show only moderate agreement in their global rankings"
    else:
        agree_strength = "agree only weakly in their global rankings"

    # group identical stability values (like DS1's hard/weighted)
    def stab_phrase():
        parts, seen = [], {}
        for m in MODELS:
            v = f4(stb[m])
            if v not in seen:
                seen[v] = []
            seen[v].append(PROSE_NAME[m])
        bits = [f"${v}$ for " + join_and(names) for v, names in seen.items()]
        return ", ".join(bits)

    if stb_near_zero:
        stab_txt = (f"Stability of the LIME repeats is again near zero: the mean pairwise "
                    f"Kendall's tau across the $20$ repeat rankings is $\\approx 0$ for every "
                    f"model ({stab_phrase()}). As on Dataset~1, individual local explanations are "
                    f"stochastic and it is the \\emph{{aggregated}} global importance (averaged over "
                    f"$400$ explanations per model) that is stable.")
    else:
        stab_txt = (f"The mean pairwise Kendall's tau across the $20$ LIME repeat rankings is "
                    f"{stab_phrase()}.")

    if sp_max < 0:
        noise_txt = ("At chance level, where both global importance vectors are "
                     "themselves dominated by noise, this slightly negative correlation "
                     "carries no semantic content --- it is what one expects when neither "
                     "vector reflects a shared decision mechanism.")
    elif sp_min >= 0.7:
        noise_txt = ("At chance level this strong agreement carries little semantic "
                     "content: both global importance vectors are dominated by noise, and "
                     "correlated noise can still correlate.")
    else:
        noise_txt = ("At chance level, where both global importance vectors are "
                     "themselves dominated by noise, even moderate agreement carries "
                     "little semantic content.")
    agree_prose = (
        f"Table~\\ref{{tab:xai_agreement_ds2}} quantifies the SHAP--LIME agreement on "
        f"Dataset~2. The two methods {agree_strength}: Spearman correlation of the global "
        f"importance vectors ranges from ${f4(sp_min)}$ ({PROSE_NAME[sp_min_m]}) to "
        f"${f4(sp_max)}$ ({PROSE_NAME[sp_max_m]}), with Kendall's tau between ${f4(ke_min)}$ "
        f"and ${f4(ke_max)}$, and per-instance Spearman correlations between ${f4(pi_min)}$ "
        f"and ${f4(pi_max)}$. {noise_txt}\n\n{stab_txt}"
    )

    # (e) permutation table rows
    perm_rows = "\n".join(
        row_line(ROW_LABEL[m], [f4(prm[m]["base_auc"]), f4(prm[m]["top5_auc_drop"]),
                                f4(prm[m]["top5_acc_drop"]), f4(prm[m]["random5_auc_drop"]),
                                f4(prm[m]["random5_acc_drop"])])
        for m in MODELS)

    # (f) permutation prose
    t5_min = min(t5_auc)
    n_smaller = sum(1 for t, r in zip(t5_auc, r5_auc) if t < r)
    if t5_min < 0:
        # negative "drops": shuffling the top-5 (marginally) improves AUC for some models
        if n_smaller == len(MODELS):
            cmp_txt = ("In all five models the top-$5$ effect is no larger than the "
                       "random-$5$ control --- permuting the supposedly most important "
                       "features hurts AUC less than permuting random ones, a pattern "
                       "consistent only with noise-level effects.")
        else:
            cmp_txt = (f"In {n_smaller} of the five models the top-$5$ effect is no larger "
                       f"than the random-$5$ control --- consistent with noise-level effects.")
        perm_prose = (
            f"Permutation faithfulness on Dataset~2 is the decisive diagnostic, and it "
            f"reverses the Dataset~1 pattern. Permuting the SHAP top-$5$ features on the "
            f"test set leaves performance essentially unchanged (positive $\\Delta$ values "
            f"in Table~\\ref{{tab:xai_permutation_ds2}} denote degradation): AUC changes by "
            f"${f4(min(t5_auc))}$--${f4(max(t5_auc))}$ and accuracy by at most "
            f"${f4(max(abs(v) for v in t5_acc))}$ in either direction, whereas permuting a "
            f"random set of five non-top features lowers AUC by ${f4(min(r5_auc))}$--"
            f"${f4(max(r5_auc))}$ (accuracy changes by ${f4(min(r5_acc))}$--"
            f"${f4(max(r5_acc))}$). {cmp_txt} Both effects are far smaller than the "
            f"$0.35$--$0.40$ top-$5$ drops on Dataset~1, confirming that no feature set is "
            f"causally load-bearing: there is no signal in these features to carry, exactly "
            f"as the chance-level AUCs predict."
        )
    else:
        if t5_ge_r5_all:
            gap_txt = (f"the top-$5$ drops are at least as large as the random-$5$ controls in "
                       f"every model, but the gap is at most ${f4(max_gap)}$ --- far smaller than "
                       f"the $0.35$--$0.37$ gaps on Dataset~1")
        else:
            gap_txt = (f"in {n_smaller} of the five models the top-$5$ drop is even smaller "
                       f"than the random-$5$ control")
        perm_prose = (
            f"Permutation faithfulness on Dataset~2 is the decisive diagnostic. Permuting the "
            f"SHAP top-$5$ features on the test set drops AUC by only ${f4(min(t5_auc))}$--"
            f"${f4(max(t5_auc))}$ and accuracy by ${f4(min(t5_acc))}$--${f4(max(t5_acc))}$, "
            f"whereas permuting a random set of five non-top features drops AUC by "
            f"${f4(min(r5_auc))}$--${f4(max(r5_auc))}$ (accuracy ${f4(min(r5_acc))}$--"
            f"${f4(max(r5_acc))}$). The top-$5$ and random-$5$ drops are of comparable small "
            f"magnitude --- {gap_txt} --- confirming that no feature set is causally "
            f"load-bearing: there is no signal in these features to carry, which is exactly "
            f"what the chance-level AUCs predict."
        )

    # (g) synthesis inline fragment (embeds after "...should be read as noise ")
    all_drops = t5_auc + r5_auc
    if t5_min < 0:
        synth_frag = (f", with top-$5$ vs.\\ random-$5$ permutation AUC changes of "
                      f"${f4(min(all_drops))}$--${f4(max(all_drops))}$ (all at noise level)")
    else:
        synth_qual = ("(comparable magnitudes, both near zero)" if t5_ge_r5_all
                      else "(both near zero)")
        synth_frag = (f", with top-$5$ vs.\\ random-$5$ permutation AUC drops of "
                      f"${f4(min(all_drops))}$--${f4(max(all_drops))}$ {synth_qual}")

    # ------------------------------------------------------- apply edits
    with open(TEX, encoding="utf-8") as fh:
        tex = fh.read()

    def replace_once(old, new):
        nonlocal tex
        n = tex.count(old)
        assert n == 1, f"expected exactly 1 occurrence, found {n}: {old[:80]!r}"
        tex = tex.replace(old, new)

    # markers (full lines)
    replace_once(
        "[DS2-TBD: SHAP global prose --- per-model top features and mean $|\\mathrm{SHAP}|$ values from xai_shap_global_ds2.csv; note whether any feature dominates or importance is diffuse.]",
        shap_prose)
    replace_once(
        "[DS2-TBD: LIME global prose --- per-model top features, signed-weight pattern from xai_lime_global_ds2.csv.]",
        lime_prose)
    # agreement rows block (5 lines)
    old_agree = "\n".join(row_line(ROW_LABEL[m], ["[TBD]", "[TBD]", "[TBD]"]) for m in MODELS)
    replace_once(old_agree, agree_rows)
    replace_once(
        "[DS2-TBD: agreement prose + LIME repeat stability values (mean pairwise Kendall across the $20$ repeats) from xai_stability_ds2.csv.]",
        agree_prose)
    # permutation rows block (5 lines)
    old_perm = "\n".join(row_line(ROW_LABEL[m], ["[TBD]"] * 5) for m in MODELS)
    replace_once(old_perm, perm_rows)
    replace_once(
        "[DS2-TBD: permutation prose --- at chance level the top-$5$ and random-$5$ drops are expected to be small and of comparable magnitude; state the actual values from xai_permutation_ds2.csv and interpret (no feature is causally load-bearing because there is no signal to carry).]",
        perm_prose)
    # match the trailing "noise " as well so the comma lands directly after it
    replace_once(
        "noise [DS2-TBD: one-sentence quantitative summary --- e.g., top-$5$ vs.\\ random-$5$ permutation drops of comparable small magnitude]",
        "noise" + synth_frag)

    # ------------------------------------------------------------- verify
    leftover = [tok for tok in ("[TBD]", "[DS2-TBD") if tok in tex]
    assert not leftover, f"markers remain after fill: {leftover}"

    with open(TEX, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(tex)

    # --------------------------------------------------------- numbers sheet
    lines = []
    lines.append("DS2 XAI NUMBERS SHEET (source of every number inserted into the paper)")
    lines.append("=" * 70)
    for m in MODELS:
        lines.append(f"\n[{m}]")
        lines.append("  SHAP top-5: " + ", ".join(f"{f_}={f4(v)}" for f_, v in shap_top[m]))
        lines.append("  LIME top-5 (abs/signed): " +
                     ", ".join(f"{f_}={f4(a)}/{f4(s)}" for f_, a, s in lime_top[m]))
        lines.append(f"  agreement: spearman={f4(sp_vals[m])} kendall={f4(ke_vals[m])} per_inst={f4(pi_vals[m])}")
        lines.append(f"  stability (mean pairwise Kendall): {stb[m]:.6f}")
        p = prm[m]
        lines.append(f"  permutation: base={f4(p['base_auc'])} top5AUC={f4(p['top5_auc_drop'])} "
                     f"top5acc={f4(p['top5_acc_drop'])} rand5AUC={f4(p['random5_auc_drop'])} "
                     f"rand5acc={f4(p['random5_acc_drop'])}")
        lines.append("  top5 features: " + "; ".join(
            str(f_).strip() for f_ in str(p["top5_features"]).split(";")))
    sheet = "\n".join(lines) + "\n"
    with open(os.path.join(RESULTS, "ds2_xai_numbers_sheet.txt"), "w",
              encoding="utf-8") as fh:
        fh.write(sheet)

    print("FILLED OK. Markers replaced; zero [TBD]/[DS2-TBD] remain.")
    print(f"Numbers sheet: {os.path.join(RESULTS, 'ds2_xai_numbers_sheet.txt')}")
    print()
    print(sheet)


if __name__ == "__main__":
    main()
