# VALIDATION NOTES -- Revised LungEEO Protocol

Companion document to the revised manuscript and response letter. Records every
environmental fact, seed, protocol decision, and known anomaly so that all
reported numbers are traceable and reproducible. **Nothing in the paper is
claimed beyond what this file documents.**

## 1. Environment (all results produced here)

| Item | Value |
|---|---|
| OS | Windows 11 |
| Hardware | AMD Ryzen 9 9900X (12 cores / 24 threads), 64 GB RAM, NVIDIA GeForce RTX 5090 (32 GB VRAM) — present but **not used by the protocol**; all training ran on CPU |
| Python | 3.13.5 (Anaconda) |
| numpy / pandas / scipy | 2.1.3 / 3.0.3 / 1.15.3 |
| scikit-learn / imbalanced-learn | 1.6.1 / 0.13.0 |
| xgboost / lightgbm / catboost | 3.4.1 / 4.6.0 / 1.2.10 |
| shap / lime | 0.54.1 / 0.2.0.1 |
| joblib / matplotlib / seaborn | 1.4.2 / 3.10.0 / 0.13.2 |

Exact pins: `requirements.txt`. The original manuscript's claim that an RTX 3060
GPU was used for training is **false on both counts**: (a) the machine actually
carries an NVIDIA GeForce **RTX 5090** (32 GB; driver 616.64, CUDA UMD 13.4),
and (b) **no estimator used it** — all training ran on the CPU. Verified:
`run_protocol.py` sets no device/task_type anywhere (grep-clean); XGBoost and
LightGBM run with their default CPU device settings; CatBoost's documented
default is `task_type='CPU'`, confirmed empirically — a probe CatBoost fit under
default settings never appeared in `nvidia-smi --query-compute-apps` during the
whole fit, while the same fit forced to `task_type='GPU'` did (and was ~5x
*slower* than CPU here with `thread_count=1` under WDDM + VRAM pressure from an
unrelated local LLM server holding ~30 GB). Corrected in the revised
Experimental Setup. Note: under Windows WDDM, `nvidia-smi`'s process list shows
*nearly every* desktop process (explorer, chrome, ...) with `[N/A]` memory, so
mere presence there is not evidence of GPU training.

## 2. Reproducibility design

- Global seed `SEED = 42` for: train/test split, stratified CV folds, SMOTE,
  k-means backgrounds/representatives, SHAP/LIME sampling, bootstrap resamples.
- All estimators single-threaded (`n_jobs=1`, `thread_count=1`, CPU device) so
  results are reproducible on the same hardware.
- Parallelism (joblib/loky) is used only to run *independent* outer folds and
  independent ranking configs concurrently; it never changes any fitted value.
- Launch environment: `LOKY_MAX_CPU_COUNT=12` (suppresses a non-fatal `wmic`
  CPU-probe warning on Windows 11 where `wmic` was removed).

## 3. Protocol decisions (mapped to reviewer comments)

1. **Split-first, leakage-free pipeline** (R1-M2 / R2-2b): stratified 80/20
   split (seed 42) before any fitting; StandardScaler and SMOTE fitted on the
   training partition only (SMOTE as an `imblearn.pipeline.Pipeline` step, which
   applies it at fit time only); the natural-prevalence test set is never
   resampled or scaled.
2. **DS2 deduplication** (R1-M5): 429 exact-duplicate rows removed before
   splitting (20,000 -> 19,571). DS1 had 0 exact duplicates.
3. **Model pool**: 74 configs = original 50 + XGBoost/LightGBM/CatBoost (8
   each: n_estimators {200,500} x depth/leaves {3,6}/{15,31}/{4,6} x
   learning_rate {0.05,0.1}).
4. **LR2 re-specification** (footnoted in manuscript): original
   `penalty=None` is invalid in scikit-learn >= 1.2; re-specified as default
   `LogisticRegression()` (near-duplicate of LR5); kept only for comparability
   with the original 50-config pool.
5. **Member selection**: top-3 by inner 5-fold CV AUC on the train partition,
   max one per algorithm family.
6. **Weighted-voting weights**: normalized inner-CV AUC of the selected members
   (replaces the original hardcoded `[5,2,1]`).
7. **Stacking meta-learner**: `LogisticRegression` trained on out-of-fold
   predictions (cv=5) -- no in-sample stacking bias.
8. **Uncertainty**: repeated stratified 5x3 CV (identical folds); paired
   bootstrap CIs over folds (1000 resamples) and test instances (1000
   resamples); exact McNemar via two-sided `scipy.stats.binomtest` on discordant
   pairs (scipy 1.15 removed `scipy.stats.mcnemar`; the exact binomial form is
   the standard modern replacement).
9. **Hard-voting AUC/AP**: computed from the normalized weighted vote proportion
   as a ranking score (hard voting has no calibrated probabilities); documented
   wherever such values appear.

## 4. Dataset facts (verified directly from the files)

- **DS1** `lung_cancer_dataset.csv`: 5000 x 18; label PULMONARY_DISEASE
  NO=2963 / YES=2037 (40.74%); AGE mean 57.22, std **15.80** (original Table 1
  printed 0.50 -- typo, corrected), range 30-84; 0 exact duplicates; no missing
  values. Source: Kaggle "Lung Cancer Prediction Dataset" (shantanugarg274),
  bib key `LungCanc6:online`. The schema lineage is consistent with the
  Chandrasekar et al. survey dataset (bib key `LundCanc11:online`); that
  citation is retained **only** as a schema-lineage reference because the
  original Kaggle page could not be independently re-verified at revision time
  (Kaggle blocks automated fetches; search-engine snippets only).
- **DS2** `lcs_synthetic_20000.csv`: 20,000 x 16 raw -> 19,571 after removing
  429 exact-duplicate rows; label LUNG_CANCER YES=17,012 / NO=2,559 (86.92%
  after dedup); AGE mean 62.21, std 8.25, range 30-87; binary features encoded
  1/2; GENDER string M/F, mapped F=0 / M=1 in the revised protocol (matches the
  original notebook's LabelEncoder convention). Note: 131 feature combinations
  carry conflicting labels; only *exact* duplicates (identical features AND
  label) were removed, per the agreed deduplication rule. **Provenance:
  synthetic benchmark** -- the file name self-declares it as synthetic; no
  public release, generation script, or generating study could be identified
  despite a targeted search. The file is gitignored in the code repository.
  This documentation gap is reported as a limitation in the manuscript; DS2
  results are framed as performance on a synthetic label only. See also the
  no-signal finding in Section 5.

## 5. Known anomalies (evidence, not hidden)

- **DS2 carries no learnable signal (verified, not assumed).** On the leakage-free
  split, every pool member's inner-CV AUC is at chance level (e.g. LR1 0.5005,
  RF3 0.4823, XGB_200_6_0.05 0.5035); a plain unscaled, unresampled
  LogisticRegression reaches test AUC 0.5035 (train 0.5268 -- no overfitting,
  just noise); the maximum absolute Pearson correlation between any feature and
  the label is 0.015 (GENDER) and no feature exceeds 0.05. This is consistent
  with the original notebook's own DS2 numbers: in `model_results.csv` the best
  model (RF family, acc 0.83-0.84) sits *below* the natural majority-class
  baseline of 0.869, and DT2/DT3/DT4/GB4/GB7 are degenerate constant predictors
  (acc ~0.50 on their SMOTE-balanced test set). Consequence: DS2 is reported as
  a synthetic stress benchmark; its role in the revised paper is to show that
  the protocol reports honest chance-level discrimination, stable calibration,
  and non-significant ensemble-vs-single differences instead of inflated ones.
  All DS2 numbers in the manuscript come from the full run (no cherry-picking).
- **GENDER encoding bug found and fixed before the DS2 run.** The first full
  run completed DS1 (22.0 min) but crashed on DS2: `load_dataset` guarded the
  text-encoding branch with `X[gcol].dtype == object`, which is False under
  pandas 3.0.3 because string columns now have dtype `str`. DS1 was unaffected
  (its GENDER column is already int64 in the file). Fix: type-based check
  `pd.api.types.is_numeric_dtype(...)` with an explicit unmapped-value guard;
  encoding follows the original notebook's LabelEncoder convention
  (sorted uniques -> F=0, M=1 for DS2), which is deterministic and row-order
  independent. Flipping a binary feature is a pure reparameterization, so this
  choice cannot change any reported metric. DS1 results were produced before
  the fix and are unaffected (numeric-as-is path).
- **Original `model_results.csv` NaN AUC/AP**: several rows of the original
  results file contain NaN for ROC-AUC and average precision (notably some LR
  rows), while identical rows elsewhere carry value 0.612814 -- evidence that
  the original notebook's result table was assembled inconsistently (R1-M4).
  The revised protocol recomputes every metric from saved predictions, so no
  NaN can enter a reported table.
- **Original Table 3** numbers were 10-fold CV means computed on the SMOTE'd +
  scaled training set (i.e., before the leakage-free split); they are not
  comparable to the revised test-set metrics and are retained in the response
  letter only for traceability.
- **scipy 1.15.3** has no `scipy.stats.mcnemar`; see decision 8 above.
- **sklearn 1.6.1** fits internal clones of VotingClassifier/StackingClassifier
  members; all member-level predictions in this codebase use the fitted
  `ens.estimators_` objects (never the constructor-time instances).
- **Installed lime API quirks (two XAI launches crashed, both fixed in
  `xai_analysis.py`).** (1) This build's `LimeTabularExplainer.explain_instance`
  has no `random_state` keyword argument; LIME draws its neighborhood samples
  from the global numpy RNG, so the code seeds `np.random.seed(SEED + 1000*i + r)`
  before each call instead (deterministic per instance/repeat). (2) In
  classification mode, `predict_fn` must return `(n_samples, n_classes)` rows
  summing to 1; a scalar P(positive) raises `NotImplementedError` at
  `lime_tabular.py:361`, so the code wraps the score function with
  `np.column_stack([1-p, p])`. SHAP is unaffected and still uses the scalar
  P(positive) function. Smoke test `smoke_lime.py` validates the fixed path in
  <1 s before any full run.

## 6. Run log & outputs

- Full run log: `protocol_run.log` (launch 1: DS1 completed; DS2 crashed on the
  GENDER bug, see Section 5). DS2 re-runs: `protocol_run_ds2_oom_launch2.log`
  (launch 2), `protocol_run_ds2.log` (launch 3), and the successful
  `protocol_run_ds2_launch3.out.log` / `.err.log` (launch 4; the "launch3" in
  the filename is historical -- it was the third detached relaunch attempt).
- Result tables: `results/*.csv` + `results/meta_{ds1,ds2}.json`.
- Final models: `models_revised/{key}_best_single_*.joblib`,
  `models_revised/{key}_ensemble_{hard,weighted,soft,stacking}.joblib`.
- XAI outputs: `results/xai_*.csv`, `results/xai_shap_values_*.npz`,
  `results/meta_xai_{key}.json`; XAI run log: `xai_run.out.log` / `.err.log`.
- Figures: `figures/*.png` (300 dpi).

Runtimes (wall clock, RP_NJOBS workers across the 15 outer-CV fold tasks; all
estimators single-threaded):
- DS1 (launch 1, 2026-10-23 17:52 -> 18:14, workers=12): **22.0 min** total
  (inner selection ~1 min; outer 5x3 CV in parallel 20.1 min; final fits + test
  metrics + subgroups ~0.9 min).
- DS2 (launch 4, 2026-10-23 19:39 -> 2026-10-24 00:26, workers=6): **286.8 min**
  total, per `protocol_run_ds2_launch3.out.log`:
  - inner 5-fold CV ranking of 74 configs: 19:39:35 -> 19:50:38 (~11 min);
  - outer 5x3 CV (15 fold tasks in parallel, workers=6): 19:50:38 -> 00:16:18
    (~2 h 26 min; the log reports joblib "Done 15 out of 15 | elapsed:
    265.7 min" for this phase);
  - final fits on full train (SMOTE in-train only), ensembles, bootstrap
    significance, subgroups, calibration and ROC/PR curves: 00:16:18 ->
    00:26:25 (~10 min).

DS2 launch history (incident log; all three failed launches are reproducible
only in their failures -- see below):
- Launch 2 (`protocol_run_ds2_oom_launch2.log`, 18:22 -> 18:36, workers=12):
  inner selection completed at 18:32:34 with the same top-3 as launch 4; outer
  CV then died on `numpy._ArrayMemoryError: Unable to allocate 520. MiB for an
  array with shape (3132, 21774)` -- 12 parallel fold workers each holding
  SMOTE'd fold copies exceeded available RAM.
- Launch 3 (`protocol_run_ds2.log`, 18:45 -> last output 19:15:26, workers=6):
  inner selection completed at 18:57:57 (again the identical top-3); the outer
  CV phase then produced no further output and no traceback -- the process was
  killed externally (silent kill; no error in log or err stream). The run was
  relaunched detached from any terminal session
  (`Start-Process -WindowStyle Hidden`) so it could not be taken down with a
  console window.
- Determinism check: all three DS2 launches selected the identical top-3
  members (SVC1, NB-G, CB_200_6_0.05) with identical inner-CV AUCs
  (0.5157 / 0.5119 / 0.5111) and identical normalized weights, confirming the
  SEED=42 pipeline is fully deterministic across launches.

XAI run #5 (`xai_run.out.log` / `xai_run.err.log`, launched 2026-10-24
01:05:48 as `python -X utf8 -m xai_analysis both`, detached,
LOKY_MAX_CPU_COUNT=12):
- **Parallelization**: each (dataset, model) pair runs in its own
  `ProcessPoolExecutor` worker (5 workers per dataset; all estimators remain
  single-threaded inside a worker). Every random draw is seeded identically per
  worker regardless of scheduling, so outputs are identical to the pre-refactor
  sequential loop (`XAI_SEQUENTIAL=1` fallback; pre-refactor copy kept as
  `xai_analysis_seq_backup.py`). Determinism check: parallel DS1 single_LR1
  SHAP top-3 (SMOKING, THROAT_DISCOMFORT, BREATHING_ISSUE) is identical to the
  sequential run #4.
- **DS1 XAI**: 01:05:51 -> 01:35:03 = **29.2 min** wall (single_LR1 0.3 min;
  soft/stacking 28.9 min; hard/weighted 29.1 min -- the three tree ensembles are
  the bottleneck under 5-way core contention).
- **DS2 XAI**: 01:35:03 -> 14:03:48 = **748.7 min** wall (~12.5 h), per the
  `===== XAI DS2 DONE in 748.7 min =====` marker at 14:03:48. Per-worker times
  (all five workers started together at 01:35:03): single_SVC1 719.1 min,
  stacking 724.5, hard 733.6, weighted 743.1, soft 748.7 -- the slowest worker
  (soft voting) sets the total wall time. The best single model is an RBF
  `SVC(probability=True)` with 15,463 support vectors (measured ~0.98 ms/row
  for `predict_proba`, single-threaded), which dominated the cost as predicted;
  the ~14--18 h estimate was conservative. All DS2 XAI artifacts verified
  present: 5 CSVs + 5 npz (27,064 B each) + `meta_xai_ds2.json`.
- **shap 0.54.1 KernelExplainer cost structure (measured, not assumed)**: this
  port evaluates `nsamples x len(background)` model rows per explained instance
  (`_kernel.py` builds `synth_data = np.tile(self.data.data, (nsamples, 1))`; a
  row-counting wrapper measured exactly 409,701 model rows for nsamples=4096 and
  the 100 k-means background centers). For DS1's tree ensembles (~25-50 us/row)
  that is ~29 min per worker; for DS2's SVC1 it makes the first SHAP stage alone
  ~11 h per worker. LIME cost is independent of nsamples: measured 96 s per
  representative instance (20 repeats x 5000 samples). The XAI protocol itself
  (nsamples=4096, background = 100 k-means centers from a 500-sample stratified
  train subset, 100 stratified test instances, LIME 20 reps x 20 repeats x 5000
  samples) is identical across both datasets; only wall time differs.
