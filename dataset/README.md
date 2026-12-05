# Dataset snapshots

These are the exact data snapshots used in the paper *"LungEEO: An
Optimized Explainable Ensemble Framework for Lung Cancer Prediction"*
(submitted to *Engineering Reports*). SHA-256 checksums identify each
file so any copy can be verified against the snapshot used in the
analysis.

## `lung_cancer_dataset.csv`

- 5,000 rows x 18 columns; columns include 15 self-reported
  risk-factor/symptom fields plus `PULMONARY_DISEASE` (the target).
- Attributed to user *shantanugarg274* on Kaggle ("Lung Cancer
  Prediction Dataset"). The original Kaggle page no longer resolves
  (checked December 2026); copies of the same file remain in
  circulation on other public repositories.
- `PULMONARY_DISEASE` is a native column of the published file. The
  authors did not derive, encode, or transform it, and no predictor
  was used to help define it. No documentation of the original
  publisher's labeling procedure accompanied the file, so the
  procedure cannot be reconstructed from the available materials.
- No original license could be verified; the file is redistributed
  here as an archived snapshot of a widely circulated public survey
  collection.

SHA-256:
`e8160c73bfbe900dac105da3d8822a772d8d6ce0503f7d84e3dc86b6b1f394d7`

## `lcs_synthetic_20000.csv`

- 20,000 rows x 16 columns (19,571 rows after removing 429 exact
  duplicates during analysis).
- Called synthetic because: (1) the file name self-declares it as
  synthetic; (2) no public release, generation script, or generating
  study could be identified despite a targeted search; (3) its
  statistical profile matches generated data (all pairwise feature
  associations negligible, max |phi| = 0.021; no feature-label Pearson
  correlation above 0.05).
- The file was distributed with the project's code without
  documentation. No license or distribution terms governing it could
  be verified; this provenance gap is reported as a limitation in the
  paper.

SHA-256:
`c6e65d0469fb82b95abbd6d787057a45fa6efe23873f20eaaa1f5d4cad98f67c1`

## Verify a copy

Windows (PowerShell):

```powershell
Get-FileHash .\lung_cancer_dataset.csv -Algorithm SHA256
Get-FileHash .\lcs_synthetic_20000.csv -Algorithm SHA256
```

Linux/macOS:

```bash
sha256sum lung_cancer_dataset.csv lcs_synthetic_20000.csv
```