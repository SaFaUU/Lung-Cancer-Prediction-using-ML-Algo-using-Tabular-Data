# LungEEO: Explainable Ensemble Framework for Lung Cancer Prediction

Code and data for the manuscript "LungEEO: An Optimized Explainable
Ensemble Framework for Lung Cancer Prediction," submitted to
*Engineering Reports*. The study compares 74 model configurations
across 12 algorithms on two tabular datasets, combines the top three
with four ensemble strategies (hard voting, soft voting, weighted
voting, stacking), and evaluates SHAP and LIME explanations for
rank agreement and stability.

## Repository layout

```
dataset/                          the two data snapshots used in the paper
  README.md                       provenance and SHA-256 checksums
revised_protocol/
  run_protocol.py                 main protocol: preprocessing, CV, ensembles, tests
  make_figures.py                 generates the paper figures from results/
  xai_analysis.py                 SHAP/LIME analysis
  fill_ds2_xai.py                 Dataset 2 explainability backfill
  VALIDATION_NOTES.md             protocol decisions and dataset facts
  requirements.txt                Python dependencies
  results/                        all result tables cited in the paper,
                                  including the selection records
Project_ICS_500_LungCancer_Prediction_Dataset1.ipynb
Project_ICS_500_LungCancer_Prediction_Dataset2.ipynb
                                  early exploratory analysis; superseded by
                                  revised_protocol/
```

## Data

Both datasets are provided in `dataset/` as the exact snapshots used
in the analysis. Each file is identified by SHA-256 checksum; see
`dataset/README.md` for provenance details and verification
commands. Dataset 1 (5,000 records) originates from a widely
circulated Kaggle collection whose original page no longer resolves.
Dataset 2 (20,000 records) is an undocumented synthetic file
distributed with the project; the paper reports this provenance gap
as a limitation.

## Running the analysis

```
pip install -r revised_protocol/requirements.txt
python revised_protocol/run_protocol.py     # full protocol, writes results/
python revised_protocol/make_figures.py     # figures from results/
python revised_protocol/xai_analysis.py     # SHAP/LIME analysis
```

The scripts resolve the dataset files from the repository layout
(`dataset/` next to `revised_protocol/`), so they can be run from any
working directory. `run_protocol.py` writes all tables to
`revised_protocol/results/`. Runtime is on the order of hours on a
laptop CPU; the configuration was not tuned for speed.

## Results

Every table in the paper is reproduced by a CSV in
`revised_protocol/results/`. The member-selection records cited in
the methods section are `inner_selection_ds1.csv`,
`inner_selection_ds2.csv`, `outer_fold_selection_ds1.csv`, and
`outer_fold_selection_ds2.csv`.

## License

The code is released under the MIT license (see `LICENSE`). The data
files are provided as-is for verification and reproduction; their
distribution terms could not be fully verified and are documented in
`dataset/README.md`.