"""Smoke test: verify the LIME path works with the installed lime version.

Loads DS1 + LR1, builds the background, and runs lime_weights on 2 instances
with 1 repeat (monkeypatched) so it finishes in seconds.
"""
import json
import os
import time

import numpy as np
from sklearn.model_selection import train_test_split

import run_protocol as rp
import xai_analysis as xa

SEED = rp.SEED

def main():
    t0 = time.time()
    key = "ds1"
    X, y, _, _ = rp.load_dataset(key)
    feat_names = list(X.columns)
    X_train, X_test, y_train, y_test = train_test_split(
        X.values, y.values, test_size=0.2, stratify=y, random_state=SEED)

    meta = json.load(open(os.path.join(xa.RESULTS, f"meta_{key}.json")))
    best = meta["best_single_model"]
    pipe = rp.joblib.load(os.path.join(rp.MODELS_OUT, f"{key}_best_single_{best}.joblib"))

    bg = xa.make_background(X_train, y_train)
    rep_list = xa.representative_instances(X_test, y_test)
    X_rep = np.array([X_test[i] for _, i in rep_list[:2]])  # only 2 instances

    f = xa.make_score_fn(pipe, None, None)
    xa.LIME_REPEATS = 1  # one repeat is enough to validate the API path

    lime_imp, repeat_w = xa.lime_weights(f, bg, X_rep, feat_names)
    print("OK lime_weights returned")
    print("mean_abs_global shape:", lime_imp.shape)
    print("repeat_w shape:", repeat_w.shape)
    top3 = np.argsort(lime_imp)[::-1][:3]
    print("top3 features:", [feat_names[j] for j in top3],
          "weights:", [round(float(lime_imp[j]), 4) for j in top3])
    print(f"smoke test passed in {time.time() - t0:.1f}s")

if __name__ == "__main__":
    main()
