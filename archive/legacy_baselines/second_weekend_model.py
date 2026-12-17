"""Second-weekend baseline. Run next to second_weekend.csv:  python second_weekend_model.py

Target: log(second weekend / opening weekend).
Models: (1) average of past films, (2) linear regression on opening size and theater change.
Validation: leave one year out (fit on two years, predict the third).
"""
from math import erf, sqrt

import numpy as np
import pandas as pd

THRESHOLDS = [0.35, 0.45, 0.55]  # event: film keeps more than this share of its opening

df = pd.read_csv("second_weekend.csv")
df["year"] = df["weekend"].str[:4]
y = np.log1p(df["drop_pct"]).to_numpy()
features = {
    "average": np.ones((len(df), 1)),
    "regression": np.column_stack([
        np.ones(len(df)),
        np.log(df["opening_gross_est"]),
        df["theater_change"] / df["opening_theaters"],
    ]),
}

for name, X in features.items():
    errors, brier = [], []
    for year in sorted(df["year"].unique()):
        test = (df["year"] == year).to_numpy()
        coef = np.linalg.lstsq(X[~test], y[~test], rcond=None)[0]
        resid = y[~test] - X[~test] @ coef
        sd = sqrt((resid ** 2).sum() / (len(resid) - X.shape[1]))
        for pred, actual in zip(X[test] @ coef, y[test]):
            errors.append(abs(np.exp(pred) - np.exp(actual)))
            for k in THRESHOLDS:
                prob = 0.5 * (1 - erf((np.log(k) - pred) / (sd * sqrt(2))))
                brier.append((prob - (actual > np.log(k))) ** 2)
    print(f"{name:11s} mean error in share kept: {np.mean(errors):.3f}   Brier: {np.mean(brier):.3f}")
