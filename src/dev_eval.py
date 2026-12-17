"""Model selection on a DEVELOPMENT period, kept separate from the Polymarket
backtest (2024-2026) so that feature choices are not tuned on the test.

Train on films/weekends before 2023-01-01, evaluate on 2023.
Metrics on the log10 scale: bias (mean error), RMSE, and mean log-likelihood
(higher is better; rewards a correct spread, not just a correct centre).
Usage: python src/dev_eval.py
"""
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm

from common import PROCESSED, ROOT
from features import CATEGORICAL, NUMERIC, features, load_history, weekend_pairs
from models import DROP_CATEGORICAL, DROP_NUMERIC, DROP_TARGET, TEAM_DROP_NUMERIC, LogNormalModel

warnings.filterwarnings("ignore")
SPLIT, END = "2023-01-01", "2024-01-01"


def score(model, test, target):
    mu, sig = model.predict(test)
    e = test[target].to_numpy() - mu
    return {"bias": e.mean(), "rmse": np.sqrt((e ** 2).mean()),
            "loglik": norm.logpdf(e, 0, sig).mean(), "sigma": np.mean(sig), "n_test": len(test)}


def opening_variants():
    base = [c for c in NUMERIC if c != "year_trend"]
    return {
        "V0 all features, all films": (NUMERIC, 0),
        "V1 no year trend": (base, 0),
        "V2 V1 + wide only (>=1000 theaters)": (base, 1000),
        "V3 V2 + theaters curvature": (base + ["log_theaters_sq"], 1000),
        "V4 V3 without Wikipedia": ([c for c in base if "wiki" not in c] + ["log_theaters_sq"], 1000),
        "V5 V3, COVID years dropped": (base + ["log_theaters_sq"], 1000, "nocovid"),
        "V6 V3, recency half-life 3y": (base + ["log_theaters_sq"], 1000, 3),
        "V7 V3, recency half-life 1.5y": (base + ["log_theaters_sq"], 1000, 1.5),
    }


def main():
    F = features(pd.read_csv(PROCESSED / "films.csv"), load_history(ROOT))
    F = F[~F.is_rerelease & F.log_open.notna()]
    rows = []
    for name, (num, min_th, *opt) in opening_variants().items():
        opt = opt[0] if opt else None
        d = F[F.opening_theaters_chart >= min_th] if min_th else F
        if opt == "nocovid":
            d = d[d.covid_era == 0]
        tr, te = d[d.release_date < SPLIT], F[(F.release_date >= SPLIT) & (F.release_date < END)
                                               & (F.opening_theaters_chart >= 1000)]
        for hetero in [None, "log_theaters"]:
            hl = opt if isinstance(opt, (int, float)) else None
            m = LogNormalModel(num, CATEGORICAL, "log_open", sigma_by=hetero,
                               half_life_years=hl, date_col="release_date").fit(tr)
            rows.append({"model": "opening", "variant": name + (" +hetero sigma" if hetero else ""),
                         **score(m, te, "log_open")})

    daily = pd.read_csv(PROCESSED / "bom_daily.csv")
    P = weekend_pairs(pd.read_csv(PROCESSED / "bom_weekends.csv"), features(
        pd.read_csv(PROCESSED / "films.csv"), load_history(ROOT)), daily)
    P = P[P.prev_theaters >= 1000]
    tr, te = P[P.end < SPLIT], P[(P.end >= SPLIT) & (P.end < END)]
    for name, num, cat in [("team average", [], []), ("team regression", TEAM_DROP_NUMERIC, []),
                           ("full without daily", [c for c in DROP_NUMERIC if c not in
                            ("weekday_hold", "prev_sun_fri", "daily_missing")], DROP_CATEGORICAL),
                           ("full with daily", DROP_NUMERIC, DROP_CATEGORICAL)]:
        for hetero in [None, "log_prev_gross"]:
            m = LogNormalModel(num, cat, DROP_TARGET, sigma_by=hetero,
                               alpha=1e-6 if not cat else 1.0).fit(tr)
            rows.append({"model": "drop", "variant": name + (" +hetero sigma" if hetero else ""),
                         **score(m, te, DROP_TARGET)})
            m = LogNormalModel(num, cat, DROP_TARGET, sigma_by=hetero, alpha=1e-6 if not cat else 1.0,
                               half_life_years=3, date_col="end").fit(tr)
            name_hl = name + " +recency 3y"
            rows.append({"model": "drop", "variant": name_hl + (" +hetero sigma" if hetero else ""),
                         **score(m, te, DROP_TARGET)})
    out = pd.DataFrame(rows)
    out.to_csv(PROCESSED / "dev_eval.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
