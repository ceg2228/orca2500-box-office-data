"""Opening-weekend and weekend-to-weekend models, and bracket probabilities.

Both models predict a log10 quantity with a normal error:
  opening model: log10(opening gross)
  drop model:    log10(this weekend / previous weekend)   (= log of share kept;
                 same target as second_weekend_model.py, there in natural log)
Bracket probability = P(low <= gross < high) under N(mu, sigma), where sigma
comes from the training residuals (optionally depending on film size).
"""
import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t
from sklearn.linear_model import Ridge

from features import CATEGORICAL, NUMERIC


class LogNormalModel:
    """Ridge regression on standardized features + a residual spread model.

    sigma_by: optional column; if given, residual |error| is regressed on it so
    small films (noisier) get wider distributions than blockbusters.
    df_t: degrees of freedom of a Student-t error (None = normal)."""

    def __init__(self, numeric, categorical, target, alpha=1.0, sigma_by=None, df_t=None,
                 half_life_years=None, date_col=None):
        self.numeric, self.categorical, self.target = numeric, categorical, target
        self.alpha, self.sigma_by, self.df_t = alpha, sigma_by, df_t
        # recency weighting: a film N years older than the newest counts 0.5**(N/half_life)
        self.half_life, self.date_col = half_life_years, date_col

    def _design(self, d, fit=False):
        X = d[self.numeric].astype(float).copy()
        if fit:
            self.med = X.median()
        X = X.fillna(self.med).fillna(0)
        if self.categorical:
            C = pd.get_dummies(d[self.categorical].astype(str), drop_first=False)
            if fit:
                self.cat_cols = C.columns
            C = C.reindex(columns=self.cat_cols, fill_value=0)
            X = pd.concat([X, C.astype(float)], axis=1)
        if X.shape[1] == 0:            # intercept-only model (team "average")
            return np.zeros((len(d), 1))
        if fit:
            self.mu_x, self.sd_x = X.mean(), X.std().replace(0, 1)
        return ((X - self.mu_x) / self.sd_x).to_numpy()

    def fit(self, d):
        d = d.dropna(subset=[self.target])
        X = self._design(d, fit=True)
        y = d[self.target].to_numpy()
        w = np.ones(len(d))
        if self.half_life:
            age = (d[self.date_col].max() - d[self.date_col]).dt.days.to_numpy() / 365.25
            w = 0.5 ** (age / self.half_life)
        self.reg = Ridge(alpha=self.alpha).fit(X, y, sample_weight=w)
        resid = y - self.reg.predict(X)
        n, k = X.shape
        self.sigma = np.sqrt((w * resid ** 2).sum() / w.sum() * n / max(n - k, 1))
        if self.sigma_by:
            z = d[self.sigma_by].astype(float).fillna(d[self.sigma_by].median()).to_numpy()
            A = np.column_stack([np.ones(n), z])
            # E|e| = sigma * sqrt(2/pi) for a normal error
            self.sig_coef = np.linalg.lstsq(A, np.abs(resid) / np.sqrt(2 / np.pi), rcond=None)[0]
            self.sig_z_med = np.median(z)
        self.n_train = n
        return self

    def predict(self, d):
        mu = self.reg.predict(self._design(d))
        if self.sigma_by:
            z = d[self.sigma_by].astype(float).fillna(self.sig_z_med).to_numpy()
            sig = np.clip(self.sig_coef[0] + self.sig_coef[1] * z, 0.5 * self.sigma, 2 * self.sigma)
        else:
            sig = np.full(len(d), self.sigma)
        return mu, sig

    def cdf(self, x, mu, sig):
        z = (x - mu) / sig
        return student_t.cdf(z, self.df_t) if self.df_t else norm.cdf(z)


def bracket_prob(model, mu, sig, low_m, high_m, offset=0.0):
    """P(low <= gross < high), gross in $M. `offset` (log10 $) is added to the
    model's prediction, e.g. log10(previous weekend) for the drop model."""
    lo = -np.inf if (low_m is None or pd.isna(low_m)) else np.log10(low_m * 1e6) - offset
    hi = np.inf if (high_m is None or pd.isna(high_m)) else np.log10(high_m * 1e6) - offset
    return float(model.cdf(hi, mu, sig) - model.cdf(lo, mu, sig))


OPENING_TARGET = "log_open"
# chosen on the 2023 development period (dev_eval.py), not on the Polymarket backtest
OPENING_MIN_THEATERS = 1000
OPENING_HALF_LIFE = 3

DROP_NUMERIC = ["weekday_hold", "prev_sun_fri", "daily_missing", "log_prev_gross", "log_prev_theaters", "log_prev_avg", "theater_change_ratio",
                "prev_share_kept", "prev_share_missing", "week_n", "target_holiday",
                "target_december", "post_holiday", "n_new_wide", "g_Horror", "g_Family",
                "g_Animation", "g_Documentary", "is_franchise", "covid_era"]
DROP_CATEGORICAL = ["rating"]
DROP_TARGET = "log_share_kept"

# Your teammate's specification (second_weekend_model.py), kept as a baseline
TEAM_DROP_NUMERIC = ["log_prev_gross", "theater_change_ratio"]


class SequelRatioModel:
    """Reference-class forecast for sequels (Tetlock's base-rate habit):
    log10(opening) = log10(previous installment's opening) + typical log ratio,
    spread = std of log ratios, both from EARLIER wide sequels in the data."""

    def fit(self, d):
        s = d.dropna(subset=["franchise_prev_log_open", "log_open"])
        r = s.log_open - s.franchise_prev_log_open
        self.shift, self.sigma, self.n_train = r.median(), r.std(), len(s)
        return self

    def predict(self, d):
        mu = d.franchise_prev_log_open.to_numpy() + self.shift
        return mu, np.full(len(d), self.sigma)

    def cdf(self, x, mu, sig):
        return norm.cdf((x - mu) / sig)
