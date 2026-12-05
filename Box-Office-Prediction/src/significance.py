"""Is a Brier difference bigger than noise? Paired bootstrap over EVENTS
(brackets of one event are not independent, so events are resampled whole).
Usage: python src/significance.py   -> data/processed/backtest_significance.csv"""
import warnings

import numpy as np
import pandas as pd

from backtest import rolling_stack
from common import PROCESSED

warnings.filterwarnings("ignore")


def paired(d, a, b, n=5000, seed=0):
    e = d.assign(sa=(d[a] - d.outcome) ** 2, sb=(d[b] - d.outcome) ** 2).groupby("event_id")[
        ["sa", "sb"]].agg(["sum", "size"])
    sa, sb, k = e[("sa", "sum")].to_numpy(), e[("sb", "sum")].to_numpy(), e[("sa", "size")].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(e), (n, len(e)))
    diff = (sb[idx].sum(1) - sa[idx].sum(1)) / k[idx].sum(1)
    return {"compare": f"{b} minus {a}", "events": len(e), "brier_diff": (sb.sum() - sa.sum()) / k.sum(),
            "ci_low": np.percentile(diff, 2.5), "ci_high": np.percentile(diff, 97.5),
            "share_of_resamples_b_better": (diff < 0).mean()}


def main():
    b = pd.read_csv(PROCESSED / "backtest_contracts.csv")
    rows = []
    o = b[b.weekend_kind == "opening"].copy()
    o["p_stack"] = rolling_stack(o, ["p_market_norm", "p_opening_model"])
    o["p_recal"] = rolling_stack(o, ["p_market_norm"])
    for a, c in [("p_market", "p_market_norm"), ("p_market", "p_stack"),
                 ("p_market_norm", "p_stack"), ("p_recal", "p_stack")]:
        rows.append({"set": "opening", **paired(o, a, c)})
    l = b[b.weekend_kind != "opening"].copy()
    l["p_stack"] = rolling_stack(l, ["p_market_norm", "p_drop_model"])
    for a, c in [("p_market", "p_market_norm"), ("p_market_norm", "p_stack"),
                 ("p_drop_team_regression", "p_drop_model"), ("p_drop_team_average", "p_drop_model")]:
        rows.append({"set": "later weekends", **paired(l, a, c)})
    out = pd.DataFrame(rows)
    out.to_csv(PROCESSED / "backtest_significance.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
