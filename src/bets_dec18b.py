"""From probabilities to bets for the two Dec 18-20 openings, version b
(copy of bets_dec18.py, adapted to the preview-adjusted scenarios).

1. Model probability per bracket = MODEL_MIX of the scenarios in
   bets/dec18b/fm_brackets.csv: (c) Deadline 0.7, (a) preview-adjusted comps 0.2,
   (b) franchise only 0.1.
2. q = w * model + (1 - w) * market (mid prices normalized to sum 1), w = 0.25:
   src/validate_friday.py showed the market beat the Friday method on openings.
3. Every bracket is a candidate on both sides: YES at the YES ask, NO at the NO ask.
4. Stake = quarter Kelly on the $1,000 bankroll, capped at $200, only if
   q - price >= MIN_EDGE.
5. One bet per event: highest expected P&L (s * q / p - s), or no bet.
Sensitivity: the best bet's stake with w = 0.25 vs 0.5 and with scenario (c)
sd 0.03 / 0.04 / 0.06 (log10).
Usage : python src/bets_dec18b.py   (after fetch_dec18b.py and friday_multiplier_dec18b.py)
Output: bets/dec18b/bets_table.csv, bets_candidates.csv, bets_chosen.csv, bets_sensitivity.csv
"""
import glob

import pandas as pd

from common import ROOT

OUT = ROOT / "bets" / "dec18b"
BANKROLL, CAP, KELLY, MIN_EDGE = 1000.0, 200.0, 0.25, 0.02
EVENTS = ["avengers_opening", "dune_opening"]
W_MODEL = 0.25   # best Brier of w in {0, .25, .5, .75, 1} in src/deadline_vs_market.py (step 2.5)
MODEL_MIX = {"c": 0.7, "a": 0.2, "b": 0.1}


def table(lad, fm, ev, w=W_MODEL, c_col="c"):
    L = lad[lad.event == ev].copy()
    L["mid"] = (L.book_bid.fillna(0) + L.book_ask.fillna(L.book_bid)) / 2
    L["market"] = L.mid / L.mid.sum()
    M = fm[fm.event == ev].set_index("bracket")
    mix = {(c_col if k == "c" else k): v for k, v in MODEL_MIX.items()}
    for k in ["a", "b", c_col]:
        L[k] = L.bracket.map(M[k])
    L["model"] = sum(v * L[k] for k, v in mix.items())
    L["q"] = w * L.model + (1 - w) * L.market
    return L


def candidates(L, ev):
    rows = []
    for r in L.itertuples():
        for side, price, q in [("YES", r.book_ask, r.q), ("NO", r.no_ask, 1 - r.q)]:
            if pd.isna(price) or price <= 0 or price >= 1:
                continue
            kelly = max(0.0, (q - price) / (1 - price))
            stake = min(round(KELLY * kelly * BANKROLL), CAP) if q - price >= MIN_EDGE else 0
            rows.append({"event": ev, "bracket": r.bracket, "side": side, "price": price,
                         "market_yes": round(r.market, 4), "model_yes": round(r.model, 4),
                         "q": round(q, 4), "edge": round(q - price, 4), "full_kelly": round(kelly, 4),
                         "stake": stake, "expected_pnl": round(stake * q / price - stake, 2),
                         "expected_brier": round(q * (1 - q), 4), "quoted_utc": r.quoted_utc})
    return pd.DataFrame(rows)


def main():
    lpath = sorted(glob.glob(str(OUT / "pm_ladders_*.csv")))[-1]
    lad = pd.read_csv(lpath)
    fm = pd.read_csv(OUT / "fm_brackets.csv")
    print(f"prices from {lpath}; W_MODEL {W_MODEL}; MODEL_MIX {MODEL_MIX}\n")
    tabs, cands, chosen, sens = [], [], [], []
    for ev in EVENTS:
        L = table(lad, fm, ev)
        T = L[["bracket", "mid", "book_ask", "no_ask", "a", "b", "c", "model", "q"]].rename(
            columns={"mid": "market_mid", "book_ask": "yes_ask"})
        print(f"=== {ev}")
        print(T.round(3).to_string(index=False))
        tabs.append(T.assign(event=ev))
        C = candidates(L, ev)
        cands.append(C)
        best = C[C.stake > 0].sort_values("expected_pnl", ascending=False).head(1)
        if best.empty:
            print("  BEST BET: no bet (nothing clears MIN_EDGE)\n")
            top = C.sort_values("edge", ascending=False).head(1)
            print(f"  (largest edge: {top.side.iloc[0]} {top.bracket.iloc[0]} at {top.price.iloc[0]}, "
                  f"edge {top.edge.iloc[0]:+.4f})\n")
            key = (top.bracket.iloc[0], top.side.iloc[0])
        else:
            b = best.iloc[0]
            print(f"  BEST BET: {b.side} on {b.bracket} at {b.price:.3f}, q {b.q:.3f}, edge {b.edge:+.3f}, "
                  f"stake ${b.stake:.0f}, expected P&L ${b.expected_pnl:+.2f}\n")
            chosen.append(best)
            key = (b.bracket, b.side)
        # sensitivity of that bet's stake
        for w in [0.25, 0.5]:
            for c_col in ["c", "c_sd0.03", "c_sd0.04", "c_sd0.06"]:
                S = candidates(table(lad, fm, ev, w=w, c_col=c_col), ev)
                s = S[(S.bracket == key[0]) & (S.side == key[1])].iloc[0]
                sens.append({"event": ev, "bet": f"{key[1]} {key[0]}", "w_model": w,
                             "scenario_c": "step-1 sd" if c_col == "c" else c_col.replace("c_", ""),
                             "price": s.price, "q": s.q, "edge": s.edge, "stake": s.stake,
                             "expected_pnl": s.expected_pnl})
    pd.concat(tabs).to_csv(OUT / "bets_table.csv", index=False)
    pd.concat(cands).to_csv(OUT / "bets_candidates.csv", index=False)
    (pd.concat(chosen) if chosen else pd.DataFrame()).to_csv(OUT / "bets_chosen.csv", index=False)
    S = pd.DataFrame(sens)
    S.to_csv(OUT / "bets_sensitivity.csv", index=False)
    print("=== sensitivity of each event's best bet: stake (expected P&L)")
    S["cell"] = S.stake.map("${:.0f}".format) + " (" + S.expected_pnl.map("{:+.2f}".format) + ")"
    print(S.pivot_table(index=["event", "bet", "w_model"], columns="scenario_c", values="cell",
                        aggfunc="first").to_string())


if __name__ == "__main__":
    main()
