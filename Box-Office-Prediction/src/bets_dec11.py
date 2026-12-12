"""Stage 5: from probabilities to bets for the Dec 11-13 events.

Steps
1. Model probability per bracket = a fixed mix of the Friday-multiplier
   scenarios in data/dec11/fm_brackets.csv (weights below, chosen before
   looking at prices).
2. Our probability q = w * model + (1 - w) * market (mid prices normalized to
   sum 1). w comes from the Stage 3 backtest (src/validate_friday.py):
     openings       w = 0.25  the market beat both the model and the 50/50
                              average; the Angel-specific evidence and the
                              Stage 4 cross-checks earn the model a small say
     later weekends w = 0.50  the 50/50 average tied the market
3. Every bracket is a candidate on both sides: YES at the YES ask, NO at the
   NO ask (the price we would actually pay).
4. Stake = quarter Kelly on the $1,000 bankroll, capped at $200 (20% rule),
   only if q exceeds the price by at least MIN_EDGE. Quarter Kelly because q
   is uncertain and the backtest says our edge is small.
5. One bet per event (course rule): the candidate with the highest expected
   P&L. Expected P&L = s * q / p - s.
Usage : python src/bets_dec11.py      (run src/fetch_dec11.py and
        src/friday_multiplier.py first, right before betting)
Output: data/dec11/bets_candidates.csv, bets_sensitivity.csv, bets_chosen.csv
"""
import glob

import pandas as pd

from common import ROOT

OUT = ROOT / "data" / "dec11"
BANKROLL, CAP, KELLY, MIN_EDGE = 1000.0, 200.0, 0.25, 0.02
W_MODEL = {"zero_ad_opening": 0.25, "hg_weekend_4": 0.50}
MODEL_MIX = {   # ASSUMED weights of the Stage 2 scenarios (see friday_multiplier.py)
    "zero_ad_opening": {"Angel | Deadline $5.0M": .35, "Angel | Angel $5.5M": .35,
                        "Angel, early access excluded | Deadline $5.0M": .15,
                        "Angel, early access excluded | Angel $5.5M": .15},
    "hg_weekend_4": {"Deadline ~$3.5M": .75, "comps' w4 multiplier only | Deadline ~$3.5M": .25},
}


def main():
    lpath = sorted(glob.glob(str(OUT / "pm_ladders_*.csv")))[-1]
    lad = pd.read_csv(lpath)
    fm = pd.read_csv(OUT / "fm_brackets.csv")
    rows = []
    for ev, mix in MODEL_MIX.items():
        L = lad[lad.event == ev].copy()
        L["mid"] = (L.book_bid.fillna(0) + L.book_ask.fillna(L.book_bid)) / 2
        L["market"] = L.mid / L.mid.sum()
        M = fm[fm.event == ev].set_index("bracket")
        L["model"] = sum(w * L.bracket.map(M[col]) for col, w in mix.items())
        w = W_MODEL[ev]
        L["q_yes"] = w * L.model + (1 - w) * L.market
        for r in L.itertuples():
            for side, price, q in [("YES", r.book_ask, r.q_yes), ("NO", r.no_ask, 1 - r.q_yes)]:
                if pd.isna(price) or price <= 0 or price >= 1:
                    continue
                kelly = max(0.0, (q - price) / (1 - price))
                stake = min(round(KELLY * kelly * BANKROLL), CAP) if q - price >= MIN_EDGE else 0
                rows.append({"event": ev, "bracket": r.bracket, "side": side, "price": price,
                             "market_yes": round(r.market, 3), "model_yes": round(r.model, 3),
                             "q": round(q, 3), "edge": round(q - price, 3),
                             "return_per_$1": round(q / price - 1, 3), "full_kelly": round(kelly, 3),
                             "stake": stake, "expected_pnl": round(stake * q / price - stake, 2),
                             # expected Brier if q is honest: q(1-q). A skipped bet scores 0.25.
                             "expected_brier": round(q * (1 - q), 3),
                             "quoted_utc": r.quoted_utc})
    C = pd.DataFrame(rows)
    C.to_csv(OUT / "bets_candidates.csv", index=False)
    print(f"prices from {lpath}\n")
    for ev, g in C.groupby("event", sort=False):
        print(f"=== {ev} (w_model = {W_MODEL[ev]})")
        print(g.sort_values("expected_pnl", ascending=False).head(6).drop(columns=["event", "quoted_utc"])
              .to_string(index=False), "\n")
    # sensitivity: q of the main candidates for other model weights
    sens = []
    for ev, mix in MODEL_MIX.items():
        L = lad[lad.event == ev].copy()
        L["mid"] = (L.book_bid.fillna(0) + L.book_ask.fillna(L.book_bid)) / 2
        L["market"] = L.mid / L.mid.sum()
        M = fm[fm.event == ev].set_index("bracket")
        L["model"] = sum(w * L.bracket.map(M[col]) for col, w in mix.items())
        for w in [0.0, 0.25, 0.5, 0.75]:
            for r in L.itertuples():
                q = w * r.model + (1 - w) * r.market
                sens.append({"event": ev, "w_model": w, "bracket": r.bracket,
                             "edge_YES": round(q - r.book_ask, 3) if pd.notna(r.book_ask) else None,
                             "edge_NO": round((1 - q) - r.no_ask, 3) if pd.notna(r.no_ask) else None})
    S = pd.DataFrame(sens)
    S.to_csv(OUT / "bets_sensitivity.csv", index=False)
    print("=== edge after paying the ask, by model weight w (positive = worth buying)")
    print(S.pivot_table(index=["event", "bracket"], columns="w_model", values=["edge_YES", "edge_NO"])
          .round(3).to_string(), "\n")
    best = C[C.stake > 0].sort_values("expected_pnl", ascending=False).groupby("event").head(1)
    best.to_csv(OUT / "bets_chosen.csv", index=False)
    print("=== chosen (one per event; empty event = hold cash)")
    print(best.to_string(index=False))


if __name__ == "__main__":
    main()
