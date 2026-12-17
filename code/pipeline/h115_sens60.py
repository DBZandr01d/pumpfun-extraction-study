"""H115 §9 (b): what 17 -> 60 minutes adds, on the H41 60-minute tapes of placebo launches (creator-matched, not uniform:
indicative only).

  python h115_sens60.py

4,000 SOL-quoted placebo launches (lowest sha256("H115s60" + mint)) of store/store/launches.parquet; rows from
store/tapes (Create -> +17 min) and store/tapes60 (the extension to +60 min). The same accounting as h115_ledger
(guard, cleaned tips with the month p50 for modelled tips, liquidation at the window's last state) is run twice: on rows up
to +17 min and on all rows. Wallets are mapped to H115 archetypes through clusters.parquet; others are "not_in_sample".
Writes docs/research/bot_extraction/results/h115_sens60.json.
"""
from __future__ import annotations

import hashlib
import json
import pathlib

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from h115_ledger import AGENT, BASE_FEE, CREATOR_BPS, KINDS, end_state, guard_flags, liquidate, month_tip_p50

D = pathlib.Path("./raw")
OUT = D / "bot_extraction"
RES = pathlib.Path("./docs/research/bot_extraction/results")
COLS = ["mint", "slot", "tx_index", "seq", "block_time", "kind", "venue", "side", "ok", "signer", "user", "quote", "base", "q_res", "b_res", "fee_bps", "fee_paid", "priority", "tip"]


def ledger(T: pd.DataFrame, tipp: dict) -> pd.DataFrame:
    T = T.sort_values(["mint", "slot", "tx_index", "seq"], kind="stable").reset_index(drop=True)
    T["bad"] = guard_flags(T)
    T = T[~T["bad"]].reset_index(drop=True)
    S = end_state(T)
    buy = T["side"] == 1
    sol_in = np.where(buy, T["quote"] + T["fee_paid"], 0.0); sol_out = np.where(~buy, T["quote"] - T["fee_paid"], 0.0)
    first_tx = ~T.duplicated(["user", "slot", "tx_index"])
    cost = np.where(first_tx, T["priority"] + BASE_FEE, 0.0)
    curve = T["venue"] == 0
    clean = curve & ~buy & (T["signer"] == T["user"])
    month = pd.to_datetime(T["block_time"], unit="s").dt.strftime("%Y-%m")
    early = (T["block_time"] - T.groupby("mint")["block_time"].transform("min")) <= 2
    fb = np.array([tipp.get((m, bool(e)), tipp.get((m, False), 0.0)) for m, e in zip(month, early)])
    tip = np.where(~curve, T["tip"], np.where(clean, (T["tip"] - CREATOR_BPS / 1e4 * T["quote"]).clip(lower=0), fb))
    X = pd.DataFrame({"mint": T["mint"], "user": T["user"], "flow": sol_out - sol_in - cost - tip, "tok": np.where(buy, T["base"], -T["base"])})
    g = X.groupby(["mint", "user"], sort=False)[["flow", "tok"]].sum().reset_index()
    g["liq"] = liquidate(g["tok"].clip(lower=0), g["mint"], S)
    tot = g["tok"].groupby(g["mint"]).sum().clip(lower=0)  # D2
    joint = pd.Series(liquidate(tot, pd.Series(tot.index, index=tot.index), S), index=tot.index)
    fac = (joint / g.groupby("mint")["liq"].sum().replace(0, np.nan)).fillna(0.0)
    g["net"] = (g["flow"] + g["liq"] * g["mint"].map(fac)) / 1e9  # joint liquidation (D1), so totals add up
    return g[["mint", "user", "net"]]


def main() -> None:
    L = pd.read_parquet(D / "store" / "store" / "launches.parquet", columns=["mint", "group", "non_sol", "block_time"])
    P = L[(L["group"] == "placebo") & ~L["non_sol"].astype(bool)].drop_duplicates("mint")
    pick = sorted(P["mint"], key=lambda m: hashlib.sha256(("H115s60" + m).encode()).hexdigest())[:4000]
    vs = pa.array(sorted(pick))
    frames = []
    for store in ("tapes", "tapes60"):
        for p in sorted((D / "store" / store).glob("part*.parquet")):
            tb = pq.read_table(p, columns=COLS)
            tb = tb.filter(pc.is_in(tb["mint"], value_set=vs))
            if tb.num_rows:
                frames.append(tb.to_pandas())
    R = pd.concat(frames, ignore_index=True).drop_duplicates(["mint", "slot", "tx_index", "seq", "kind"])
    T = R[R["ok"].astype(bool) & R["kind"].isin(KINDS) & R["side"].isin([1, -1]) & (R["user"] != AGENT)].copy()
    for c in ("quote", "base", "q_res", "b_res", "fee_paid", "priority", "tip", "fee_bps"):
        T[c] = pd.to_numeric(T[c], errors="coerce").astype("float64")
    T[["quote", "base", "fee_paid", "priority", "tip"]] = T[["quote", "base", "fee_paid", "priority", "tip"]].fillna(0.0)
    t0 = T.groupby("mint")["block_time"].transform("min")
    ctime = T["mint"].map(P.set_index("mint")["block_time"]).fillna(t0)
    tipp = month_tip_p50()
    a17 = ledger(T[T["block_time"] <= ctime + 17 * 60].copy(), tipp)
    a60 = ledger(T.copy(), tipp)
    A = a17.merge(a60, on=["mint", "user"], how="outer", suffixes=("_17", "_60")).fillna({"net_17": 0.0, "net_60": 0.0})
    C = pd.read_parquet(OUT / "clusters.parquet")[["user", "archetype"]].drop_duplicates("user").set_index("user")["archetype"]
    A["archetype"] = A["user"].map(C).fillna("not_in_sample")
    tab = A.groupby("archetype")[["net_17", "net_60"]].sum()
    tab.loc["ALL"] = tab.sum()
    tab["ratio_60_over_17"] = tab["net_60"] / tab["net_17"]
    tab["added_17_60"] = tab["net_60"] - tab["net_17"]
    out = {"launches": len(pick), "launches_with_rows": int(T["mint"].nunique()), "rows": int(len(T)), "rows_after_17m": int((T["block_time"] > ctime + 17 * 60).sum()),
           "by_archetype_sol_on_sample": json.loads(tab.to_json(orient="index")), "note": "placebo launches are creator-matched to listed creators, not a uniform draw"}
    (RES / "h115_sens60.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
