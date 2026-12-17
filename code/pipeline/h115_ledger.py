"""H115 step 2: one ledger row per (sampled launch, wallet), PREREG_H115 §3 + A1.

  python h115_ledger.py

Reads ./raw/bot_extraction/{rows.parquet, baseline.parquet, frame.json}. Writes ledger.parquet (per pair),
mints.parquet (per launch: month, weight, creator, guard flags, end state), failed.parquet (per wallet, failed-tx fees on the
status-any launches), agent.json (mayhem agent totals) and ledger_summary.json (checks only).

Accounting (lamports -> SOL at the end):
  SOL in = quote + fee_paid on buys; SOL out = quote - fee_paid on sells (fee_paid = protocol + creator fee).
  Priority and a 5,000-lamport base fee are charged once per (wallet, slot, tx_index).
  Tips (A1): curve sell, signer = user: tip - 0.30 % x quote (>= 0); PumpSwap rows: the column; curve buys and curve sells
  with signer != user: modelled = the wallet's median cleaned curve-sell tip (>= 3 such sells), else tips.json month p50.
  Upper-cost bound: the raw column on every row.
  Pool-jump guard: pool rows from the first one priced > 10x the previous pool row, or a first pool row > 3x the last curve
  price, are dropped (guarded = primary; raw kept).
  End of window: residual tokens liquidated alone against the last state (constant product, less the last fee rate).
"""
from __future__ import annotations

import json
import pathlib
import time

import numpy as np
import pandas as pd

D = pathlib.Path("./raw")
OUT = D / "bot_extraction"
KINDS = ("trade", "post_complete", "amm_buy", "amm_sell")
AGENT = "BwWK17cbHxwWBKZkUYvzxLcNQ1YVyaFezduWbtm2de6s"
BASE_FEE = 5000.0
CREATOR_BPS = 30.0


def month_tip_p50() -> dict:
    d = json.loads((D / "pumpfun" / "tips.json").read_text())
    return {(p["month"], bool(p["early"])): float(p["tip_p50"]) for p in d["percentiles"]}


def guard_flags(T: pd.DataFrame) -> pd.Series:
    """True for pool rows at or after the first fake jump of their launch (rows sorted by launch and chain order)."""
    price = np.where(T["b_res"] > 0, T["q_res"] / T["b_res"].where(T["b_res"] > 0), np.nan)
    T = T.assign(price=price)
    curve_last = T[T["venue"] == 0].groupby("mint")["price"].last()
    pool = T[T["venue"] == 1]
    prev = pool.groupby("mint")["price"].shift(1)
    first = prev.isna()
    cl = pool["mint"].map(curve_last)
    jump = (pool["price"] > 10 * prev) | (first & (pool["price"] > 3 * cl))
    bad = jump.astype(int).groupby(pool["mint"]).cummax().astype(bool)
    return bad.reindex(T.index, fill_value=False)


def end_state(T: pd.DataFrame) -> pd.DataFrame:
    last = T.groupby("mint").tail(1).set_index("mint")
    return pd.DataFrame({"q": last["q_res"], "b": last["b_res"], "fee": last["fee_bps"].fillna(125.0), "venue_end": last["venue"]})


def liquidate(tok: pd.Series, mint: pd.Series, S: pd.DataFrame) -> np.ndarray:
    q = mint.map(S["q"]).to_numpy(float); b = mint.map(S["b"]).to_numpy(float); f = mint.map(S["fee"]).to_numpy(float)
    t = tok.to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where((t > 0) & (b > 0), q * t / (b + t), 0.0) * (1 - f / 1e4)
    return np.nan_to_num(out)


def main() -> None:
    t0 = time.time()
    B = pd.read_parquet(OUT / "baseline.parquet")
    frame = json.loads((OUT / "frame.json").read_text())
    rec = pd.read_parquet(D / "pumpfun" / "records.parquet", columns=["mint", "slot", "creator"]).set_index("mint")
    tipp = month_tip_p50()
    R = pd.read_parquet(OUT / "rows.parquet")
    R = R.sort_values(["mint", "slot", "tx_index", "seq"], kind="stable").reset_index(drop=True)
    print("rows", len(R), f"{time.time() - t0:.0f}s", flush=True)
    # failed transactions (status-any launches): fees paid by the signer (base + priority), tips not paid
    F = R[~R["ok"].astype(bool)].copy()
    F["fee"] = (pd.to_numeric(F["priority"], errors="coerce").fillna(0) + BASE_FEE) / 1e9
    F = F.drop_duplicates(["signer", "slot", "tx_index"])
    Fw = F.groupby("signer").agg(failed_tx=("fee", "size"), failed_fee=("fee", "sum"), failed_launches=("mint", "nunique")).reset_index()
    Fw.to_parquet(OUT / "failed.parquet", index=False)
    T = R[R["ok"].astype(bool) & R["kind"].isin(KINDS) & R["side"].isin([1, -1])].copy()
    del R
    for c in ("quote", "base", "q_res", "b_res", "fee_paid", "priority", "tip", "fee_bps"):
        T[c] = pd.to_numeric(T[c], errors="coerce").astype("float64")
    T[["quote", "base", "fee_paid", "priority", "tip"]] = T[["quote", "base", "fee_paid", "priority", "tip"]].fillna(0.0)
    # mayhem agent apart
    A = T[T["user"] == AGENT]
    agent = {"rows": int(len(A)), "launches": int(A["mint"].nunique()), "sol_in": float((A.loc[A["side"] == 1, "quote"] + A.loc[A["side"] == 1, "fee_paid"]).sum() / 1e9),
             "sol_out": float((A.loc[A["side"] == -1, "quote"] - A.loc[A["side"] == -1, "fee_paid"]).sum() / 1e9)}
    T = T[T["user"] != AGENT].reset_index(drop=True)
    T["bad"] = guard_flags(T)
    S_raw = end_state(T)
    S_g = end_state(T[~T["bad"]])
    # per-row money
    buy = T["side"] == 1
    T["sol_in"] = np.where(buy, T["quote"] + T["fee_paid"], 0.0)
    T["sol_out"] = np.where(~buy, T["quote"] - T["fee_paid"], 0.0)
    T["tok_in"] = np.where(buy, T["base"], 0.0); T["tok_out"] = np.where(~buy, T["base"], 0.0)
    first_tx = ~T.duplicated(["user", "slot", "tx_index"])
    T["prio"] = np.where(first_tx, T["priority"], 0.0); T["basefee"] = np.where(first_tx, BASE_FEE, 0.0)
    curve = T["venue"] == 0
    clean_sell = curve & ~buy & (T["signer"] == T["user"])
    T["tip_clean"] = np.where(clean_sell, (T["tip"] - CREATOR_BPS / 1e4 * T["quote"]).clip(lower=0), np.nan)
    T.loc[~curve, "tip_clean"] = T.loc[~curve, "tip"]
    # modelled tip for curve buys and signer != user curve sells
    ws = T[clean_sell].groupby("user")["tip_clean"].agg(["median", "size"])
    wmed = ws.loc[ws["size"] >= 3, "median"]
    month = pd.to_datetime(T["block_time"], unit="s").dt.strftime("%Y-%m")
    cslot = T["mint"].map(rec["slot"]).fillna(T.groupby("mint")["slot"].transform("min"))
    ctime = T.groupby("mint")["block_time"].transform("min")
    early = (T["block_time"] - ctime) <= 2
    fallback = np.array([tipp.get((m, bool(e)), tipp.get((m, False), 0.0)) for m, e in zip(month, early)])
    model = T["user"].map(wmed).to_numpy()
    T["tip_model_src"] = np.where(T["tip_clean"].isna(), np.where(np.isnan(model), "month_p50", "wallet_sell_median"), "column")
    T["tip_clean"] = T["tip_clean"].fillna(pd.Series(np.where(np.isnan(model), fallback, model), index=T.index))
    T["tip_raw"] = T["tip"]
    # context per row
    T["create_slot"] = cslot.astype("int64")
    T["rank_in_slot"] = T.groupby(["mint", "slot"]).cumcount()
    T["amm"] = (T["venue"] == 1).astype(int)
    T["ne_signer"] = (T["signer"] != T["user"]).astype(int)
    print("rows ready", len(T), "guard-flagged pool rows", int(T["bad"].sum()), f"{time.time() - t0:.0f}s", flush=True)
    print("tip source shares", T["tip_model_src"].value_counts(normalize=True).round(3).to_dict(), flush=True)

    def aggregate(X: pd.DataFrame, S: pd.DataFrame, tag: str) -> pd.DataFrame:
        g = X.groupby(["mint", "user"], sort=False)
        L = pd.DataFrame({"sol_in": g["sol_in"].sum(), "sol_out": g["sol_out"].sum(), "fee_paid": g["fee_paid"].sum(), "prio": g["prio"].sum(), "basefee": g["basefee"].sum(),
                          "tip_clean": g["tip_clean"].sum(), "tip_raw": g["tip_raw"].sum(), "tok_in": g["tok_in"].sum(), "tok_out": g["tok_out"].sum()})
        L = L.reset_index()
        L["resid"] = (L["tok_in"] - L["tok_out"]).clip(lower=0)
        L["liq"] = liquidate(L["resid"], L["mint"], S)
        # joint: each launch's residual tokens sold together, proceeds shared pro rata (deviation D1, reported beside §3)
        tot = (L["tok_in"] - L["tok_out"]).groupby(L["mint"]).sum().clip(lower=0)  # D2: tokens still held = net bought (transfers cancel)
        joint = pd.Series(liquidate(tot, pd.Series(tot.index, index=tot.index), S), index=tot.index)
        alone = L.groupby("mint")["liq"].sum()
        L["liq_joint"] = L["liq"] * L["mint"].map((joint / alone.replace(0, np.nan)).fillna(0.0)).to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            px = (L["mint"].map(S["q"]) / L["mint"].map(S["b"])).to_numpy(float)
        L["mark"] = np.nan_to_num(L["resid"].to_numpy() * px * (1 - L["mint"].map(S["fee"]).to_numpy(float) / 1e4))
        realized = L["sol_out"] - L["sol_in"] - L["prio"] - L["basefee"] - L["tip_clean"]
        out = pd.DataFrame({"mint": L["mint"], "user": L["user"]})
        out[f"realized{tag}"] = realized / 1e9
        out[f"net{tag}"] = (realized + L["liq"]) / 1e9
        out[f"net_joint{tag}"] = (realized + L["liq_joint"]) / 1e9
        out[f"net_mark{tag}"] = (realized + L["mark"]) / 1e9
        out[f"net_rawtip{tag}"] = (L["sol_out"] - L["sol_in"] - L["prio"] - L["basefee"] - L["tip_raw"] + L["liq"]) / 1e9
        if tag == "":
            for c in ("sol_in", "sol_out", "fee_paid", "prio", "basefee", "tip_clean", "tip_raw", "liq", "liq_joint", "mark"):
                out[c] = L[c] / 1e9
            out["tok_in"] = L["tok_in"]; out["tok_out"] = L["tok_out"]; out["resid"] = L["resid"]
        return out

    Lg = aggregate(T[~T["bad"]], S_g, "")
    Lr = aggregate(T, S_raw, "_raw")
    # footprint fields from all landed rows (guard does not change entries)
    g = T.groupby(["mint", "user"], sort=False)
    buys = T[buy]; sells = T[~buy]
    fb = buys.groupby(["mint", "user"], sort=False).agg(first_buy_slot=("slot", "first"), first_buy_rank=("rank_in_slot", "first"), first_buy_quote=("quote", "first"),
                                                       first_buy_prio=("priority", "first"), first_buy_time=("block_time", "first"), n_buys=("quote", "size"), max_quote=("quote", "max"))
    fs = sells.groupby(["mint", "user"], sort=False).agg(first_sell_slot=("slot", "first"), last_sell_slot=("slot", "last"), n_sells=("quote", "size"))
    ctx = pd.DataFrame({"n_amm": g["amm"].sum(), "n_ne_signer": g["ne_signer"].sum(), "create_slot": g["create_slot"].first(), "last_slot": g["slot"].max()}).join(fb).join(fs)
    ctx = ctx.reset_index()
    L = Lg.merge(Lr, on=["mint", "user"], how="outer").merge(ctx, on=["mint", "user"], how="left")
    for c in L.columns:
        if c.startswith(("realized", "net", "sol_", "fee_paid", "prio", "basefee", "tip_", "liq", "mark")):
            L[c] = L[c].fillna(0.0)
    L["n_buys"] = L["n_buys"].fillna(0).astype(int); L["n_sells"] = L["n_sells"].fillna(0).astype(int)
    L["first_buy_quote"] = L["first_buy_quote"] / 1e9; L["max_quote"] = L["max_quote"] / 1e9
    L["dt_slots"] = L["first_buy_slot"] - L["create_slot"]
    L["in_create_slot"] = L["dt_slots"] == 0
    L["hold_slots"] = L["first_sell_slot"] - L["first_buy_slot"]
    L["roundtrip_1slot"] = (L["tok_out"] >= 0.99 * L["tok_in"]) & (L["tok_in"] > 0) & ((L["last_sell_slot"] - L["first_buy_slot"]) <= 1)
    L["unbought_tok"] = (L["tok_out"] - L["tok_in"]).clip(lower=0)
    L["is_creator"] = L["user"] == L["mint"].map(rec["creator"])
    # reentries: buys after the first sell
    bs = buys[["mint", "user", "slot"]].merge(fs[["first_sell_slot"]].reset_index(), on=["mint", "user"], how="left")
    re = bs[bs["slot"] > bs["first_sell_slot"]].groupby(["mint", "user"]).size().rename("n_reentries").reset_index()
    L = L.merge(re, on=["mint", "user"], how="left"); L["n_reentries"] = L["n_reentries"].fillna(0).astype(int)
    L.to_parquet(OUT / "ledger.parquet", index=False)
    # launches
    M = B[B["has_tape"]].set_index("mint")[["block_time", "month", "creator", "status"]].copy()
    n_m = M.groupby("month").size(); N_m = pd.Series(frame["frame_by_month"])
    M["w"] = M["month"].map(N_m / n_m)
    M["create_slot"] = M.index.map(rec["slot"])
    M["has_rows"] = M.index.isin(set(T["mint"]))
    M["pool_rows"] = T[T["venue"] == 1].groupby("mint").size().reindex(M.index).fillna(0).astype(int)
    M["guard_flagged"] = T[T["bad"]].groupby("mint").size().reindex(M.index).fillna(0).astype(int)
    M["completed"] = M["pool_rows"] > 0
    M["day"] = pd.to_datetime(M["block_time"], unit="s").dt.strftime("%Y-%m-%d")
    M.reset_index().to_parquet(OUT / "mints.parquet", index=False)
    (OUT / "agent.json").write_text(json.dumps(agent, indent=1))
    summ = {"pairs": int(len(L)), "wallets": int(L["user"].nunique()), "launches_with_tape": int(len(M)), "launches_with_rows": int(M["has_rows"].sum()),
            "launches_with_pool_rows": int((M["pool_rows"] > 0).sum()), "launches_guard_flagged": int((M["guard_flagged"] > 0).sum()), "weights": (N_m / n_m).round(2).to_dict(),
            "failed_rows_signers": int(len(Fw)), "seconds": round(time.time() - t0)}
    (OUT / "ledger_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
