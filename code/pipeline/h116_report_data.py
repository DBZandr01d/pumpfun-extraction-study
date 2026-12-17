"""H116: December decode (S3), H115 lookups (S1), census rows (S2), C1 and the per-wallet table (PREREG_H116 §2-§4).

  python h116_report_data.py      -> docs/research/bot_study/results/h116_results.json, h116_wallets.csv
"""
from __future__ import annotations

import glob
import json
import pathlib

import numpy as np
import pandas as pd

from h116_wallets import NAMED

OUT = pathlib.Path("./raw/bot_study")
H115 = pathlib.Path("./raw/bot_extraction")
RES = pathlib.Path("./docs/research/bot_study/results")
CLAIM_RATE = 1340 / 16
TRANSFER_MIN = 0.1
# D1: failed share of the newest 1,000 signatures (public RPC, read 2026-12-17 ~02:00 UTC); the full count was too slow
FAIL_SHARE = {"ssssswdk": 0.30, "STorreSu": 0.48, "74mskj9W": 0.18, "EJX629cp": 0.16, "nnnPeUdK": 0.27, "8sdJqFe7": 0.16, "MriyaNN8": 0.51,
              "omegoMAe": 0.38, "jmemehQb": 0.03, "nnnahsyR": 0.06, "sssssDdM": 0.45, "BUkpShoE": 0.40, "77wS9zZH": 0.02, "5LDGsDnH": 0.08,
              "7TFFwVMW": 0.13, "9jyJ52Cy": 0.04, "9pQQc1xy": 0.08}  # SOL; smaller SOL-only transactions are account housekeeping, reported apart


def december(addr: str, failed: dict) -> dict:
    fs = sorted(glob.glob(str(OUT / "dec" / f"{addr}_*.parquet")))
    if not fs:
        return {"txs": 0}
    X = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True).drop_duplicates("sig")
    X["d"] = (X["sol"] + X["wsol"]) / 1e9
    X["day"] = pd.to_datetime(X["t"], unit="s").dt.strftime("%m-%d")
    # a trade changes a non-SOL token balance or touches a DEX program (atomic round trips leave no token change)
    trade = (X["n_tok"] > 0) | (X["progs"].fillna("") != "")
    small = ~trade & (X["d"].abs() < TRANSFER_MIN)
    transfer = ~trade & ~small
    T = X[trade]
    # closed positions: mints whose token net over the window is ~0 (bought and sold inside it)
    rows = []
    for tok, d in zip(T["tok"], T["d"]):
        for m, q in json.loads(tok).items():
            rows.append((m, q))
    tk = pd.DataFrame(rows, columns=["mint", "q"]) if rows else pd.DataFrame(columns=["mint", "q"])
    net_tok = tk.groupby("mint")["q"].agg(["sum", lambda s: s.clip(lower=0).sum()])
    net_tok.columns = ["net", "bought"]
    closed = set(net_tok.index[(net_tok["net"].abs() <= 0.01 * net_tok["bought"].replace(0, np.nan)).fillna(False)])
    single = T[T["n_tok"] == 1].copy()
    single["mint"] = [next(iter(json.loads(t))) for t in single["tok"]]
    closed_pnl = float(single.loc[single["mint"].isin(closed), "d"].sum())
    by_day = T.groupby("day")["d"].sum().round(3).to_dict()
    venues = T["progs"].fillna("").str.split(",").explode().replace("", "none").value_counts(normalize=True).round(3).head(5).to_dict()
    landed_fee_med = float(X.loc[X["signer"], "fee"].median() / 1e9) if X["signer"].any() else 0.0
    fc = failed.get(addr, {})
    sh = FAIL_SHARE.get(addr[:8], 0.0)
    n_failed = fc["failed"] if fc else len(X) * sh / (1 - sh)
    failed_fee = n_failed * landed_fee_med
    pnl = float(T["d"].sum())
    top10 = float(T["d"].nlargest(10).sum())
    return {"txs": int(len(X)), "trades": int(trade.sum()), "mints": int(len(net_tok)), "pnl_3d": pnl, "pnl_per_day": pnl / 3, "by_day": by_day,
            "closed_positions_pnl_3d": closed_pnl, "closed_mints": len(closed), "transfers_in": float(X.loc[transfer & (X["d"] > 0), "d"].sum()),
            "transfers_out": float(X.loc[transfer & (X["d"] < 0), "d"].sum()), "n_transfers": int(transfer.sum()), "housekeeping_sol": float(X.loc[small, "d"].sum()),
            "signer_share": float(X["signer"].mean()), "atomic_trades": int(((X["n_tok"] == 0) & trade).sum()), "atomic_pnl_3d": float(X.loc[(X["n_tok"] == 0) & trade, "d"].sum()), "venues": venues, "failed_sigs": fc.get("failed"), "failed_est": n_failed, "fail_share_sample": sh, "landed_fee_med": landed_fee_med, "landed_sigs_rpc": fc.get("landed"),
            "failed_fee_est_3d": failed_fee, "pnl_after_failed_per_day": (pnl - (failed_fee or 0)) / 3,
            "c1_consistent": bool(pnl / 3 >= 0.5 * CLAIM_RATE), "top10_tx_share": top10 / pnl if pnl > 0 else None,
            "pnl_excl_top10_per_day": (pnl - top10) / 3, "median_trade_sol": float(T["d"].median()), "dec15": by_day.get("12-15")}


def h115(addr: str, C: pd.DataFrame, F: pd.DataFrame, L: pd.DataFrame) -> dict:
    if addr not in C.index:
        return {"in_sample": False}
    cl = C.loc[addr, "cluster"]
    r = F.loc[cl]
    bots = F[F["is_bot"]].sort_values("s_net", ascending=False)
    rank = int(np.where(bots.index == cl)[0][0]) + 1 if cl in bots.index else None
    own = L[L["user"] == addr]
    return {"in_sample": True, "cluster": cl[:8] + "…", "cluster_wallets": int(r["wallets"]), "archetype": r["archetype"], "sampled_launches_cluster": int(r["launches"]),
            "sampled_launches_wallet": int(own["mint"].nunique()), "scaled_net_cluster": float(r["s_net"]), "scaled_net_wallet": float((own["net_joint"] * own["mint"].map(W_OF)).sum()),
            "rank_among_bot_clusters": rank, "bot_clusters": int(len(bots)), "dt_p50": float(r["dt_p50"]) if pd.notna(r["dt_p50"]) else None,
            "hold_p50": float(r["hold_p50"]) if pd.notna(r["hold_p50"]) else None}


W_OF: pd.Series = pd.Series(dtype=float)


def main() -> None:
    global W_OF
    RES.mkdir(parents=True, exist_ok=True)
    failed = json.loads((OUT / "failed_counts.json").read_text()) if (OUT / "failed_counts.json").exists() else {}
    C = pd.read_parquet(H115 / "clusters.parquet").drop_duplicates("user").set_index("user")
    F = pd.read_parquet(H115 / "cluster_table.parquet")
    M = pd.read_parquet(H115 / "mints.parquet").set_index("mint")
    W_OF = M["w"]
    addrs = [a for _, a in NAMED]
    L = pd.read_parquet(H115 / "ledger.parquet", columns=["mint", "user", "net_joint"])
    L = L[L["user"].isin(addrs)]
    cen = json.loads((RES / "h116_census.json").read_text())
    out, rows = {}, []
    for tag, a in NAMED:
        d = {"group": tag, "s1_h115": h115(a, C, F, L), "s2_census": cen["named"].get(a, {"absent": True}), "s3_december": december(a, failed)}
        out[a] = d
        s1, s2, s3 = d["s1_h115"], d["s2_census"], d["s3_december"]
        rows.append({"wallet": a[:8] + "…", "group": tag,
                     "h115_archetype": s1.get("archetype"), "h115_launches": s1.get("sampled_launches_wallet"), "h115_scaled_net_wallet": s1.get("scaled_net_wallet"),
                     "h115_cluster_wallets": s1.get("cluster_wallets"), "h115_cluster_net": s1.get("scaled_net_cluster"), "h115_bot_rank": s1.get("rank_among_bot_clusters"),
                     "census_archetype": s2.get("archetype"), "census_positions": s2.get("positions"), "census_net_per_30d": s2.get("net_per_30d"), "census_rank": s2.get("rank_net"),
                     "census_dt_p50": s2.get("dt_p50"), "census_hold_p50": s2.get("hold_p50"), "census_clip": s2.get("clip_p50"), "census_win": s2.get("win_rate"),
                     "dec_txs": s3.get("txs"), "dec_pnl_per_day": s3.get("pnl_per_day"), "dec_after_failed_per_day": s3.get("pnl_after_failed_per_day"),
                     "dec_closed_pnl_3d": s3.get("closed_positions_pnl_3d"), "dec15": s3.get("dec15"), "dec_transfers_out": s3.get("transfers_out"),
                     "dec_failed_sigs": s3.get("failed_sigs"), "dec_venues": json.dumps(s3.get("venues")), "c1": s3.get("c1_consistent") if tag in ("P", "P+O", "R") else None})
    T = pd.DataFrame(rows)
    T.to_csv(RES / "h116_wallets.csv", index=False)
    meter = json.loads((OUT / "meter.json").read_text())
    res = {"wallets": out, "c1": {"claim_rate_sol_per_day": CLAIM_RATE, "threshold": 0.5 * CLAIM_RATE,
                                   "consistent": [r["wallet"] for r in rows if r["c1"]]}, "c2": cen["c2"], "helius_credits": meter["credits"]}
    (RES / "h116_results.json").write_text(json.dumps(res, indent=1, default=float))
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(T.drop(columns=["dec_venues"]).round(1).to_string())


if __name__ == "__main__":
    main()
