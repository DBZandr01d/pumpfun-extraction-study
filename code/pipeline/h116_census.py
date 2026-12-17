"""H116 S2 + C2: exact curve P&L of every wallet in the H100 census (coins created 11-10 -> 17 and 11-22 -> 24), H115's archetype
rules at wallet level, the named wallets' rows and the "40,000 SOL a month" check (PREREG_H116 §2-§3).

  python h116_census.py

Per (coin, wallet): SOL in = sol × (1 + fee), SOL out = sol × (1 − fee), cost = priority + labelled tips + base fee (store's
`cost`); tokens left at the coin's last curve row are liquidated jointly per coin, pro rata (H115 D1).
Writes study-data/bot_study/census_wallets.parquet and docs/research/bot_study/results/h116_census.json.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "bot_extraction"))
from h116_wallets import NAMED  # noqa: E402

D = pathlib.Path("./raw/pump_copy_fast")
OUT = pathlib.Path("./raw/bot_study")
RES = pathlib.Path("./docs/research/bot_study/results")
BOTS = ("arb", "sniper", "copy_trader", "momentum_scalper")


def liq(t, q, b, f):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nan_to_num(np.where((t > 0) & (b > 0), q * t / (b + t), 0.0) * (1 - f))


def classify(r) -> str:
    if r["positions"] < 5:
        return "small"
    if (r["creator_share"] >= 0.05 or (r["create_slot_share"] >= 0.3 and r["bundle_partner"] >= 3)
            or (r["top_creator_share"] >= 0.5 and r["top_creator_n"] >= 5 and r["dt_p50"] <= 2) or r["unbought_share"] >= 0.2):
        return "creator_linked_bundler"
    if r["roundtrip_1slot_share"] >= 0.5:
        return "arb"
    if r["dt_p50"] <= 2:
        return "sniper"
    if r["positions"] >= 20 and r["leader_share"] >= 0.4 and r["dt_p50"] > 2:
        return "copy_trader"
    if 3 <= r["dt_p50"] <= 150 and r["hold_p50"] <= 300 and r["coins_per_day"] >= 20:
        return "momentum_scalper"
    return "other"


def main() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    segs = json.loads((D / "segments.json").read_text())
    days = sum((b - a) for a, b, _ in segs.values()) / 86400
    users = np.array(json.loads((D / "ids_user.json").read_text()))
    A = pd.read_parquet(D / "trades.parquet", columns=["mint", "slot", "t", "user", "side", "sol", "tokens", "vq", "vb", "fee_bps", "cost"])
    C = pd.read_parquet(D / "coins.parquet").set_index("mint")
    f = A["fee_bps"].to_numpy(np.float64) / 1e4
    buy = A["side"].to_numpy() == 1
    A["sin"] = np.where(buy, A["sol"] * (1 + f), 0.0) / 1e9
    A["sout"] = np.where(~buy, A["sol"] * (1 - f), 0.0) / 1e9
    A["cost"] = A["cost"] / 1e9
    A["tb"] = np.where(buy, A["tokens"], 0.0); A["ts"] = np.where(~buy, A["tokens"], 0.0)
    last = A.groupby("mint").tail(1).set_index("mint")
    g = A.groupby(["mint", "user"], sort=False)
    P = g.agg(sin=("sin", "sum"), sout=("sout", "sum"), cost=("cost", "sum"), tb=("tb", "sum"), ts=("ts", "sum"), first_slot=("slot", "first"),
              first_t=("t", "first"), last_slot=("slot", "last")).reset_index()
    fb = A[buy].groupby(["mint", "user"], sort=False).agg(fb_slot=("slot", "first"), fb_sol=("sol", "first")).reset_index()
    fs = A[~buy].groupby(["mint", "user"], sort=False).agg(fs_slot=("slot", "first"), ls_slot=("slot", "last")).reset_index()
    P = P.merge(fb, on=["mint", "user"], how="left").merge(fs, on=["mint", "user"], how="left")
    del A, g
    P["resid"] = (P["tb"] - P["ts"]).clip(lower=0)
    q = P["mint"].map(last["vq"]).to_numpy(float); b = P["mint"].map(last["vb"]).to_numpy(float); fe = P["mint"].map(last["fee_bps"]).to_numpy(float) / 1e4
    alone = liq(P["resid"].to_numpy(float), q, b, fe)
    tot = (P["tb"] - P["ts"]).groupby(P["mint"]).sum().clip(lower=0)  # D2: tokens still held = net bought
    joint = pd.Series(liq(tot.to_numpy(float), last["vq"].reindex(tot.index).to_numpy(float), last["vb"].reindex(tot.index).to_numpy(float),
                          last["fee_bps"].reindex(tot.index).to_numpy(float) / 1e4), index=tot.index)
    fac = (joint / pd.Series(alone, index=P.index).groupby(P["mint"]).sum().replace(0, np.nan)).fillna(0.0)
    P["liq"] = alone * P["mint"].map(fac).to_numpy() / 1e9
    P["net"] = P["sout"] - P["sin"] - P["cost"] + P["liq"]
    P["realized"] = P["sout"] - P["sin"] - P["cost"]
    P["c_slot"] = P["mint"].map(C["c_slot"])
    P["dt"] = P["fb_slot"] - P["c_slot"]
    P["hold"] = P["fs_slot"] - P["fb_slot"]
    P["linked"] = (P["user"].to_numpy() == P["mint"].map(C["creator"]).to_numpy()) | (P["user"].to_numpy() == P["mint"].map(C["c_user"]).to_numpy()) | (P["user"].to_numpy() == P["mint"].map(C["c_signer"]).to_numpy())
    P["in_cs"] = P["dt"] == 0
    P["rt1"] = (P["ts"] >= 0.99 * P["tb"]) & (P["tb"] > 0) & ((P["ls_slot"] - P["fb_slot"]) <= 1)
    P["unbought"] = (P["ts"] - P["tb"]).clip(lower=0)
    P["creator"] = P["mint"].map(C["creator"])
    # wallet footprints
    W = P.groupby("user").agg(positions=("mint", "size"), net=("net", "sum"), realized=("realized", "sum"), sin=("sin", "sum"), cost=("cost", "sum"),
                              dt_p50=("dt", "median"), hold_p50=("hold", "median"), create_slot_share=("in_cs", "mean"), creator_share=("linked", "mean"),
                              roundtrip_1slot_share=("rt1", "mean"), unbought=("unbought", "sum"), ts=("ts", "sum"), clip_p50=("fb_sol", "median"),
                              wins=("net", lambda s: float((s > 0).mean())))
    W["unbought_share"] = (W["unbought"] / W["ts"].replace(0, np.nan)).fillna(0)
    W["coins_per_day"] = W["positions"] / days
    W["clip_p50"] = W["clip_p50"] / 1e9
    vc = P.groupby(["user", "creator"]).size().groupby("user").max()
    W["top_creator_n"] = vc; W["top_creator_share"] = vc / W["positions"]
    # recurring Create-slot partner (>= 3 coins), among wallets with >= 5 positions
    act = set(W.index[W["positions"] >= 5])
    cs = P[P["in_cs"] & P["user"].isin(act)][["mint", "user"]]
    pp = cs.merge(cs, on="mint"); pp = pp[pp["user_x"] != pp["user_y"]]
    W["bundle_partner"] = pp.groupby(["user_x", "user_y"]).size().groupby("user_x").max().reindex(W.index).fillna(0)
    # leader share among wallets with >= 20 positions
    big = set(W.index[W["positions"] >= 20])
    fbb = P[P["user"].isin(big) & P["fb_slot"].notna()][["mint", "user", "fb_slot"]]
    parts = []
    for d in (1, 2):
        left = fbb.rename(columns={"user": "um"}).assign(key=lambda x: x["fb_slot"] - d)
        right = fbb.rename(columns={"user": "ul", "fb_slot": "key"})
        parts.append(left.merge(right, on=["mint", "key"])[["um", "ul", "mint"]])
    j = pd.concat(parts).drop_duplicates(); j = j[j["um"] != j["ul"]]
    W["leader_share"] = (j.groupby(["um", "ul"]).size().groupby("um").max() / W["positions"]).reindex(W.index).fillna(0)
    W = W.fillna({"dt_p50": 99, "hold_p50": 1e9})
    W["archetype"] = W.apply(classify, axis=1)
    W["address"] = users[W.index.to_numpy()]
    W["rank_net"] = W["net"].rank(ascending=False, method="min").astype(int)
    W["net_per_30d"] = W["net"] * 30 / days
    W.to_parquet(OUT / "census_wallets.parquet")
    # C2
    bots = W[W["archetype"].isin(BOTS) & (W["positions"] >= 20)]
    c2 = {"census_days": days, "wallets": int(len(W)), "bot_wallets_ge20": int(len(bots)), "bot_wallets_positive": int((bots["net"] > 0).sum()),
          "gross_positive_per_30d": float(bots.loc[bots["net"] > 0, "net"].sum() * 30 / days), "net_per_30d": float(bots["net"].sum() * 30 / days),
          "gross_by_archetype_per_30d": (bots[bots["net"] > 0].groupby("archetype")["net"].sum() * 30 / days).to_dict(),
          "net_by_archetype_per_30d": (bots.groupby("archetype")["net"].sum() * 30 / days).to_dict(),
          "wallets_by_archetype": bots["archetype"].value_counts().to_dict(),
          "top_bots_per_30d": bots.sort_values("net", ascending=False).head(25)[["address", "archetype", "positions", "net_per_30d", "dt_p50", "hold_p50", "clip_p50", "wins"]].assign(address=lambda d: d["address"].str[:8] + "…").to_dict("records"),
          "bots_ge_1340_per_16d": int((bots["net"] * 16 / days >= 1340).sum()), "bots_ge_670_per_16d": int((bots["net"] * 16 / days >= 670).sum()),
          "all_wallets_net_per_30d": float(W["net"].sum() * 30 / days), "creator_linked_net_per_30d": float(W.loc[W["archetype"] == "creator_linked_bundler", "net"].sum() * 30 / days),
          "verdict": None}
    c2["verdict"] = "supported" if c2["gross_positive_per_30d"] >= 40000 else "not supported"
    named = {}
    idx = pd.Series(W.index, index=W["address"])
    for tag, addr in NAMED:
        if addr in idx.index:
            r = W.loc[idx[addr]]
            named[addr] = {"tag": tag, "archetype": r["archetype"], "positions": int(r["positions"]), "net": float(r["net"]), "net_per_30d": float(r["net_per_30d"]),
                           "realized": float(r["realized"]), "sol_in": float(r["sin"]), "cost": float(r["cost"]), "rank_net": int(r["rank_net"]), "of": int(len(W)),
                           "dt_p50": float(r["dt_p50"]), "hold_p50": float(r["hold_p50"]), "clip_p50": float(r["clip_p50"]), "coins_per_day": float(r["coins_per_day"]),
                           "win_rate": float(r["wins"]), "create_slot_share": float(r["create_slot_share"])}
        else:
            named[addr] = {"tag": tag, "absent": True}
    out = {"c2": c2, "named": named}
    (RES / "h116_census.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(c2, indent=1, default=float)[:2500])


if __name__ == "__main__":
    main()
