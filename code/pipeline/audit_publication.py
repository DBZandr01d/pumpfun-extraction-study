"""Independent audit of the publication's numbers: recomputed from raw rows with fresh code, not from the study pipeline.

  python audit_publication.py      -> prints each check and docs/research/bot_study/publication/audit.json
"""
from __future__ import annotations

import glob
import hashlib
import json
import pathlib
import re

import numpy as np
import pandas as pd

D = pathlib.Path("./raw")
PUB = pathlib.Path("./docs/research/bot_study/publication/data")
AGENT = "BwWK17cbHxwWBKZkUYvzxLcNQ1YVyaFezduWbtm2de6s"
OUT = {}


def pub(name):
    return {r.get("metric") or r.get("step") or r.get("measure") or r.get("archetype") or r.get("wallet") or r.get("k"): r for r in json.loads((PUB / f"{name}.json").read_text())["rows"]}


def check(name, got, want, tol=0.005):
    ok = abs(got - want) <= tol * max(abs(want), 1e-9)
    OUT[name] = {"independent": got, "published": want, "ok": bool(ok)}
    print(("OK  " if ok else "DIFF"), name, f"independent={got:,.4f}", f"published={want:,.4f}")


def main():
    eco, flow, cen, conc, named, ins, fam = (pub(n) for n in ("ecosystem", "flow", "census_bots", "concentration", "named_bots", "insider_example", "family_mechanics"))
    # A. frame and sample, from the raw records and the hash rule
    r = pd.read_parquet(D / "pumpfun/records.parquet", columns=["mint", "block_time", "period", "non_sol"])
    fr = r[~r["non_sol"] & (r["period"] != "burnin")]
    check("frame_N", len(fr), eco["launches"]["sol"], 0)
    base = sorted(fr["mint"], key=lambda m: hashlib.sha256(("H37base" + m).encode()).hexdigest())[:15000]
    logs = pd.concat([pd.read_parquet(f, columns=["mint"]) for f in glob.glob(str(D / "pumpfun/tapes/log-*.parquet"))])
    taped = set(base) & set(logs["mint"])
    OUT["sample_with_tape"] = len(taped); print("    sampled launches with a tape:", len(taped))
    # month weights from scratch
    fm = pd.to_datetime(fr["block_time"], unit="s").dt.strftime("%Y-%m")
    N_m = fm.value_counts()
    bm = pd.Series(pd.to_datetime(fr.set_index("mint").loc[list(taped), "block_time"], unit="s").dt.strftime("%Y-%m").values, index=list(taped))
    w = (N_m / bm.value_counts()).to_dict()
    # B. buy volume and fees from the raw rows (no guard: an upper figure), and with every pool row after a 10x jump dropped
    R = pd.read_parquet(D / "bot_extraction/rows.parquet", columns=["mint", "kind", "ok", "side", "venue", "user", "quote", "fee_paid", "q_res", "b_res", "slot", "tx_index", "seq"])
    R = R[R["ok"] & R["kind"].isin(["trade", "post_complete", "amm_buy", "amm_sell"]) & (R["user"] != AGENT) & R["side"].isin([1, -1])].copy()
    R["w"] = R["mint"].map(bm).map(w)
    R = R.sort_values(["mint", "slot", "tx_index", "seq"])
    R["px"] = R["q_res"] / R["b_res"]
    pool = R[R["venue"] == 1]
    last_curve = R[R["venue"] == 0].groupby("mint")["px"].last()
    prev = pool.groupby("mint")["px"].shift(1)
    bad = (pool["px"] > 10 * prev) | (prev.isna() & (pool["px"] > 3 * pool["mint"].map(last_curve)))
    bad = bad.astype(int).groupby(pool["mint"]).cummax().astype(bool)
    R["bad"] = False; R.loc[bad.index, "bad"] = bad
    G = R[~R["bad"]]
    buys = G[G["side"] == 1]
    check("sol_spent", float(((buys["quote"] + buys["fee_paid"]) * buys["w"]).sum() / 1e9), eco["sol_spent"]["sol"])
    check("fees", float((G["fee_paid"] * G["w"]).sum() / 1e9), eco["fees"]["sol"])
    # C. flow identity
    src = flow["source"]["sol"]; parts = sum(flow[k]["sol"] for k in ("insiders", "small_transfers", "fees", "network", "other"))
    check("flow_balances", parts, src, 1e-9)
    check("insiders_equal_parts", flow["part_creators"]["sol"] + flow["part_large_received"]["sol"] + flow["part_feeders"]["sol"], flow["insiders"]["sol"], 1e-9)
    check("all_net_equals_minus_costs_and_other", -(flow["fees"]["sol"] + flow["network"]["sol"] + flow["other"]["sol"]), eco["all_net"]["sol"], 1e-6)
    # D. census: one wallet recomputed from the raw census rows
    users = json.loads((D / "pump_copy_fast/ids_user.json").read_text())
    uid = users.index("sssssDdMNAWKingjpEojkTNdVuZrBe7FsJLaGtexe7d")
    T = pd.read_parquet(D / "pump_copy_fast/trades.parquet", columns=["mint", "user", "side", "sol", "tokens", "fee_bps", "cost"], filters=[("user", "==", uid)])
    f = T["fee_bps"] / 1e4
    realized = (np.where(T["side"] == -1, T["sol"] * (1 - f), 0).sum() - np.where(T["side"] == 1, T["sol"] * (1 + f), 0).sum() - T["cost"].sum()) / 1e9
    segs = json.loads((D / "pump_copy_fast/segments.json").read_text())
    days = sum(b - a for a, b, _ in segs.values()) / 86400
    W = pd.read_parquet(D / "bot_study/census_wallets.parquet")
    pub_net = float(W.loc[W["address"] == "sssssDdMNAWKingjpEojkTNdVuZrBe7FsJLaGtexe7d", "net"].iloc[0])
    pub_real = float(W.loc[W["address"] == "sssssDdMNAWKingjpEojkTNdVuZrBe7FsJLaGtexe7d", "realized"].iloc[0])
    check("census_sssssDdM_realized", realized, pub_real)
    OUT["census_sssssDdM_net_vs_realized"] = {"net": pub_net, "realized": realized}
    bots = W[W["archetype"].isin(["arb", "sniper", "copy_trader", "momentum_scalper"]) & (W["positions"] >= 20)]
    check("census_winners_per_30d", float(bots.loc[bots["net"] > 0, "net"].sum() * 30 / days), cen["winners"]["sol_per_30d"])
    check("census_losers_per_30d", float(bots.loc[bots["net"] <= 0, "net"].sum() * 30 / days), cen["losers"]["sol_per_30d"])
    check("top1_share", float(bots["net"].max() / bots.loc[bots["net"] > 0, "net"].sum()), conc[1]["share"])
    # E. December: re-sum ssssswdk's reduced rows by a fresh rule
    X = pd.concat([pd.read_parquet(f) for f in glob.glob(str(D / "bot_study/dec/ssssswdk*_*.parquet"))]).drop_duplicates("sig")
    trade = (X["n_tok"] > 0) | (X["progs"].fillna("") != "")
    dec = float((X.loc[trade, "sol"] + X.loc[trade, "wsol"]).sum() / 1e9 / 3)
    check("dec_ssssswdk_per_day_before_failed", dec, named["ssssswdk…"]["sol_per_day"], 0.03)
    # F. insider example from the raw rows
    E = R[(R["mint"] == "FdWGFhPwMU1mfuwY281JUACeiSguRRWkFY4T4EBbpump") & (R["user"] == "B4pQjVCLYEk92e8wD4FMUUkNronat3hkHprxHivxN9Vk")]
    E2 = pd.read_parquet(D / "bot_extraction/rows.parquet", columns=["mint", "user", "side", "base", "quote", "fee_paid", "ok", "kind"], filters=[("mint", "==", "FdWGFhPwMU1mfuwY281JUACeiSguRRWkFY4T4EBbpump")])
    E2 = E2[(E2["user"] == "B4pQjVCLYEk92e8wD4FMUUkNronat3hkHprxHivxN9Vk") & E2["ok"]]
    check("insider_sells", int((E2["side"] == -1).sum()), ins["sells"]["value"], 0)
    check("insider_buys", int((E2["side"] == 1).sum()), ins["buys"]["value"], 0)
    check("insider_sol_received", float(((E2["quote"] - E2["fee_paid"]) * (E2["side"] == -1)).sum() / 1e9), ins["sol_received"]["value"])
    check("insider_supply_share", float(E2.loc[E2["side"] == -1, "base"].sum() / 1e15), ins["supply_share_sold"]["value"])
    # G. October family numbers against the report text
    rep = pathlib.Path("<october-study>/reports/SSSSS_FAMILY_CASE_STUDY.md").read_text(encoding="utf-8")
    for label, pat in {"81-91% within 400 ms": r"81 to 91% of their buys follow another buy", "margin 1.5-2.7%": r"whole margin is 1\.5 to 2\.7%",
                       "win rate 39-42%": r"win rate 39 to 42%", "copy +1.35% if it wins every race": r"\+1\.35% of turnover on day 2 if it wins every race",
                       "copy -1.2% at 50 ms": r"−1\.2% at 50 ms behind", "exit 0.80-0.93": r"0\.80 to 0\.93", "1-30 minutes old": r"1 to 30 minutes old"}.items():
        hit = re.search(pat, rep) is not None
        OUT["oct_" + label] = {"found_in_report": hit}; print(("OK  " if hit else "MISS"), "October report:", label)
    (PUB.parent / "audit.json").write_text(json.dumps(OUT, indent=1))


if __name__ == "__main__":
    main()
