"""Recompute every headline figure of the study from the published data in ../data and compare with the figures shown.

  pip install pandas pyarrow numpy
  python code/verify.py

Needs nothing but the files in this repository. Prints one line per figure: OK when the recomputed value matches the
published one (within 0.5 %, or exactly for counts), DIFF otherwise.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1] / "data"
SUPPLY = 1e15  # every pump.fun coin: 1,000,000,000 tokens with 6 decimals
BOTS = ["arb", "sniper", "copy_trader", "momentum_scalper"]
results = []


def fig(name: str) -> dict:
    rows = json.loads((ROOT / "figures" / f"{name}.json").read_text())["rows"]
    key = next(k for k in ("metric", "step", "measure", "archetype", "wallet", "k") if k in rows[0])
    return {str(r[key]): r for r in rows}


def check(name: str, got: float, want: float, tol: float = 0.005) -> None:
    ok = abs(got - want) <= tol * max(abs(want), 1e-9)
    results.append(ok)
    print(f"{'OK  ' if ok else 'DIFF'} {name:<52} recomputed {got:>18,.3f}   published {want:>18,.3f}")


def main() -> None:
    eco, flow, arch, cen, conc, ins = (fig(n) for n in ("ecosystem", "flow", "archetypes", "census_bots", "concentration", "insider_example"))
    launches = pd.read_csv(ROOT / "sample/launches.csv")
    months = pd.read_csv(ROOT / "sample/frame_months.csv")
    check("launches in the frame", months["launches_in_frame"].sum(), eco["launches"]["sol"], 0)
    # weights: launches in the frame per month / sampled launches with a record that month
    w = (months.set_index("month")["launches_in_frame"] / months.set_index("month")["sampled_with_tape"])
    check("weight of the first launch (month rule)", w[launches.loc[0, "month"]], launches.loc[0, "weight"], 1e-9)
    P = pd.read_parquet(ROOT / "sample/positions.parquet")
    P["w"] = P["mint"].map(launches.set_index("mint")["weight"])
    check("SOL spent on buys (scaled)", (P["sol_in"] * P["w"]).sum(), eco["sol_spent"]["sol"])
    check("trading fees (scaled)", (P["fee_paid"] * P["w"]).sum(), eco["fees"]["sol"])
    check("priority + base fees + tips (scaled)", ((P["prio"] + P["basefee"] + P["tip_clean"]) * P["w"]).sum(), eco["network"]["sol"])
    check("all traders, net (scaled)", (P["net"] * P["w"]).sum(), eco["all_net"]["sol"])
    # insiders: creators; sales of >= 1 % of supply never bought; minus feeder wallets (creation-slot buyers that sold < 5 %
    # of what they bought, largest first, up to the tokens the launch's received-supply sellers sold)
    P["sn"] = P["net"] * P["w"]
    recv = (P["tok_out"] > 0) & (P["unbought_tok"] >= 0.5 * P["tok_out"]) & ~P["is_creator"]
    large = recv & (P["unbought_tok"] >= 0.01 * SUPPLY)
    U = P[recv].groupby("mint")["unbought_tok"].sum()
    cand = P[P["in_create_slot"] & ~P["is_creator"] & ~recv & (P["tok_out"] < 0.05 * P["tok_in"]) & P["mint"].isin(U.index)].sort_values(["mint", "tok_in"], ascending=[True, False]).copy()
    cand["cum"] = cand.groupby("mint")["tok_in"].cumsum()
    feeders = cand[cand["cum"] <= 1.02 * cand["mint"].map(U)]
    feed = P.index.isin(feeders.index)
    check("insiders: creators' own positions", P.loc[P["is_creator"], "sn"].sum(), flow["part_creators"]["sol"])
    check("insiders: large sales of supply never bought", P.loc[large, "sn"].sum(), flow["part_large_received"]["sol"])
    check("insiders: what feeder wallets paid", P.loc[feed, "sn"].sum(), flow["part_feeders"]["sol"])
    check("small transfers sold", P.loc[recv & ~large, "sn"].sum(), flow["small_transfers"]["sol"])
    check("net loss of ordinary trading positions", -P.loc[~P["is_creator"] & ~recv & ~feed, "sn"].sum(), flow["source"]["sol"])
    # trader types (operators) and bots
    O = pd.read_csv(ROOT / "sample/operators.csv.gz").set_index("wallet")["type"]
    P["type"] = P["wallet"].map(O)
    by = P.groupby("type")["sn"].sum()
    for t in ("creator_linked_bundler", "momentum_scalper", "sniper", "other", "small_unlabelled"):
        check(f"type {t}", by[t], arch[t]["net_sol"])
    check("bots as a group (scaled)", by[BOTS].sum(), eco["bots_net"]["sol"])
    # November census
    seg = json.loads((ROOT / "census/segments.json").read_text())
    days = sum(b - a for a, b, _ in seg.values()) / 86400
    C = pd.read_parquet(ROOT / "census/wallets.parquet")
    bots = C[C["type"].isin(BOTS) & (C["positions"] >= 20)]
    check("census: winning bots, SOL per 30 days", bots.loc[bots["net"] > 0, "net"].sum() * 30 / days, cen["winners"]["sol_per_30d"])
    check("census: losing bots, SOL per 30 days", bots.loc[bots["net"] <= 0, "net"].sum() * 30 / days, cen["losers"]["sol_per_30d"])
    check("census: all bots, SOL per 30 days", bots["net"].sum() * 30 / days, cen["net"]["sol_per_30d"])
    s = bots["net"].sort_values(ascending=False); pos = s[s > 0].sum()
    for k in (1, 10, 100):
        check(f"census: top {k} share of bot winnings", s.head(k).sum() / pos, conc[str(k)]["share"])
    # December: wallet SOL change over trading transactions (a token changes hands or a DEX program is touched)
    T = pd.read_parquet(ROOT / "december/transactions.parquet")
    trade = (T["n_tok"] > 0) | (T["programs"].fillna("") != "")
    perday = ((T.loc[trade, "sol_change_lamports"] + T.loc[trade, "wsol_change_lamports"]) / 1e9).groupby(T.loc[trade, "wallet"]).sum() / 3
    S = pd.read_csv(ROOT / "december/named_wallets_summary.csv")
    for wpref in ("ssssswdk", "sssssDdM", "MriyaNN8", "74mskj9W", "8sdJqFe7", "nnnahsyR"):
        full = next(x for x in perday.index if x.startswith(wpref))
        row = S[S["wallet"].str.startswith(wpref)].iloc[0]
        check(f"December {wpref}..., SOL per day (before failed fees)", perday[full], row["dec_pnl_per_day"])
    # the insider example
    e = P[(P["mint"] == "FdWGFhPwMU1mfuwY281JUACeiSguRRWkFY4T4EBbpump") & (P["wallet"] == "B4pQjVCLYEk92e8wD4FMUUkNronat3hkHprxHivxN9Vk")].iloc[0]
    check("insider example: SOL received", e["sol_out"], ins["sol_received"]["value"])
    check("insider example: share of supply sold", e["tok_out"] / SUPPLY, ins["supply_share_sold"]["value"])
    print(f"\n{sum(results)} of {len(results)} figures reproduced.")


if __name__ == "__main__":
    main()
