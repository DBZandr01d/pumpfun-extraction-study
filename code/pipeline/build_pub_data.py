"""Publication data for "Who takes the money on pump.fun": one JSON file per chart, {rows, meta}, built from H115 / H116 results.

  python build_pub_data.py   -> ./raw/bot_study/pub/*.json
Every file carries this script's own text in meta, so readers can see how each number was made.
"""
from __future__ import annotations

import json
import pathlib

import pandas as pd

ROOT = pathlib.Path(".")
DATA = pathlib.Path("./raw")
OUT = DATA / "bot_study" / "pub"
CODE = pathlib.Path(__file__).read_text(encoding="utf-8")
H115 = json.loads((ROOT / "docs/research/bot_extraction/results/h115_results.json").read_text())
H116 = json.loads((ROOT / "docs/research/bot_study/results/h116_results.json").read_text())
CEN = json.loads((ROOT / "docs/research/bot_study/results/h116_census.json").read_text())


def write(name: str, rows: list[dict], inputs: str) -> None:
    meta = [{"label": "build_pub_data.py", "value": CODE, "type": "code", "lang": "python"}, {"label": "Input", "value": inputs}]
    (OUT / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}, indent=1))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    e = H115["ecosystem"]
    write("ecosystem", [
        {"metric": "sol_spent", "label": "SOL put in by all traders", "sol": e["sol_spent"], "lo": e["sol_spent_ci"][0], "hi": e["sol_spent_ci"][1]},
        {"metric": "all_net", "label": "All traders together, net", "sol": e["all_traders_net_sol"], "lo": e["all_traders_net_sol_ci"][0], "hi": e["all_traders_net_sol_ci"][1]},
        {"metric": "fees", "label": "Curve and pool fees", "sol": e["curve_pool_fees"], "lo": e["curve_pool_fees_ci"][0], "hi": e["curve_pool_fees_ci"][1]},
        {"metric": "network", "label": "Priority fees, base fees and tips", "sol": e["priority_base_tips"], "lo": e["priority_base_tips_ci"][0], "hi": e["priority_base_tips_ci"][1]},
        {"metric": "bots_net", "label": "Bots as a group, net", "sol": e["bots_net_sol"], "lo": e["bots_net_sol_ci"][0], "hi": e["bots_net_sol_ci"][1]},
        {"metric": "launches", "label": "SOL-quoted launches in the window", "sol": e["frame_N"], "lo": None, "hi": None},
    ], "H115 results (h115_results.json): 14,732 random launches, 2026-05-31 to 10-30, first 17 minutes, scaled to 4,879,804 launches; 95 % bootstrap intervals")
    # Insiders, from the ledger (D2/D3 of the audit): creators' own positions; large sales (>= 1 % of supply) of tokens the
    # seller never bought; minus what the launch-block "feeder" wallets paid for supply they passed on (non-creator buyers in the
    # creation slot that sold < 5 % of what they bought, largest first, up to the tokens the launch's received-supply sellers sold).
    L = pd.read_parquet(DATA / "bot_extraction/ledger.parquet", columns=["mint", "user", "tok_in", "tok_out", "unbought_tok", "net_joint", "in_create_slot", "is_creator"])
    M = pd.read_parquet(DATA / "bot_extraction/mints.parquet").set_index("mint")
    L["w"] = L["mint"].map(M["w"]); L["sn"] = L["net_joint"] * L["w"]
    recv = (L["tok_out"] > 0) & (L["unbought_tok"] >= 0.5 * L["tok_out"]) & ~L["is_creator"]
    large = recv & (L["unbought_tok"] >= 0.01 * 1e15)
    U = L[recv].groupby("mint")["unbought_tok"].sum()
    cand = L[L["in_create_slot"] & ~L["is_creator"] & ~recv & (L["tok_out"] < 0.05 * L["tok_in"]) & L["mint"].isin(U.index)].sort_values(["mint", "tok_in"], ascending=[True, False]).copy()
    cand["cum"] = cand.groupby("mint")["tok_in"].cumsum()
    feeders = cand[cand["cum"] <= 1.02 * cand["mint"].map(U)]
    is_feeder = L.index.isin(feeders.index)
    creator = float(L.loc[L["is_creator"], "sn"].sum()); recv_large = float(L.loc[large, "sn"].sum()); recv_small = float(L.loc[recv & ~large, "sn"].sum())
    feed = float(L.loc[is_feeder, "sn"].sum())
    traded = float(L.loc[~L["is_creator"] & ~recv & ~is_feeder, "sn"].sum())
    fees, network = e["curve_pool_fees"], e["priority_base_tips"]
    insiders = creator + recv_large + feed
    other = -traded - insiders - recv_small - fees - network
    write("flow", [
        {"step": "source", "label": "Net loss of ordinary trading positions", "sol": -traded},
        {"step": "insiders", "label": "Insiders: creators and large sales of off-market supply", "sol": insiders},
        {"step": "small_transfers", "label": "Small token transfers sold (airdrops and the like)", "sol": recv_small},
        {"step": "fees", "label": "Trading fees (protocol, creator and pool)", "sol": fees},
        {"step": "network", "label": "Priority fees, base fees and tips", "sol": network},
        {"step": "other", "label": "Other (valuation of leftover tokens, migration, rounding)", "sol": other},
        {"step": "part_creators", "label": "of which: coin creators' own positions", "sol": creator},
        {"step": "part_large_received", "label": "of which: sales of >= 1 % of a coin's supply never bought by the seller", "sol": recv_large},
        {"step": "part_feeders", "label": "of which: what launch-block feeder wallets paid for that supply", "sol": feed},
    ], "H115 ledger (joint valuation of tokens still held, audit fix D2) and ecosystem costs; insider parts as defined in the code; 'other' balances the two sides")
    names = {"creator_linked_bundler": "Creator-linked and bundlers", "momentum_scalper": "Momentum scalper bots", "sniper": "Sniper bots", "arb": "Arbitrage bots",
             "copy_trader": "Copy-trading bots", "other": "Other active traders", "small_unlabelled": "Everyone else (retail, occasional wallets)"}
    kind = {"creator_linked_bundler": "insider", "momentum_scalper": "bot", "sniper": "bot", "arb": "bot", "copy_trader": "bot", "other": "trader", "small_unlabelled": "trader"}
    arch = []
    for k, v in H115["archetypes"].items():
        arch.append({"archetype": k, "label": names[k], "kind": kind[k], "net_sol": v["net_sol"], "lo": v["net_sol_ci"][0], "hi": v["net_sol_ci"][1],
                     "clusters": v["clusters"], "share_positive": v["share_positive"], "return_on_spent": v["return_on_spent"]})
    write("archetypes", arch, "H115 archetypes (operator clusters with >= 5 sampled launches; 'everyone else' = fewer), scaled net SOL with 95 % intervals")
    c2 = CEN["c2"]
    W = pd.read_parquet(DATA / "bot_study" / "census_wallets.parquet")
    bots = W[W["archetype"].isin(["arb", "sniper", "copy_trader", "momentum_scalper"]) & (W["positions"] >= 20)]
    d = c2["census_days"]
    losers = float(bots.loc[bots["net"] <= 0, "net"].sum() * 30 / d)
    write("census_bots", [
        {"measure": "winners", "label": "Winning bots, combined profit", "wallets": int((bots["net"] > 0).sum()), "sol_per_30d": c2["gross_positive_per_30d"]},
        {"measure": "losers", "label": "Losing bots, combined loss", "wallets": int((bots["net"] <= 0).sum()), "sol_per_30d": losers},
        {"measure": "net", "label": "All bots together", "wallets": int(len(bots)), "sol_per_30d": c2["net_per_30d"]},
    ], "H116 census: every bonding-curve trade on non-mayhem SOL coins created 2026-11-10 to 17 and 11-22 to 24 (9.2 days), bot wallets with >= 20 positions, per 30 days")
    s = bots.sort_values("net", ascending=False)["net"]
    pos = s[s > 0].sum()
    write("concentration", [{"k": k, "label": f"Top {k}", "share": float(s.head(k).sum() / pos)} for k in (1, 10, 100)] +
          [{"k": int((s > 0).sum()), "label": "All winners", "share": 1.0}], "H116 census: share of the winning bots' combined profit taken by the top k bot wallets")
    rows = []
    for a, w in H116["wallets"].items():
        s3, s2 = w["s3_december"], w["s2_census"]
        if not s3.get("txs") or s3["txs"] < 100:
            continue
        lo = s3["pnl_excl_top10_per_day"] if a.startswith("MriyaNN8") else None
        rows.append({"wallet": a[:8] + "…", "address": a, "named_by": {"P": "the post", "P+O": "the post", "R": "a reply", "O": "earlier study", "F-sssss": "sssss family", "F-jmemeh": "jmemeh look-alike"}[w["group"]],
                     "sol_per_day": s3["pnl_after_failed_per_day"], "sol_per_day_low": lo, "venue": "pools (atomic arbitrage)" if a.startswith("MriyaNN8") else ("bonding curves, non-SOL quotes" if a.startswith("nnnahsyR") else "bonding curves"),
                     "transactions_3d": s3["txs"], "swept_out_3d": -s3["transfers_out"], "nov_net_per_30d": None if s2.get("absent") else s2.get("net_per_30d")})
    rows.sort(key=lambda r: -r["sol_per_day"])
    write("named_bots", rows, "H116: every landed transaction of each wallet 2026-12-14 to 12-17 UTC (Helius), SOL change over trading transactions after estimated failed-tx fees; MriyaNN8 low end leaves out its 10 largest transactions")
    L = pd.read_parquet(DATA / "bot_extraction" / "ledger.parquet", columns=["mint", "user", "sol_out", "sol_in", "tok_in", "tok_out", "n_sells", "n_buys", "net_joint"])  # noqa
    x = L[(L["user"] == "B4pQjVCLYEk92e8wD4FMUUkNronat3hkHprxHivxN9Vk") & (L["mint"] == "FdWGFhPwMU1mfuwY281JUACeiSguRRWkFY4T4EBbpump")].iloc[0]
    # the wallet that fed it, traced on-chain (received_supply_check.json): 3PBW9KPf… transferred the tokens
    F = L[(L["user"].str.startswith("3PBW9KPf")) & (L["mint"] == "FdWGFhPwMU1mfuwY281JUACeiSguRRWkFY4T4EBbpump")].iloc[0]
    write("insider_example", [
        {"metric": "supply_share_sold", "label": "Share of the coin's supply sold", "value": float(x["tok_out"] / 1e15)},
        {"metric": "sol_received", "label": "SOL received", "value": float(x["sol_out"])},
        {"metric": "sells", "label": "Sell transactions", "value": int(x["n_sells"])},
        {"metric": "buys", "label": "Buys of that coin by this wallet", "value": int(x["n_buys"])},
        {"metric": "minutes", "label": "Window (minutes after creation)", "value": 17},
        {"metric": "feeder_share", "label": "Share of supply the feeder wallet bought in the creation block", "value": float(F["tok_in"] / 1e15)},
        {"metric": "feeder_sol", "label": "SOL the feeder wallet paid for it", "value": float(F["sol_in"])},
        {"metric": "traced_same_pattern", "label": "Of the 10 largest such sales traced on-chain, how many followed the same route", "value": 9},
    ], "H115 ledger: one sampled launch (FdWGFhPw…pump) and one seller (B4pQjVCL…) that sold tokens it never bought, on PumpSwap, within 17 minutes of the coin's creation")
    write("family_mechanics", [
        {"metric": "follow_share_lo", "label": "Buys that follow another buy within 400 ms (low)", "value": 0.81},
        {"metric": "follow_share_hi", "label": "Buys that follow another buy within 400 ms (high)", "value": 0.91},
        {"metric": "margin_lo", "label": "Margin on turnover (low)", "value": 0.015},
        {"metric": "margin_hi", "label": "Margin on turnover (high)", "value": 0.027},
        {"metric": "win_rate_lo", "label": "Winning trades (low)", "value": 0.39},
        {"metric": "win_rate_hi", "label": "Winning trades (high)", "value": 0.42},
        {"metric": "copy_50ms", "label": "A copy 50 ms behind, return on turnover", "value": -0.012},
        {"metric": "copy_0ms", "label": "A copy that wins every race, return on turnover", "value": 0.0135},
        {"metric": "exit_prob_lo", "label": "Exit within one slot after a family bot dumps >= 1.4 % of reserve (low)", "value": 0.80},
        {"metric": "exit_prob_hi", "label": "Exit within one slot after a family bot dumps >= 1.4 % of reserve (high)", "value": 0.93},
    ], "October 2026 two-day tape study of the sssss bot family (SSSSS_FAMILY_CASE_STUDY.md, omega_research workspace): 1.61 M + 0.43 M curve events")
    print("written", sorted(p.name for p in OUT.glob("*.json")))


if __name__ == "__main__":
    main()
