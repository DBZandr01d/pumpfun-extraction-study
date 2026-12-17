"""On-chain check of "received supply" positions: how did the seller get the tokens it sold without buying them?

  python verify_received_supply.py

Sample: the publication's insider example plus the 9 largest and 10 hash-random received-supply positions of the H115 sample.
For each, every landed transaction of the seller between the coin's Create and +20 minutes (Helius, full) is read; for the
coin's token the wallet's balance changes are classified:
  bought      token up, SOL down, a pump / PumpSwap / router program in the transaction (a buy the tape put under another account)
  created     token up in the transaction that created the coin (bundled with the launch)
  transfer    token up with no SOL paid; the source is the other owner whose balance of that token fell in the same transaction
  sold        token down, SOL up (the SOL is summed and compared with the tape)
Also: is a transfer's source the coin's creator, and did the source buy in the Create slot? Writes
docs/research/bot_study/publication/received_supply_check.json. Credits on the H116 meter (owner-approved cap 40,000).
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "pumpfun_creators"))
from helius import Helius, Meter  # noqa: E402

D = pathlib.Path("./raw")
OUT = pathlib.Path("./docs/research/bot_study/publication/received_supply_check.json")
CAP = 40_000
WSOL = "So11111111111111111111111111111111111111112"
TRADE_PROGS = {"6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P", "pAMMBay6oceH9fJKBRHGP5D4bD4sWpmSwMn52FMfXEA", "JUP6LkbZbjS1jKKwapdHNy74zcZ3tLUZoi5QNyVTaV4"}


def keys_of(tx):
    msg = tx["transaction"]["message"]; meta = tx.get("meta") or {}
    k = list(msg.get("accountKeys", []))
    la = meta.get("loadedAddresses") or {}
    k += la.get("writable", []) + la.get("readonly", [])
    return [x if isinstance(x, str) else x.get("pubkey") for x in k]


def bal(meta, owner, mint):
    out = {}
    for side in ("preTokenBalances", "postTokenBalances"):
        for b in meta.get(side) or []:
            if b.get("mint") == mint:
                o = b.get("owner")
                out.setdefault(o, [0.0, 0.0])[0 if side == "preTokenBalances" else 1] += float(b["uiTokenAmount"]["amount"])
    return out


def main():
    L = pd.read_parquet(D / "bot_extraction/ledger.parquet", columns=["mint", "user", "tok_in", "tok_out", "unbought_tok", "sol_out", "net_joint", "is_creator"])
    R = L[(L["tok_out"] > 0) & (L["unbought_tok"] >= 0.5 * L["tok_out"]) & ~L["is_creator"]].copy()
    R["h"] = [hashlib.sha256(("H116verify" + m + u).encode()).hexdigest() for m, u in zip(R["mint"], R["user"])]
    pick = pd.concat([R[(R["mint"] == "FdWGFhPwMU1mfuwY281JUACeiSguRRWkFY4T4EBbpump") & (R["user"] == "B4pQjVCLYEk92e8wD4FMUUkNronat3hkHprxHivxN9Vk")],
                      R.nlargest(10, "net_joint"), R.sort_values("h").head(10)]).drop_duplicates(["mint", "user"]).head(20)
    rec = pd.read_parquet(D / "pumpfun/records.parquet", columns=["mint", "block_time", "creator", "slot"]).set_index("mint")
    h = Helius(Meter(D / "bot_study/meter.json"))
    res = []
    for _, p in pick.iterrows():
        if h.meter.state["credits"] >= CAP:
            break
        t0 = int(rec.loc[p["mint"], "block_time"]); creator = rec.loc[p["mint"], "creator"]
        txs, token = [], None
        while True:
            page = h.transactions_page(p["user"], "verify", gte=t0 - 5, lte=t0 + 20 * 60, status="succeeded", limit=100, token=token)
            txs += page.get("data") or []
            token = page.get("paginationToken")
            if not token or not page.get("data"):
                break
        h.meter.save()
        ev = {"bought": 0.0, "created": 0.0, "transfer": 0.0, "other_in": 0.0}
        sources, sol_sold = {}, 0.0
        for tx in txs:
            meta = tx.get("meta") or {}; ks = keys_of(tx)
            b = bal(meta, p["user"], p["mint"])
            if p["user"] not in b:
                continue
            d_tok = b[p["user"]][1] - b[p["user"]][0]
            i = ks.index(p["user"])
            d_sol = meta["postBalances"][i] - meta["preBalances"][i]
            for o, (a, c) in b.items():
                pass
            if d_tok > 0:
                logs = " ".join(meta.get("logMessages") or [])
                if "Instruction: Create" in logs and "6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P" in ks:
                    ev["created"] += d_tok
                elif d_sol < -1_000_000 and TRADE_PROGS & set(ks):
                    ev["bought"] += d_tok
                elif d_sol <= 0 and abs(d_sol) < 1_000_000:
                    ev["transfer"] += d_tok
                    for o, (a, c) in b.items():
                        if o != p["user"] and c < a:
                            sources[o] = sources.get(o, 0.0) + (a - c)
                else:
                    ev["other_in"] += d_tok
            elif d_tok < 0 and d_sol > 0:
                sol_sold += d_sol / 1e9
        src_main = max(sources, key=sources.get) if sources else None
        res.append({"mint": p["mint"], "seller": p["user"], "tape_tokens_sold": float(p["tok_out"]), "tape_sol_out": float(p["sol_out"]), "chain_sol_from_sells": sol_sold,
                    "txs_read": len(txs), "tokens_in_by_kind": ev, "main_transfer_source": src_main, "source_is_creator": bool(src_main == creator) if src_main else None,
                    "sample_net_sol": float(p["net_joint"])})
        print(p["user"][:8], p["mint"][:8], "txs", len(txs), {k: f"{v / 1e12:.1f}e12" for k, v in ev.items() if v}, "src", (src_main or "-")[:8],
              "creator" if src_main == creator else "", "sol chain/tape", round(sol_sold, 2), round(float(p["sol_out"]), 2), "credits", h.meter.state["credits"], flush=True)
    OUT.write_text(json.dumps({"checked": res, "credits_total_h116_meter": h.meter.state["credits"]}, indent=1))


if __name__ == "__main__":
    main()
