"""Check published December records against the chain itself, using the free public Solana RPC (no key, no account).

  python code/verify_onchain.py [N]        (default N = 20 transactions)

Picks N transactions from data/december/transactions.parquet (lowest sha256 of the signature, so anyone gets the same
pick), downloads each with getTransaction, recomputes the wallet's SOL change (native + wrapped SOL) and its token-balance
changes, and compares them with the published row. The public RPC allows about one getTransaction per second, so 20 take
about half a minute. Pass another N for a larger check.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import time
import urllib.error
import urllib.request

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1] / "data"
URL = "https://api.mainnet-beta.solana.com"
WSOL = "So11111111111111111111111111111111111111112"


def rpc(method, params):
    for attempt in range(8):
        req = urllib.request.Request(URL, data=json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                x = json.load(r)
            if "error" not in x:
                return x["result"]
        except urllib.error.HTTPError as e:
            time.sleep(10 if e.code == 429 else 2)
            continue
        except Exception:
            pass
        time.sleep(2 ** min(attempt, 4))
    return None


def wallet_changes(tx, w):
    msg, meta = tx["transaction"]["message"], tx["meta"]
    keys = list(msg["accountKeys"]) + (meta.get("loadedAddresses") or {}).get("writable", []) + (meta.get("loadedAddresses") or {}).get("readonly", [])
    i = keys.index(w)
    sol = meta["postBalances"][i] - meta["preBalances"][i]
    tok = {}
    for side, sign in (("preTokenBalances", -1), ("postTokenBalances", 1)):
        for b in meta.get(side) or []:
            if b.get("owner") == w:
                tok[b["mint"]] = tok.get(b["mint"], 0.0) + sign * float(b["uiTokenAmount"]["amount"])
    wsol = tok.pop(WSOL, 0.0)
    return sol, wsol, {m: d for m, d in tok.items() if d != 0}


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    T = pd.read_parquet(ROOT / "december/transactions.parquet")
    T["h"] = [hashlib.sha256(s.encode()).hexdigest() for s in T["sig"]]
    pick = T.sort_values("h").head(n)
    ok = 0
    for _, r in pick.iterrows():
        tx = rpc("getTransaction", [r["sig"], {"encoding": "json", "maxSupportedTransactionVersion": 1, "commitment": "finalized"}])
        time.sleep(1.1)
        if tx is None:
            print("SKIP", r["sig"][:16], "(RPC gave no answer)")
            continue
        sol, wsol, tok = wallet_changes(tx, r["wallet"])
        pub_tok = json.loads(r["token_changes"])
        same = sol == r["sol_change_lamports"] and wsol == r["wsol_change_lamports"] and pub_tok == tok
        ok += same
        print("OK  " if same else "DIFF", r["sig"][:20] + "...", r["wallet"][:8] + "...", f"SOL change chain {sol / 1e9:+.6f} / published {r['sol_change_lamports'] / 1e9:+.6f}",
              f"tokens {'same' if pub_tok == tok else 'different'}")
    print(f"\n{ok} of {len(pick)} transactions match the chain exactly.")


if __name__ == "__main__":
    main()
