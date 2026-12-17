"""H115 step 4: funder (F2) and SOL-sweep (S2) lookups on the free public Solana RPC, PREREG_H115 §5. No key, no credits.

  python h115_rpc.py

For each wallet of rpc_targets.parquet (rank order), until 20,000 requests:
  F2: page getSignaturesForAddress (1,000 per page, <= 50 pages) to the oldest signature; in the oldest 3 transactions the
      first system transfer / createAccount INTO the wallet gives the funder. Not reached in 50 pages -> funder unknown.
  S2: 10 transactions (A2; 40 in the PREREG) evenly spaced among the newest 1,000 signatures (landed only); system transfers OUT of the wallet of
      >= 0.5 SOL to an account that is not a tip account give sweep destinations.
Appends one JSON line per wallet to rpc.jsonl (resumable); meter in rpc_meter.json.
"""
from __future__ import annotations

import json
import pathlib
import time
import urllib.error
import urllib.request

import pandas as pd

OUT = pathlib.Path("./raw/bot_extraction")
PUBLIC_URL = "https://api.mainnet-beta.solana.com"
CAP = 20_000  # public-RPC requests (PREREG §10)
HELIUS_CREDIT_CAP = 50_000  # A5: owner approved the project's Helius key mid-study; metered at 10 credits per call (conservative)
CREDITS_PER_CALL = 10


def env_value(name: str) -> str | None:
    """The variable from the environment, else from .env. Never printed."""
    import os
    if os.environ.get(name):
        return os.environ[name].strip().strip('"').strip("'")
    f = pathlib.Path("./.env")
    if f.exists():
        for line in f.read_text(encoding="utf8").splitlines():
            if line.startswith(name + "="):
                return line.split("=", 1)[1].strip().strip('"').strip("'") or None
    return None


import os as _os
_KEY = None if _os.environ.get("H115_PUBLIC") else env_value("HELIUS_API_KEY")
USE_HELIUS = bool(_KEY)
URL = ("https://mainnet.helius-rpc.com/?api-key=" + _KEY) if USE_HELIUS else PUBLIC_URL
MAX_PAGES = 50
N_SWEEP = 10  # A2: the public RPC serves ~1 getTransaction per second
MIN_SWEEP = 500_000_000
RPS = {"getTransaction": 8.0, "getSignaturesForAddress": 8.0} if USE_HELIUS else {"getTransaction": 0.95, "getSignaturesForAddress": 2.0}
TIPS = set(json.loads(pathlib.Path("./raw/pumpfun/tips.json").read_text())["tip_accounts"])
SYSTEM = "11111111111111111111111111111111"


class Rpc:
    def __init__(self) -> None:
        self.n = 0
        self.last: dict[str, float] = {}
        self.errors = 0
        self.helius_calls = 0

    def capped(self) -> bool:
        return (self.helius_calls * CREDITS_PER_CALL >= HELIUS_CREDIT_CAP) if USE_HELIUS else (self.n >= CAP)

    def call(self, method: str, params: list):
        for attempt in range(8):
            wait = 1.0 / RPS[method] - (time.time() - self.last.get(method, 0.0))
            if wait > 0:
                time.sleep(wait)
            self.last[method] = time.time()
            self.n += 1
            if USE_HELIUS:
                self.helius_calls += 1
            req = urllib.request.Request(URL, data=json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode(),
                                         headers={"Content-Type": "application/json", "User-Agent": "research-client"})
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    x = json.load(r)
                if "error" in x:
                    self.errors += 1
                    if x["error"].get("code") in (-32005, 429):
                        time.sleep(2 ** attempt); continue
                    return None
                return x["result"]
            except urllib.error.HTTPError as e:
                self.errors += 1
                ra = e.headers.get("Retry-After") if e.headers else None
                time.sleep(float(ra) if (e.code == 429 and ra) else (min(60, 2 ** attempt) if e.code == 429 else 2))
            except Exception:
                self.errors += 1
                time.sleep(2)
        return None


def transfers(tx: dict) -> list[tuple[str, str, int]]:
    out = []
    if not tx:
        return out
    msg = tx["transaction"]["message"]
    ixs = list(msg.get("instructions", []))
    for inner in (tx.get("meta") or {}).get("innerInstructions") or []:
        ixs += inner.get("instructions", [])
    for ix in ixs:
        if ix.get("programId") != SYSTEM or not isinstance(ix.get("parsed"), dict):
            continue
        p = ix["parsed"]; info = p.get("info", {})
        if p.get("type") in ("transfer", "transferWithSeed"):
            out.append((info.get("source"), info.get("destination"), int(info.get("lamports", 0))))
        elif p.get("type") in ("createAccount", "createAccountWithSeed"):
            out.append((info.get("source"), info.get("newAccount"), int(info.get("lamports", 0))))
    return out


def get_tx(rpc: Rpc, sig: str):
    return rpc.call("getTransaction", [sig, {"maxSupportedTransactionVersion": 1, "encoding": "jsonParsed", "commitment": "finalized"}])


def one(rpc: Rpc, w: str) -> dict:
    rec = {"user": w}
    pages, before, newest, oldest = 0, None, None, None
    reached = False
    while pages < MAX_PAGES and not rpc.capped():
        p = {"limit": 1000}
        if before:
            p["before"] = before
        res = rpc.call("getSignaturesForAddress", [w, p])
        pages += 1
        if res is None:
            break
        if newest is None:
            newest = res
        if not res:
            reached = True; break
        oldest = res
        before = res[-1]["signature"]
        if len(res) < 1000:
            reached = True; break
    rec["pages"] = pages; rec["history_reached"] = reached
    rec["n_sigs_seen"] = (pages - 1) * 1000 + len(oldest or []) if oldest else 0
    if newest:
        rec["newest_time"] = newest[0].get("blockTime"); rec["oldest_seen_time"] = (oldest or newest)[-1].get("blockTime")
    # F2
    rec["funder"] = None
    if reached and oldest:
        for s in reversed(oldest[-3:]):
            tx = get_tx(rpc, s["signature"])
            ins = [(a, b, l) for a, b, l in transfers(tx) if b == w and a != w and l > 0]
            if ins:
                rec["funder"] = ins[0][0]; rec["funder_lamports"] = ins[0][2]; rec["funded_time"] = tx.get("blockTime"); break
    # S2
    dests = {}
    if newest:
        landed = [s for s in newest if s.get("err") is None]
        if landed:
            step = max(1, len(landed) // N_SWEEP)
            for s in landed[::step][:N_SWEEP]:
                if rpc.capped():
                    break
                for a, b, l in transfers(get_tx(rpc, s["signature"])):
                    if a == w and b != w and l >= MIN_SWEEP and b not in TIPS:
                        d = dests.setdefault(b, [0, 0]); d[0] += 1; d[1] += l
    rec["sweep_dests"] = {k: {"n": v[0], "lamports": v[1]} for k, v in dests.items()}
    return rec


def main() -> None:
    T = pd.read_parquet(OUT / "rpc_targets.parquet").sort_values("rank")
    done = set()
    f = OUT / "rpc.jsonl"
    if f.exists():
        done = {json.loads(x)["user"] for x in f.read_text().splitlines() if x.strip()}
    meter_f = OUT / "rpc_meter.json"
    prev = json.loads(meter_f.read_text())["requests"] if meter_f.exists() else 0
    rpc = Rpc(); rpc.n = prev
    prev_m = json.loads(meter_f.read_text()) if meter_f.exists() else {}
    rpc.helius_calls = prev_m.get("helius_calls", 0)
    print("endpoint:", "helius (project key)" if USE_HELIUS else "public", flush=True)
    t0 = time.time()
    with f.open("a") as fh:
        for i, w in enumerate(T["user"]):
            if w in done:
                continue
            if rpc.capped():
                print("request cap reached", flush=True); break
            rec = one(rpc, w)
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            meter_f.write_text(json.dumps({"requests": rpc.n, "errors": rpc.errors, "wallets_done": len(done) + 1, "helius_calls": rpc.helius_calls, "helius_credits_est": rpc.helius_calls * CREDITS_PER_CALL}))
            done.add(w)
            print(i, w[:8], "pages", rec["pages"], "reached", rec["history_reached"], "funder", (rec["funder"] or "-")[:8], "dests", len(rec["sweep_dests"]),
                  "req", rpc.n, f"{time.time() - t0:.0f}s", flush=True)
    print("done", rpc.n, "requests", rpc.errors, "errors")


if __name__ == "__main__":
    main()
