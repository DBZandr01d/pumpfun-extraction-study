"""H116 S3: landed transactions of the 18 wallets, 2026-12-14 00:00 -> 12-17 00:00 UTC, from Helius (PREREG_H116 §2, §5).

  python h116_pull.py

Credits ≤ 40,000 on its own meter (study-data/bot_study/meter.json); the key is read by the project's helper and never
printed. Each transaction is reduced at once to one compact row per wallet: SOL change (native + wSOL), the token changes of
non-SOL mints, fee, programs touched. Output: study-data/bot_study/dec/<wallet>.parquet (+ state for resume).
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "pumpfun_creators"))
from helius import Helius, Meter  # noqa: E402

OUT = pathlib.Path("./raw/bot_study")
T0, T1 = 1797206400, 1797465600  # 2026-12-14 00:00 / 12-17 00:00 UTC
CAP = 40_000
WSOL = "So11111111111111111111111111111111111111112"
PROGRAMS = {"6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P": "pump", "pAMMBay6oceH9fJKBRHGP5D4bD4sWpmSwMn52FMfXEA": "pumpswap",
            "JUP6LkbZbjS1jKKwapdHNy74zcZ3tLUZoi5QNyVTaV4": "jupiter", "675kPX9MHTjS2zt1qfr1NYHuzeLXfQM9H24wFSUt1Mp8": "raydium_v4",
            "CPMMoo8L3F4NbTegBCKVNunggL7H1ZpdTHKxQB5qKP1C": "raydium_cpmm", "LBUZKhRxPF3XUpBCjp4YzTKgLccjZhTSDM9YuVaPwxo": "meteora_dlmm",
            "cpamdpZCGKUy5JxQXB4dcpGPiikHawvSWAd6mEn1sGG": "meteora_damm2", "LanMV9sAd7wArD4vJFi2qDdfnVhFxYSUg6eADduJ3uj": "raydium_launchlab"}
WALLETS = ["ssssswdk4RR8HqkE3uwUWzDbd6mXFTTPjcXBKNzQ57E", "STorreSu8X6yPLmiEScNHSGDinqV7j84hWjmvH9SPwk", "74mskj9W9pQBWWA7MsUtXv9k3bi7paqWXCoRRN62Eej6",
           "EJX629cpqnoa7jNRUBsFeevfPLxFWoa4KWWfsX7teLHr", "nnnPeUdKo9Sp2L29cn3hNDgCFutijnVMhuCRdEjiU9p", "8sdJqFe7PTrShD1X288K9JzRmrZXQpMtVZvevgwuEHkV",
           "MriyaNN8TMp6qRWjfr723PK7xgQK7yCt7Kg2v2PQu7X", "omegoMAe1AMY5MFKQQr3JwXVy8F4eCvmBAfcpo8XAfq", "9pQQc1xyqwPzYdHztDHEYkgNucYWSQsZTrzNRzdCrRdN",
           "jmemehQbZXX7QqNE7Eyi81MdTZw6cEAT6TU4Kinwtru", "nnnahsyRCt7MiHC4CcJkRpfMxC1pGEtWHFyrR7Tt6hr", "sssssDdMNAWKingjpEojkTNdVuZrBe7FsJLaGtexe7d",
           "BUkpShoEWRiPckdFs3kzYGjBPfUhL6G39ufo84QeogPP", "77wS9zZHJ57AXR2QvkX8Fu8iqUPBbYvUnJ2irb36QyTG", "5LDGsDnHundrqunZ7b2nMYZ8qcnGq6wGx4iTsfzMQRxb",
           "7TFFwVMWvRDMVf6bH41xt94A424Qw5ab2g5x7cTiaL3V", "9jyJ52CynttW3EqncHN3tRho6dgAUdgiV4fBUPKFdAin"]


def reduce(tx: dict, w: str) -> dict | None:
    msg = tx["transaction"]["message"]; meta = tx.get("meta") or {}
    keys = list(msg.get("accountKeys", []))
    la = meta.get("loadedAddresses") or {}
    keys += la.get("writable", []) + la.get("readonly", [])
    keys = [k if isinstance(k, str) else k.get("pubkey") for k in keys]
    if w not in keys:
        return None
    i = keys.index(w)
    sol = meta["postBalances"][i] - meta["preBalances"][i]
    tok: dict[str, float] = {}
    for side, sign in (("preTokenBalances", -1), ("postTokenBalances", 1)):
        for b in meta.get(side) or []:
            if b.get("owner") != w:
                continue
            amt = float(b["uiTokenAmount"]["amount"])
            tok[b["mint"]] = tok.get(b["mint"], 0.0) + sign * amt
    wsol = tok.pop(WSOL, 0.0)
    tok = {m: d for m, d in tok.items() if d != 0}
    progs = sorted({PROGRAMS[k] for k in keys if k in PROGRAMS})
    return {"sig": tx["transaction"]["signatures"][0], "slot": tx["slot"], "t": tx.get("blockTime"), "fee": meta.get("fee", 0),
            "signer": keys[0] == w, "sol": sol, "wsol": wsol, "n_tok": len(tok), "tok": json.dumps(tok), "progs": ",".join(progs)}


def main() -> None:
    (OUT / "dec").mkdir(parents=True, exist_ok=True)
    meter = Meter(OUT / "meter.json")
    h = Helius(meter)
    st_f = OUT / "dec_state.json"
    state = json.loads(st_f.read_text()) if st_f.exists() else {}
    t0 = time.time()
    for w in WALLETS:
        s = state.get(w, {"token": None, "done": False, "n": 0, "part": 0})
        while not s["done"]:
            if meter.state["credits"] >= CAP:
                print("credit cap reached", meter.state["credits"], flush=True); meter.save(); st_f.write_text(json.dumps(state)); return
            page = h.transactions_page(w, "dec", gte=T0, lte=T1 - 1, status="succeeded", limit=1000, token=s["token"])
            rows = [r for r in (reduce(tx, w) for tx in (page.get("data") or [])) if r]
            if rows:
                pd.DataFrame(rows).to_parquet(OUT / "dec" / f"{w}_{s['part']:05d}.parquet", index=False)
                s["part"] += 1; s["n"] += len(rows)
            s["token"] = page.get("paginationToken")
            s["done"] = not s["token"] or not page.get("data")
            state[w] = s; st_f.write_text(json.dumps(state)); meter.save()
        print(w[:8], "txs", s["n"], "credits", meter.state["credits"], f"{time.time() - t0:.0f}s", flush=True)
    print("done credits", meter.state["credits"])


if __name__ == "__main__":
    main()
