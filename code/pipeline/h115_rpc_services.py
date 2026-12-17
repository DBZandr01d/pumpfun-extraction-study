"""H115 step 4b (PREREG A4): flag funders and sweep destinations that are high-volume services.

  python h115_rpc_services.py

One getSignaturesForAddress (newest 1,000) per distinct funder / sweep destination in rpc.jsonl; a span < 24 h (or a full
page) marks a service. Writes services.json {address: {"span_h", "n", "service"}}; resumable. Counts toward the 20,000 cap.
"""
from __future__ import annotations

import json
import pathlib

from h115_rpc import CREDITS_PER_CALL, OUT, Rpc


def main() -> None:
    recs = [json.loads(x) for x in (OUT / "rpc.jsonl").read_text().splitlines() if x.strip()]
    addrs = sorted({r["funder"] for r in recs if r.get("funder")} | {d for r in recs for d in r.get("sweep_dests", {})})
    f = OUT / "services.json"
    done = json.loads(f.read_text()) if f.exists() else {}
    meter_f = OUT / "rpc_meter.json"
    meter = json.loads(meter_f.read_text())
    rpc = Rpc(); rpc.n = meter["requests"]; rpc.helius_calls = meter.get("helius_calls", 0)
    for a in addrs:
        if a in done or rpc.capped():
            continue
        res = rpc.call("getSignaturesForAddress", [a, {"limit": 1000}])
        if res is None:
            done[a] = {"span_h": None, "n": None, "service": None}
        else:
            ts = [s.get("blockTime") for s in res if s.get("blockTime")]
            span = (max(ts) - min(ts)) / 3600 if len(ts) > 1 else None
            done[a] = {"span_h": span, "n": len(res), "service": bool(len(res) == 1000 and span is not None and span < 24)}
        f.write_text(json.dumps(done, indent=0))
    meter["requests"] = rpc.n; meter["services_checked"] = len(done); meter["helius_calls"] = rpc.helius_calls; meter["helius_credits_est"] = rpc.helius_calls * CREDITS_PER_CALL
    meter_f.write_text(json.dumps(meter))
    n_s = sum(1 for v in done.values() if v["service"])
    print("addresses", len(addrs), "checked", len(done), "services", n_s, "requests", rpc.n)


if __name__ == "__main__":
    main()
