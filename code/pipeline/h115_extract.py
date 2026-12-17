"""H115 step 1: regenerate the H37 baseline draw and copy its tape rows to one compact file. No P&L is computed here.

  python h115_extract.py

Baseline (records.py): the 15,000 SOL-quoted launches of the non-burn-in frame (2026-05-31 -> 10-30) with the lowest
sha256("H37base" + mint). Writes ./raw/bot_extraction/{baseline.parquet, rows.parquet, frame.json}.
"""
from __future__ import annotations

import glob
import hashlib
import json
import pathlib
import time

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

D = pathlib.Path("./raw")
OUT = D / "bot_extraction"
COLS = ["mint", "slot", "tx_index", "seq", "block_time", "kind", "venue", "side", "ok", "signer", "user", "quote", "base", "q_res", "b_res",
        "fee_bps", "fee_paid", "priority", "tip", "mayhem", "ix_name", "err"]


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    r = pd.read_parquet(D / "pumpfun" / "records.parquet", columns=["mint", "block_time", "period", "non_sol", "creator", "mayhem"])
    frame = r[~r["non_sol"] & (r["period"] != "burnin")].copy()
    base = sorted(frame["mint"], key=lambda m: sha("H37base" + m))[:15000]
    B = frame[frame["mint"].isin(set(base))].copy()
    logs = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(D / "pumpfun" / "tapes" / "log-*.parquet")))], ignore_index=True)
    logs = logs.drop_duplicates("mint", keep="last").set_index("mint")
    B["has_tape"] = B["mint"].isin(logs.index)
    B["status"] = B["mint"].map(logs["status"])
    B["month"] = pd.to_datetime(B["block_time"], unit="s").dt.strftime("%Y-%m")
    B.to_parquet(OUT / "baseline.parquet", index=False)
    fm = pd.to_datetime(frame["block_time"], unit="s").dt.strftime("%Y-%m").value_counts().sort_index()
    # whole store window launch counts (SOL-quoted), for the pro-rata extrapolation
    u = []
    for f in sorted((D / "pumpfun" / "universe").glob("20*.parquet")):
        tb = pq.read_table(f, columns=["mint", "block_time", "non_sol"]).to_pandas()
        u.append(tb[~tb["non_sol"].astype(bool)])
    U = pd.concat(u).drop_duplicates("mint")
    day = pd.to_datetime(U["block_time"], unit="s").dt.strftime("%Y-%m-%d")
    meta = {"frame_N": int(len(frame)), "frame_by_month": fm.to_dict(), "sample": int(len(B)), "sample_with_tape": int(B["has_tape"].sum()),
            "sample_status_any": int((B["status"] == "any").sum()), "universe_sol_launches": int(len(U)), "universe_first_day": day.min(), "universe_last_day": day.max(),
            "universe_sol_by_month": day.str[:7].value_counts().sort_index().to_dict()}
    (OUT / "frame.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1), flush=True)
    vs = pa.array(sorted(B.loc[B["has_tape"], "mint"]))
    w = None
    n = 0
    for p in sorted((D / "pumpfun" / "tapes").glob("part-*.parquet")):
        tb = pq.read_table(p, columns=COLS)
        tb = tb.filter(pc.is_in(tb["mint"], value_set=vs))
        if tb.num_rows:
            if w is None:
                w = pq.ParquetWriter(OUT / "rows.parquet", tb.schema, compression="zstd")
            w.write_table(tb.cast(w.schema))
            n += tb.num_rows
        print(p.name, tb.num_rows, n, f"{time.time() - t0:.0f}s", flush=True)
    w.close()
    print("rows", n, "mints", len(set(pq.read_table(OUT / "rows.parquet", columns=["mint"])["mint"].to_pylist())))


if __name__ == "__main__":
    main()
