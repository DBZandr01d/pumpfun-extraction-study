"""H115 step 3: local cluster edges (PREREG_H115 §5: F1 fee payer, S1 token sweep, B co-firing fingerprint) and the list
of wallets for the free-RPC funder / sweep lookups (F2, S2).

  python h115_edges.py

Writes ./raw/bot_extraction/{edges_local.parquet, rpc_targets.parquet, relayers.json}.
Only wallets with >= 3 sampled launches take part in edges. The RPC list is the top 300 wallets by |sample net| and the
top 300 by scaled net (selection only; no cluster or archetype figure is computed here).
"""
from __future__ import annotations

import json
import pathlib
import time

import numpy as np
import pandas as pd

OUT = pathlib.Path("./raw/bot_extraction")
AGENT = "BwWK17cbHxwWBKZkUYvzxLcNQ1YVyaFezduWbtm2de6s"
KINDS = ("trade", "post_complete", "amm_buy", "amm_sell")
RELAYER_USERS = 200
RELAYER_SPREAD_USERS = 20
RELAYER_SPREAD_UPL = 2.0
HUB_SIGNERS = 20


def main() -> None:
    t0 = time.time()
    L = pd.read_parquet(OUT / "ledger.parquet")
    M = pd.read_parquet(OUT / "mints.parquet").set_index("mint")
    nl = L.groupby("user")["mint"].nunique()
    active = set(nl[nl >= 3].index)
    print("wallets", len(nl), "with >= 3 launches", len(active), flush=True)
    edges = []
    # F1: fee payer
    R = pd.read_parquet(OUT / "rows.parquet", columns=["mint", "kind", "ok", "user", "signer", "priority", "side", "quote"])
    R = R[R["ok"].astype(bool) & R["kind"].isin(KINDS) & (R["user"] != AGENT) & (R["signer"] != R["user"])]
    pay = R.groupby("signer")["user"].nunique()
    upl = R.groupby(["signer", "mint"])["user"].nunique().groupby("signer").mean()
    # A3: a payer spread one user per launch over many users is a platform relayer, not an operator
    relayers = pay[(pay >= RELAYER_USERS) | ((pay >= RELAYER_SPREAD_USERS) & (upl.reindex(pay.index) <= RELAYER_SPREAD_UPL))]
    # A3: a `user` whose trades are signed by >= 20 other signers is a shared program account (vault), not an operator
    hubs = R.groupby("user")["signer"].nunique()
    hubs = hubs[hubs >= HUB_SIGNERS]
    f1 = R[~R["signer"].isin(relayers.index) & ~R["user"].isin(hubs.index) & R["user"].isin(active)].groupby(["user", "signer"]).agg(n=("mint", "nunique")).reset_index()
    f1 = f1.rename(columns={"user": "a", "signer": "b"}).assign(kind="F1_fee_payer")
    edges.append(f1)
    (OUT / "relayers.json").write_text(json.dumps({"relayers": {k: int(v) for k, v in relayers.sort_values(ascending=False).items()},
                                                   "hub_users": {k: int(v) for k, v in hubs.sort_values(ascending=False).items()}}, indent=1))
    print("hub users", len(hubs), hubs.sort_values(ascending=False).head(5).to_dict(), flush=True)
    print("F1 edges", len(f1), "relayers", len(relayers), f"{time.time() - t0:.0f}s", flush=True)
    # S1: token sweep. B sells >= 90 % tokens it never bought; A's residual equals B's sold amount within 0.5 %.
    La = L[L["user"].isin(active)]
    sellers = La[(La["tok_out"] > 0) & (La["unbought_tok"] >= 0.9 * La["tok_out"])][["mint", "user", "tok_out"]]
    holders = La[La["resid"] > 0][["mint", "user", "resid"]]
    j = sellers.merge(holders, on="mint", suffixes=("_b", "_a"))
    j = j[(j["user_a"] != j["user_b"]) & ((j["resid"] - j["tok_out"]).abs() <= 0.005 * j["tok_out"])]
    s1 = j.groupby(["user_a", "user_b"])["mint"].nunique().rename("n").reset_index()
    s1 = s1[s1["n"] >= 2].rename(columns={"user_a": "a", "user_b": "b"}).assign(kind="S1_token_sweep")
    edges.append(s1)
    print("S1 edges", len(s1), f"{time.time() - t0:.0f}s", flush=True)
    # B: co-firing fingerprint
    B5 = set(nl[nl >= 5].index)
    fb = L[L["user"].isin(B5) & L["first_buy_slot"].notna()][["mint", "user", "first_buy_slot", "first_buy_prio", "first_buy_quote"]]
    modal_prio = fb.groupby("user")["first_buy_prio"].agg(lambda s: s.value_counts().index[0])
    modal_clip = fb.groupby("user")["first_buy_quote"].agg(lambda s: s.round(4).value_counts().index[0])
    pairs = []
    for (_, _), g in fb.groupby(["mint", "first_buy_slot"], sort=False):
        u = g["user"].to_numpy()
        if len(u) < 2:
            continue
        u = np.sort(u)
        ii, jj = np.triu_indices(len(u), 1)
        pairs.append(pd.DataFrame({"a": u[ii], "b": u[jj]}))
    P = pd.concat(pairs, ignore_index=True).value_counts().rename("n").reset_index() if pairs else pd.DataFrame(columns=["a", "b", "n"])
    P = P[P["n"] >= 5]
    same_prio = P["a"].map(modal_prio).to_numpy() == P["b"].map(modal_prio).to_numpy()
    ca, cb = P["a"].map(modal_clip).to_numpy(float), P["b"].map(modal_clip).to_numpy(float)
    same_clip = np.abs(ca - cb) <= 0.01 * np.maximum(np.maximum(ca, cb), 1e-9)
    bf = P[same_prio & same_clip].assign(kind="B_cofiring")
    edges.append(bf[["a", "b", "n", "kind"]])
    print("co-firing pairs >= 5 launches", len(P), "fingerprint edges", len(bf), f"{time.time() - t0:.0f}s", flush=True)
    E = pd.concat(edges, ignore_index=True)
    E.to_parquet(OUT / "edges_local.parquet", index=False)
    # RPC targets: selection by sample net (scaled = weighted)
    L["w"] = L["mint"].map(M["w"])
    W = L.groupby("user").agg(net=("net", "sum"), wnet=("net", lambda s: 0.0), launches=("mint", "nunique"))
    W["wnet"] = (L["net"] * L["w"]).groupby(L["user"]).sum()
    top_abs = W["net"].abs().sort_values(ascending=False).head(300).index
    top_w = W["wnet"].sort_values(ascending=False).head(300).index
    tg = pd.DataFrame({"user": list(dict.fromkeys(list(top_w) + list(top_abs)))})
    tg["by_scaled_net"] = tg["user"].isin(top_w); tg["by_abs_net"] = tg["user"].isin(top_abs)
    tg["rank"] = np.arange(len(tg))
    tg.to_parquet(OUT / "rpc_targets.parquet", index=False)
    print("rpc targets", len(tg), "edges by kind", E["kind"].value_counts().to_dict())


if __name__ == "__main__":
    main()
