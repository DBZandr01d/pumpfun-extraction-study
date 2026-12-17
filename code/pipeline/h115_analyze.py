"""H115 step 5: clusters, archetypes, scale-up, bootstrap, concentration (PREREG_H115 §4-§9).

  python h115_analyze.py [--no-fingerprint]

Reads ./raw/bot_extraction/{ledger, mints, edges_local, rpc.jsonl, failed, agent, frame}. Writes
clusters.parquet / cluster_table.parquet there and docs/research/bot_extraction/results/h115*.json|csv.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse

OUT = pathlib.Path("./raw/bot_extraction")
RES = pathlib.Path("./docs/research/bot_extraction/results")
SOLUSD = pathlib.Path("./raw/store/solusd.json")
DRAWS = 2000
BOTS = ("arb", "sniper", "copy_trader", "momentum_scalper")
ORDER = ["creator_linked_bundler", "arb", "sniper", "copy_trader", "momentum_scalper", "other", "small_unlabelled"]
SHARED_MAX = 20


class UF:
    def __init__(self) -> None:
        self.p: dict[str, str] = {}

    def find(self, x: str) -> str:
        p = self.p
        p.setdefault(x, x)
        r = x
        while p[r] != r:
            r = p[r]
        while p[x] != r:
            p[x], x = r, p[x]
        return r

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def rpc_edges() -> tuple[pd.DataFrame, dict]:
    f = OUT / "rpc.jsonl"
    if not f.exists():
        return pd.DataFrame(columns=["a", "b", "n", "kind"]), {"wallets": 0}
    recs = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    fund = pd.DataFrame([(r["user"], r["funder"]) for r in recs if r.get("funder")], columns=["a", "b"])
    sw = pd.DataFrame([(r["user"], d) for r in recs for d in r.get("sweep_dests", {})], columns=["a", "b"])
    out = []
    info = {"wallets": len(recs), "history_reached": sum(r["history_reached"] for r in recs), "funder_found": int(len(fund)), "wallets_with_sweep_dest": int(sw["a"].nunique()) if len(sw) else 0}
    sf = OUT / "services.json"
    services = {k for k, v in json.loads(sf.read_text()).items() if v.get("service")} if sf.exists() else set()
    info["services_checked"] = len(json.loads(sf.read_text())) if sf.exists() else 0
    for df, kind in ((fund, "F2_funder"), (sw, "S2_sol_sweep")):
        if df.empty:
            continue
        info[f"{kind}_high_volume_dropped"] = int(df["b"].isin(services).sum())
        df = df[~df["b"].isin(services)]
        deg = df.groupby("b")["a"].nunique()
        info[f"{kind}_services_dropped"] = int((deg > SHARED_MAX).sum())
        df = df[df["b"].map(deg) <= SHARED_MAX]
        out.append(df.assign(n=1, kind=kind))
    E = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["a", "b", "n", "kind"])
    return E, info


def footprint(L: pd.DataFrame, M: pd.DataFrame) -> pd.DataFrame:
    """Cluster-level footprint from pooled pair rows (L has a `cluster` column)."""
    g = L.groupby("cluster")
    F = pd.DataFrame({"launches": g["mint"].nunique(), "wallets": g["user"].nunique(), "pairs": g.size()})
    F["dt_p50"] = L[L["dt_slots"].notna()].groupby("cluster")["dt_slots"].median()
    F["hold_p50"] = L[L["hold_slots"].notna()].groupby("cluster")["hold_slots"].median()
    F["create_slot_share"] = L.groupby("cluster")["in_create_slot"].mean()
    per_launch_creator = L.groupby(["cluster", "mint"])["is_creator"].any()
    F["creator_share"] = per_launch_creator.groupby("cluster").mean()
    F["unbought_token_share"] = g["unbought_tok"].sum() / g["tok_out"].sum().replace(0, np.nan)
    F["amm_share"] = g["n_amm"].sum() / (g["n_buys"].sum() + g["n_sells"].sum()).replace(0, np.nan)
    F["roundtrip_1slot_share"] = L[L["n_buys"] > 0].groupby("cluster")["roundtrip_1slot"].mean()
    t = L["mint"].map(M["block_time"])
    span = (t.groupby(L["cluster"]).max() - t.groupby(L["cluster"]).min()) / 86400 + 1
    lw = L.drop_duplicates(["cluster", "mint"]); lw = lw.assign(w=lw["mint"].map(M["w"]))
    F["scaled_launches"] = lw.groupby("cluster")["w"].sum()
    F["launches_per_day"] = F["scaled_launches"] / span
    F["active_span_days"] = span
    cr = L.drop_duplicates(["cluster", "mint"]).assign(creator=lambda d: d["mint"].map(M["creator"]))
    vc = cr.groupby(["cluster", "creator"]).size()
    top = vc.groupby("cluster").max()
    F["top_creator_n"] = top; F["top_creator_share"] = top / F["launches"]
    return F


def partners_and_leaders(L: pd.DataFrame, F: pd.DataFrame) -> pd.DataFrame:
    big = set(F.index[F["launches"] >= 20])
    # recurring Create-slot partner: another cluster in the Create slot of the same launches on >= 3 sampled launches
    cs = L[L["in_create_slot"]].drop_duplicates(["cluster", "mint"])[["cluster", "mint"]]
    pp = cs.merge(cs, on="mint"); pp = pp[pp["cluster_x"] != pp["cluster_y"]]
    part = pp.groupby(["cluster_x", "cluster_y"]).size().groupby("cluster_x").max()
    F["bundle_partner_launches"] = part.reindex(F.index).fillna(0)
    # leaders: first buy 1-2 slots before mine on the same launch, among clusters with >= 20 launches
    fb = L[L["cluster"].isin(big) & L["first_buy_slot"].notna()].groupby(["cluster", "mint"])["first_buy_slot"].min().reset_index()
    parts = []
    for d in (1, 2):
        left = fb.rename(columns={"cluster": "cluster_m"}).assign(key=lambda x: x["first_buy_slot"] - d)
        right = fb.rename(columns={"cluster": "cluster_l", "first_buy_slot": "key"})
        parts.append(left.merge(right, on=["mint", "key"])[["cluster_m", "cluster_l", "mint"]])
    j = pd.concat(parts, ignore_index=True)
    j = j[j["cluster_m"] != j["cluster_l"]].drop_duplicates()
    lc = j.groupby(["cluster_m", "cluster_l"]).size()
    best = lc.groupby("cluster_m").max()
    who = lc.groupby("cluster_m").idxmax().map(lambda t: t[1]) if len(lc) else pd.Series(dtype=object)
    F["leader_share"] = (best / F["launches"]).reindex(F.index).fillna(0)
    F["leader"] = who.reindex(F.index)
    return F


def classify(r: pd.Series) -> str:
    if r["launches"] < 5:
        return "small_unlabelled"
    if (r["creator_share"] >= 0.05 or (r["create_slot_share"] >= 0.3 and r["bundle_partner_launches"] >= 3)
            or (r["top_creator_share"] >= 0.5 and r["top_creator_n"] >= 5 and r["dt_p50"] <= 2) or (r["unbought_token_share"] or 0) >= 0.2):
        return "creator_linked_bundler"
    if (r["roundtrip_1slot_share"] or 0) >= 0.5:
        return "arb"
    if r["dt_p50"] <= 2:
        return "sniper"
    if r["launches"] >= 20 and r["leader_share"] >= 0.4 and r["dt_p50"] > 2:
        return "copy_trader"
    if 3 <= r["dt_p50"] <= 150 and r["hold_p50"] <= 300 and r["launches_per_day"] >= 20:
        return "momentum_scalper"
    return "other"


def h(x: str) -> int:
    return int(hashlib.sha256(("H115" + x).encode()).hexdigest()[:8], 16)


def topk_share(v: np.ndarray, ks=(1, 10, 100)) -> dict:
    pos = np.clip(v, 0, None).sum()
    s = np.sort(v)[::-1]
    return {f"top{k}": float(s[:k].sum() / pos) if pos > 0 else np.nan for k in ks}


def main(no_fp: bool) -> None:
    t0 = time.time()
    tag = "_nofp" if no_fp else ""
    RES.mkdir(parents=True, exist_ok=True)
    L = pd.read_parquet(OUT / "ledger.parquet")
    # D1: the headline uses joint liquidation (each launch's residual sold together, pro rata); the pre-registered
    # "each position alone" figure is kept as net_alone. Alone does not add up (all traders > 0 SOL).
    L["net_alone"] = L["net"]; L["net"] = L["net_joint"]
    M = pd.read_parquet(OUT / "mints.parquet").set_index("mint")
    frame = json.loads((OUT / "frame.json").read_text())
    El = pd.read_parquet(OUT / "edges_local.parquet")
    if no_fp:
        El = El[El["kind"] != "B_cofiring"]
    Er, rpc_info = rpc_edges()
    E = pd.concat([El, Er], ignore_index=True)
    uf = UF()
    for a, b in zip(E["a"], E["b"]):
        uf.union(a, b)
    users = L["user"].unique()
    cmap = pd.Series({u: uf.find(u) for u in users})
    L["cluster"] = L["user"].map(cmap)
    sizes = L.groupby("cluster")["user"].nunique()
    print("clusters", len(sizes), "multi-wallet", int((sizes > 1).sum()), "largest", int(sizes.max()), f"{time.time() - t0:.0f}s", flush=True)
    F = footprint(L, M)
    F = partners_and_leaders(L, F)
    F["archetype"] = F.apply(classify, axis=1)
    # money: sample and scaled (SOL, USD)
    close = json.loads(SOLUSD.read_text())["close"]
    L["w"] = L["mint"].map(M["w"]); L["usd"] = L["mint"].map(M["day"]).map(close).astype(float)
    money = ["net", "net_alone", "net_joint", "realized", "net_mark", "net_rawtip", "net_raw", "sol_in", "sol_out", "fee_paid", "prio", "basefee", "tip_clean", "tip_raw"]
    for c in money:
        F["s_" + c] = (L[c] * L["w"]).groupby(L["cluster"]).sum()
    F["s_net_usd"] = (L["net"] * L["w"] * L["usd"]).groupby(L["cluster"]).sum()
    F["sample_net"] = L.groupby("cluster")["net"].sum()
    F["is_bot"] = F["archetype"].isin(BOTS)
    F.to_parquet(OUT / f"cluster_table{tag}.parquet")
    L[["user", "cluster"]].drop_duplicates().merge(F[["archetype"]], left_on="cluster", right_index=True).to_parquet(OUT / f"clusters{tag}.parquet", index=False)
    # bootstrap matrix: clusters x launches (scaled net)
    launches = M.index.to_numpy(); lidx = pd.Series(np.arange(len(launches)), index=launches)
    cl = F.index.to_numpy(); cidx = pd.Series(np.arange(len(cl)), index=cl)
    pc = L.groupby(["cluster", "mint"])["net"].sum().reset_index()
    X = sparse.csr_matrix(((pc["net"] * pc["mint"].map(M["w"])).to_numpy(), (pc["cluster"].map(cidx).to_numpy(), pc["mint"].map(lidx).to_numpy())), shape=(len(cl), len(launches)))
    pl = L.assign(sn=L["net"] * L["w"], su=L["net"] * L["w"] * L["usd"], si=L["sol_in"] * L["w"], fe=L["fee_paid"] * L["w"], co=(L["prio"] + L["basefee"] + L["tip_clean"]) * L["w"], sj=L["net_alone"] * L["w"], sr=L["realized"] * L["w"]).groupby("mint")[["sn", "su", "si", "fe", "co", "sj", "sr"]].sum().reindex(launches).fillna(0).to_numpy()
    months = M["month"].to_numpy()
    rng = np.random.default_rng(115)
    arch = F["archetype"].to_numpy(); bot = F["is_bot"].to_numpy()
    groups = {a: arch == a for a in ORDER}
    top20 = F.sort_values("s_net", ascending=False).head(20).index
    topbots = F[F["is_bot"]].sort_values("s_net", ascending=False).head(20).index
    topbots20 = F[F["is_bot"] & (F["launches"] >= 20)].sort_values("s_net", ascending=False).head(20).index
    listed = list(dict.fromkeys(list(top20) + list(topbots) + list(topbots20)))
    t20 = cidx[listed].to_numpy()
    boots = {"arch": {a: [] for a in ORDER}, "bots": [], "eco": [], "top": [], "t20": [], "arch_pos": {a: [] for a in ORDER}}
    idx_by_m = {m: np.where(months == m)[0] for m in np.unique(months)}
    for d in range(DRAWS):
        c = np.zeros(len(launches))
        for m, ix in idx_by_m.items():
            c += np.bincount(rng.choice(ix, size=len(ix), replace=True), minlength=len(launches))
        v = X @ c
        for a in ORDER:
            boots["arch"][a].append(v[groups[a]].sum()); boots["arch_pos"][a].append(np.clip(v[groups[a]], 0, None).sum())
        boots["bots"].append(v[bot].sum())
        boots["top"].append(list(topk_share(v[bot]).values()) + list(topk_share(v[~groups["small_unlabelled"]]).values()))
        boots["eco"].append(c @ pl)
        boots["t20"].append(v[t20])
    ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    # point estimates
    arch_tab = F.groupby("archetype").agg(clusters=("launches", "size"), wallets=("wallets", "sum"), sampled_pairs=("pairs", "sum"), net_sol=("s_net", "sum"), net_usd=("s_net_usd", "sum"),
                                          positive_clusters=("s_net", lambda s: int((s > 0).sum())), pos_sum=("s_net", lambda s: float(s[s > 0].sum())), neg_sum=("s_net", lambda s: float(s[s < 0].sum())),
                                          net_alone=("s_net_alone", "sum"), realized=("s_realized", "sum"), net_mark=("s_net_mark", "sum"), net_rawtip=("s_net_rawtip", "sum"), net_unguarded=("s_net_raw", "sum"),
                                          sol_in=("s_sol_in", "sum"), fees=("s_fee_paid", "sum"), priority=("s_prio", "sum"), basefee=("s_basefee", "sum"), tips=("s_tip_clean", "sum")).reindex(ORDER)
    arch_tab["net_sol_ci"] = [ci(boots["arch"][a]) for a in ORDER]
    arch_tab["pos_sum_ci"] = [ci(boots["arch_pos"][a]) for a in ORDER]
    arch_tab["share_positive"] = arch_tab["positive_clusters"] / arch_tab["clusters"]
    arch_tab["return_on_spent"] = arch_tab["net_sol"] / arch_tab["sol_in"]
    vb = F.loc[F["is_bot"], "s_net"].to_numpy(); vall = F.loc[F["archetype"] != "small_unlabelled", "s_net"].to_numpy()
    tb = np.array(boots["top"])
    conc = {"bots_in_sample": topk_share(vb), "labelled_all_in_sample": topk_share(vall),
            "bots_ci": {k: ci(tb[:, i]) for i, k in enumerate(("top1", "top10", "top100"))},
            "labelled_all_ci": {k: ci(tb[:, 3 + i]) for i, k in enumerate(("top1", "top10", "top100"))},
            "bot_clusters": int(F["is_bot"].sum()), "bot_clusters_positive": int((F["is_bot"] & (F["s_net"] > 0)).sum()), "bot_positive_sum": float(np.clip(vb, 0, None).sum())}
    # split-half (winner's curse)
    half = np.array([h(m) % 2 for m in launches])
    shares = {"top1": [], "top10": [], "top100": []}
    botcl = F.index[F["is_bot"]]
    for a_half in (0, 1):
        va = np.asarray(X[cidx[botcl].to_numpy()][:, half == a_half].sum(axis=1)).ravel()
        vb_ = np.asarray(X[cidx[botcl].to_numpy()][:, half != a_half].sum(axis=1)).ravel()
        order = np.argsort(-va); pos = np.clip(vb_, 0, None).sum()
        for k in (1, 10, 100):
            shares[f"top{k}"].append(float(vb_[order[:k]].sum() / pos))
            shares.setdefault(f"top{k}_sol_ranking_half_x2", []).append(float(2 * va[order[:k]].sum()))
            shares.setdefault(f"top{k}_sol_other_half_x2", []).append(float(2 * vb_[order[:k]].sum()))
        ge20 = F.loc[botcl, "launches"].to_numpy() >= 20
        shares.setdefault("ge20_positive_both_halves", []).append(float(((va > 0) & (vb_ > 0))[ge20].mean()))
        shares.setdefault("ge20_positive_ranking_half", []).append(float((va > 0)[ge20].mean()))
    conc["bots_split_half"] = {k: float(np.mean(v)) for k, v in shares.items()}
    conc["bot_clusters_ge20_launches"] = int((F["is_bot"] & (F["launches"] >= 20)).sum())
    conc["bots_split_half_each"] = shares
    eco_b = np.array(boots["eco"])
    eco = {"all_traders_net_sol": float(pl[:, 0].sum()), "all_traders_net_sol_ci": ci(eco_b[:, 0]), "all_traders_net_usd": float(pl[:, 1].sum()), "all_traders_net_usd_ci": ci(eco_b[:, 1]),
           "sol_spent": float(pl[:, 2].sum()), "sol_spent_ci": ci(eco_b[:, 2]), "curve_pool_fees": float(pl[:, 3].sum()), "curve_pool_fees_ci": ci(eco_b[:, 3]),
           "priority_base_tips": float(pl[:, 4].sum()), "priority_base_tips_ci": ci(eco_b[:, 4]),
           "all_traders_net_alone_sol": float(pl[:, 5].sum()), "all_traders_net_alone_sol_ci": ci(eco_b[:, 5]), "all_traders_realized_sol": float(pl[:, 6].sum()), "all_traders_realized_sol_ci": ci(eco_b[:, 6]), "bots_net_sol": float(vb.sum()), "bots_net_sol_ci": ci(boots["bots"]),
           "bots_net_usd": float(F.loc[F["is_bot"], "s_net_usd"].sum()), "wallets": int(L["user"].nunique()), "clusters": int(len(F)), "frame_N": frame["frame_N"]}
    agent = json.loads((OUT / "agent.json").read_text())
    wmean = float(M["w"].mean())
    eco["mayhem_agent_scaled_net_sol_approx"] = (agent["sol_out"] - agent["sol_in"]) * wmean
    # extrapolation to the whole store window
    ratio = frame["universe_sol_launches"] / frame["frame_N"]
    eco["extrapolation_whole_window"] = {"factor": ratio, "all_traders_net_sol": eco["all_traders_net_sol"] * ratio, "bots_net_sol": eco["bots_net_sol"] * ratio,
                                         "bots_net_sol_ci": [x * ratio for x in eco["bots_net_sol_ci"]], "creator_linked_net_sol": float(arch_tab.loc["creator_linked_bundler", "net_sol"]) * ratio}
    # top clusters
    T20 = F.loc[top20].copy()
    t20b = np.array(boots["t20"])
    pos_in = {c: i for i, c in enumerate(listed)}
    T20["net_ci"] = [ci(t20b[:, pos_in[c]]) for c in top20]
    members = L.groupby("cluster")["user"].unique()
    T20["members"] = [", ".join(sorted(u[:8] + "…" for u in members[c][:5])) + (f" (+{len(members[c]) - 5})" if len(members[c]) > 5 else "") for c in top20]
    TB = F.loc[topbots].copy()
    TB["members"] = [", ".join(sorted(u[:8] + "…" for u in members[c][:5])) + (f" (+{len(members[c]) - 5})" if len(members[c]) > 5 else "") for c in topbots]
    TB["cluster_key"] = [c[:8] + "…" for c in topbots]
    cols = ["archetype", "wallets", "launches", "scaled_launches", "dt_p50", "hold_p50", "launches_per_day", "s_net", "s_net_usd", "s_net_alone", "s_realized", "s_net_mark", "s_net_rawtip", "s_net_raw",
            "s_sol_in", "s_fee_paid", "s_prio", "s_basefee", "s_tip_clean", "members"]
    T20[cols + ["net_ci"]].to_csv(RES / f"h115_top20_all{tag}.csv")
    TB[cols].to_csv(RES / f"h115_top20_bots{tag}.csv")
    TB["net_ci"] = [ci(t20b[:, pos_in[c]]) for c in topbots]
    TB20 = F.loc[topbots20].copy()
    TB20["members"] = [", ".join(sorted(u[:8] + "…" for u in members[c][:5])) + (f" (+{len(members[c]) - 5})" if len(members[c]) > 5 else "") for c in topbots20]
    TB20["cluster_key"] = [c[:8] + "…" for c in topbots20]
    TB20["net_ci"] = [ci(t20b[:, pos_in[c]]) for c in topbots20]
    TB20[cols + ["net_ci"]].to_csv(RES / f"h115_top20_bots_ge20{tag}.csv")
    # descriptive: where each archetype's money comes from, by position type
    L["ptype"] = np.select([L["is_creator"], (L["tok_out"] > 0) & (L["unbought_tok"] >= 0.5 * L["tok_out"])], ["creator_own", "received_supply_dump"], "traded")
    L["archetype"] = L["cluster"].map(F["archetype"])
    decomp = (L["net"] * L["w"]).groupby([L["archetype"], L["ptype"]]).sum().unstack(fill_value=0.0)
    # failed-tx adjustment (status-any launches only)
    Fw = pd.read_parquet(OUT / "failed.parquet")
    anyl = set(M.index[M["status"] == "any"])
    La = L[L["mint"].isin(anyl)]
    landed_cost = (La["prio"] + La["basefee"] + La["tip_clean"]).groupby(La["cluster"]).sum()
    sig_cluster = pd.Series(cmap)
    Fw["cluster"] = Fw["signer"].map(sig_cluster).fillna(Fw["signer"].map(lambda s: uf.find(s) if s in uf.p else None))
    fail_by_arch = Fw.dropna(subset=["cluster"]).assign(archetype=lambda d: d["cluster"].map(F["archetype"])).groupby("archetype")["failed_fee"].sum()
    land_by_arch = landed_cost.groupby(F["archetype"]).sum()
    failed = pd.DataFrame({"failed_fee_sol_sample": fail_by_arch, "landed_cost_sol_sample": land_by_arch}).reindex(ORDER)
    failed["ratio"] = failed["failed_fee_sol_sample"] / failed["landed_cost_sol_sample"]
    landed_scaled = arch_tab["priority"] + arch_tab["basefee"] + arch_tab["tips"]
    failed["adjustment_scaled_sol"] = -(failed["ratio"].fillna(0) * landed_scaled)
    failed_unmapped = float(Fw.loc[Fw["cluster"].isna(), "failed_fee"].sum())
    out = {"tag": tag, "rpc": rpc_info, "edges": E["kind"].value_counts().to_dict(), "cluster_sizes": {"clusters": int(len(F)), "multi_wallet": int((F["wallets"] > 1).sum()), "largest": int(F["wallets"].max()),
           "size_hist": F["wallets"].clip(upper=50).value_counts().sort_index().to_dict()},
           "archetypes": json.loads(arch_tab.to_json(orient="index")), "position_types": json.loads(decomp.to_json(orient="index")),
           "hubs_and_relayers": json.loads((OUT / "relayers.json").read_text()), "concentration": conc, "ecosystem": eco,
           "failed_tx": {"launches_status_any": len(anyl), "by_archetype": json.loads(failed.to_json(orient="index")), "failed_fee_unmapped_sol_sample": failed_unmapped},
           "top20_bots": json.loads(TB[cols + ["net_ci", "cluster_key"]].to_json(orient="index")),
           "top20_bots_ge20_launches": json.loads(TB20[cols + ["net_ci", "cluster_key"]].to_json(orient="index")), "top20_all": json.loads(T20[cols + ["net_ci"]].to_json(orient="index")),
           "seconds": round(time.time() - t0)}
    (RES / f"h115_results{tag}.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: out[k] for k in ("edges", "cluster_sizes", "rpc")}, indent=1, default=str))
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main("--no-fingerprint" in sys.argv)
