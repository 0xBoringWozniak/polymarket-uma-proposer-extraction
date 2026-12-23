"""Build the definitive, zero-false-positive on-chain entity cluster registry combining:
  Tier 1 (Cryptographic Identity): Direct P==W + CREATE2 SafeProxy (getOwners-verified) + MagicProxy
  Tier 2 (Private ERC-20 Fund Flow): fan_in_26h <= 15, usd_tot >= $10,000, verified non-router EOA/Safe
Then fetch all-time Data API v2 trade tapes for any newly added Tier-2 trading wallets.
"""
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "collect"))
from _common import iter_user_trades_v2, rpc_call  # noqa: E402

DATA = ROOT / "data"
TAPES = DATA / "tapes"
TAPES.mkdir(parents=True, exist_ok=True)

# Verified non-entity router/helper contracts that must NEVER bridge unrelated operators
EXCLUDED_CONTRACTS = {
    "0xc417fd8e9661c0d2120b64a04bb3278c17e99db1",  # 210B helper contract touched by 15 proposers
    "0xa1200000d0002264c9a1698e001292d00e1b00af",  # 62B contract
    "0x73dae2fdf839af5f6bc62890f65a4357937ccf04",  # 18.9KB router/vault contract
}


def fetch_tape(w: str) -> tuple[str, int]:
    w = w.lower()
    out_p = TAPES / f"{w}.parquet"
    if out_p.exists():
        return w, pl.read_parquet(out_p, columns=["ts"]).height
    rows = list(iter_user_trades_v2(w, taker_only=False, limit=500, max_pages=500, min_ts=1751328000))
    if not rows:
        df = pl.DataFrame(schema={
            "wallet": pl.String, "cid": pl.String, "asset": pl.String, "side": pl.String,
            "outcome": pl.String, "price": pl.Float64, "size": pl.Float64, "ts": pl.Int64,
            "tx": pl.String, "title": pl.String, "slug": pl.String,
        })
    else:
        parsed = [{
            "wallet": w,
            "cid": (r.get("condition_id") or r.get("conditionId") or r.get("market") or "").lower(),
            "asset": str(r.get("token_id") or r.get("asset") or ""),
            "side": (r.get("side") or "").upper(),
            "outcome": str(r.get("outcome") or ""),
            "price": float(r.get("price") or 0.0),
            "size": float(r.get("size") or 0.0),
            "ts": int(r.get("timestamp") or 0),
            "tx": (r.get("transaction_hash") or r.get("transactionHash") or "").lower(),
            "title": str(r.get("title") or "")[:200],
            "slug": str(r.get("slug") or ""),
        } for r in rows]
        df = pl.DataFrame(parsed).unique(subset=["tx", "asset", "side", "size", "price", "ts"])
    df.write_parquet(out_p)
    return w, df.height


def main() -> None:
    t0 = time.time()
    lb = pl.read_parquet(DATA / "moov2_proposer_leaderboard.parquet")
    lb_map = {r["proposer"]: r for r in lb.iter_rows(named=True)}
    prop_set = set(lb["proposer"].to_list())

    ch1 = pl.read_parquet(DATA / "ch1_direct_proposer_traders.parquet").filter(pl.col("has_trades"))
    ch2c = pl.read_parquet(DATA / "ch2c_crypto_proxy_census.parquet").filter(pl.col("has_trades"))
    en = pl.read_parquet(DATA / "ch2_proposer_counterparties.parquet")

    # Verify non-trader multi-proposer hubs >= $10k are EOAs/EIP-7702 (not public router contracts)
    cand_edges = en.filter(
        (pl.col("cp_fan_in_26h") >= 0)
        & (pl.col("cp_fan_in_26h") <= 15)
        & (pl.col("usd_tot") >= 10_000.0)
        & (~pl.col("cp").is_in(list(EXCLUDED_CONTRACTS)))
    )
    non_trader_hubs = (
        cand_edges.filter((pl.col("cp_trades_pm") == False) & (pl.col("cp_is_proposer") == False))
        .group_by("cp").agg(deg=pl.col("proposer").n_unique())
        .filter(pl.col("deg") >= 2)["cp"].to_list()
    )
    bad_contracts = set(EXCLUDED_CONTRACTS)
    with httpx.Client(timeout=15.0) as c:
        for h in non_trader_hubs:
            code = rpc_call(c, "eth_getCode", [h, "latest"], retries=2)
            # Allow EOAs (0x) and EIP-7702 (0xef0100...) and Gnosis Safe proxies (short ~173B proxy bytecode)
            if code and len(code) > 2 and not code.startswith("0xef0100") and len(code) > 400:
                bad_contracts.add(h)
                print(f"  Excluded multi-proposer contract hub: {h} ({len(code)//2}B)", flush=True)

    # Union-Find clustering
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    trader_set = set(ch1["addr"].to_list()) | set(ch2c["proxy"].to_list())
    uname_map: dict[str, str] = {}
    for r in ch2c.iter_rows(named=True):
        if r["username"]:
            uname_map[r["proxy"]] = r["username"]
    for r in en.filter(pl.col("cp_trades_pm")).iter_rows(named=True):
        if r["cp_uname"]:
            uname_map[r["cp"]] = r["cp_uname"]

    graph_edges = []

    # Tier 1a: Direct P == W
    for r in ch1.iter_rows(named=True):
        graph_edges.append({"src": r["addr"], "dst": r["addr"], "edge_type": "direct_same_addr", "usd": 0.0})

    # Tier 1b: Cryptographic CREATE2 SafeProxy / MagicProxy
    for r in ch2c.iter_rows(named=True):
        union(r["proposer"], r["proxy"])
        graph_edges.append({"src": r["proposer"], "dst": r["proxy"], "edge_type": f"create2_{r['proxy_type']}", "usd": 0.0})

    # Tier 2: Strict private ERC-20 edges (fan_in <= 15, usd_tot >= $10,000, not bad_contracts, deg <= 12)
    clean_edges = cand_edges.filter(~pl.col("cp").is_in(list(bad_contracts)))
    deg_map = dict(zip(
        clean_edges.group_by("cp").agg(d=pl.col("proposer").n_unique())["cp"].to_list(),
        clean_edges.group_by("cp").agg(d=pl.col("proposer").n_unique())["d"].to_list(),
    ))
    for r in clean_edges.iter_rows(named=True):
        cp = r["cp"]
        if deg_map.get(cp, 0) > 12:
            continue
        union(r["proposer"], cp)
        if r["cp_trades_pm"]:
            trader_set.add(cp)
            etype = "erc20_proposer_trader"
        elif r["cp_is_proposer"]:
            etype = "erc20_proposer_proposer"
        else:
            etype = "erc20_proposer_hub"
        graph_edges.append({"src": r["proposer"], "dst": cp, "edge_type": etype, "usd": round(float(r["usd_tot"]), 2)})

    pl.DataFrame(graph_edges).unique().write_parquet(DATA / "entity_graph_edges.parquet")

    # Assemble clusters
    comps: dict[str, dict[str, set[str]]] = defaultdict(lambda: {"proposers": set(), "traders": set(), "hubs": set()})
    all_nodes = prop_set | trader_set | set(clean_edges["cp"].to_list())
    for x in all_nodes:
        if x in bad_contracts:
            continue
        root = find(x)
        if x in prop_set:
            comps[root]["proposers"].add(x)
        if x in trader_set:
            comps[root]["traders"].add(x)
        if x not in prop_set and x not in trader_set:
            comps[root]["hubs"].add(x)

    # Separate Proposer-Trader clusters vs Proposer-Only multi-address clusters
    pt_list = []
    po_multi = []
    tier1_props = set(ch1["addr"].to_list()) | set(ch2c["proposer"].to_list())
    for c in comps.values():
        if not c["proposers"]:
            continue
        n_props = sum(int(lb_map[p]["n_props"]) for p in c["proposers"])
        gross_rew = sum(float(lb_map[p]["gross_reward_usd"]) for p in c["proposers"])
        n_disp = sum(int(lb_map[p]["n_disputed"]) for p in c["proposers"])
        if c["traders"]:
            names = [uname_map[t] for t in sorted(c["traders"]) if t in uname_map and not uname_map[t].startswith("0x")]
            cname = names[0] if names else sorted(c["traders"])[0][:10]
            has_t1 = any(p in tier1_props for p in c["proposers"])
            ltype = "tier1_crypto" if (has_t1 and len(c["proposers"]) == 1 and len(c["traders"]) == 1) else ("tier1+tier2" if has_t1 else "tier2_erc20")
            pt_list.append({
                "name": cname,
                "link_type": ltype,
                "proposers": sorted(c["proposers"]),
                "traders": sorted(c["traders"]),
                "hubs": sorted(c["hubs"]),
                "moov2_n_props": n_props,
                "moov2_gross_reward_usd": round(gross_rew, 2),
                "moov2_n_disputed": n_disp,
            })
        elif len(c["proposers"]) >= 2:
            po_multi.append({
                "proposers": sorted(c["proposers"]),
                "hubs": sorted(c["hubs"]),
                "moov2_n_props": n_props,
                "moov2_gross_reward_usd": round(gross_rew, 2),
                "moov2_n_disputed": n_disp,
            })

    pt_list.sort(key=lambda x: x["moov2_n_props"], reverse=True)
    po_multi.sort(key=lambda x: x["moov2_n_props"], reverse=True)
    # Deduplicate cluster display names
    seen_names: dict[str, int] = {}
    for c in pt_list:
        base = c["name"]
        if base in seen_names:
            seen_names[base] += 1
            c["name"] = f"{base}_{seen_names[base]}"
        else:
            seen_names[base] = 1

    out_obj = {
        "total_moov2_proposers": lb.height,
        "total_moov2_proposals": int(lb["n_props"].sum()),
        "total_moov2_rewards_usd": round(float(lb["gross_reward_usd"].sum()), 2),
        "total_moov2_disputes": int(lb["n_disputed"].sum()),
        "pt_cluster_count": len(pt_list),
        "pt_proposer_count": sum(len(c["proposers"]) for c in pt_list),
        "pt_trader_count": sum(len(c["traders"]) for c in pt_list),
        "pt_proposals_sum": sum(c["moov2_n_props"] for c in pt_list),
        "pt_rewards_sum": round(sum(c["moov2_gross_reward_usd"] for c in pt_list), 2),
        "pt_disputes_sum": sum(c["moov2_n_disputed"] for c in pt_list),
        "clusters": pt_list,
        "proposer_only_sybil_clusters": po_multi,
    }
    (DATA / "proposer_trader_clusters.json").write_text(json.dumps(out_obj, indent=2))

    print(f"\n=== DEFINITIVE CLEAN ENTITY CLUSTERING (ZERO BAD CONTRACTS, >= $10K ERC-20) ===", flush=True)
    print(f"  Proposer-Trader Clusters: {out_obj['pt_cluster_count']} ({out_obj['pt_proposer_count']}/529 = {out_obj['pt_proposer_count']/529*100:.1f}% proposers, {out_obj['pt_trader_count']} traders)", flush=True)
    print(f"  Share of ALL MOOV2 proposals: {out_obj['pt_proposals_sum']:,} / {out_obj['total_moov2_proposals']:,} ({out_obj['pt_proposals_sum']/out_obj['total_moov2_proposals']*100:.2f}%)", flush=True)
    print(f"  Share of ALL MOOV2 rewards:   ${out_obj['pt_rewards_sum']:,.0f} / ${out_obj['total_moov2_rewards_usd']:,.0f} ({out_obj['pt_rewards_sum']/out_obj['total_moov2_rewards_usd']*100:.2f}%)", flush=True)
    print(f"  Share of ALL MOOV2 disputes:  {out_obj['pt_disputes_sum']:,} / {out_obj['total_moov2_disputes']:,} ({out_obj['pt_disputes_sum']/out_obj['total_moov2_disputes']*100:.2f}%)", flush=True)
    print(f"  Proposer-only multi-address farms: {len(po_multi)} ({sum(len(x['proposers']) for x in po_multi)} proposers)", flush=True)
    print("\nTOP 20 CLEAN PROPOSER-TRADER CLUSTERS:", flush=True)
    for i, c in enumerate(pt_list[:20]):
        print(f"  {i+1:2d}. {c['name']:22s} [{c['link_type']:12s}] P={len(c['proposers']):2d} T={len(c['traders']):2d} | props={c['moov2_n_props']:9,} ({c['moov2_n_props']/out_obj['total_moov2_proposals']*100:5.2f}%) | rew=${c['moov2_gross_reward_usd']:10,.0f} | disp={c['moov2_n_disputed']:4d}")

    # Fetch missing tapes for ALL newly discovered Tier-2 trading wallets!
    all_traders = sorted({t for c in pt_list for t in c["traders"]})
    missing = [w for w in all_traders if not (TAPES / f"{w}.parquet").exists()]
    print(f"\nFetching {len(missing)} newly discovered Tier-2 wallet tapes...", flush=True)
    if missing:
        tot_new = 0
        with ThreadPoolExecutor(max_workers=12) as ex:
            for w, n in ex.map(fetch_tape, missing):
                tot_new += n
                if n > 0:
                    print(f"  fetched {w[:12]} ({uname_map.get(w,'')[:18]:18s}): {n:7,} fills", flush=True)
        print(f"DONE fetching {len(missing)} new tapes ({tot_new:,} fills) in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
