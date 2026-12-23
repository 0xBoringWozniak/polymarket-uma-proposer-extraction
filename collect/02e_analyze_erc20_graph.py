"""Fast analysis of saved data/ch2_proposer_erc20_edges.parquet:
  1. 1-hop Private Proposer <-> Polymarket Trader links (with 50k-block fan-in router filter)
  2. Shared Private Hubs across multiple MOOV2 proposers (Sybil farms & address rotations!)
  3. 2-hop Proposer <-> Private Hub <-> Polymarket Trader links (e.g. private EOA / wrapper hops)
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "collect"))
from _common import DATA_API_URL, GAMMA_URL, KNOWN_INFRA, PUSD, TOPIC_TRANSFER, USDC, USDC_E, USER_AGENT, pad32, rpc_call  # noqa: E402

DATA = ROOT / "data"


def check_pm(addr: str) -> dict[str, Any]:
    addr = addr.lower()
    headers = {"Accept": "application/json", "User-Agent": USER_AGENT}
    with httpx.Client(headers=headers, timeout=12.0) as c:
        for i in range(3):
            try:
                r = c.get(f"{DATA_API_URL}/v2/trades", params={"user": addr, "limit": "3", "taker_only": "false"})
                if r.status_code == 429:
                    time.sleep(1.0 + i)
                    continue
                if r.status_code != 200:
                    return {"addr": addr, "has_trades": False, "open_val": 0.0, "uname": ""}
                rows = r.json().get("data") or []
                if not rows:
                    return {"addr": addr, "has_trades": False, "open_val": 0.0, "uname": ""}
                rv = c.get(f"{DATA_API_URL}/v2/value", params={"user": addr})
                ov = float((rv.json().get("data") or {}).get("value") or 0.0) if rv.status_code == 200 else 0.0
                rp = c.get(f"{GAMMA_URL}/public-profile", params={"address": addr})
                pj = rp.json() if rp.status_code == 200 else {}
                return {"addr": addr, "has_trades": True, "open_val": ov, "uname": str(pj.get("name") or pj.get("pseudonym") or "")[:30]}
            except Exception:
                time.sleep(0.5 + i)
    return {"addr": addr, "has_trades": False, "open_val": 0.0, "uname": ""}


def fast_fan_in(addr: str, head: int) -> int:
    """Count unique incoming ERC-20 senders in last 50,000 blocks (~26h); early-exit > 25."""
    with httpx.Client(timeout=15.0) as c:
        seen = set()
        for b in range(head - 50_000, head + 1, 10_000):
            try:
                lgs = rpc_call(c, "eth_getLogs", [{
                    "fromBlock": hex(b), "toBlock": hex(min(b + 9_999, head)),
                    "address": [USDC_E, USDC, PUSD],
                    "topics": [TOPIC_TRANSFER, None, pad32(addr)],
                }], retries=3) or []
                for lg in lgs:
                    seen.add("0x" + lg["topics"][1][-40:].lower())
                if len(seen) > 25:
                    return len(seen)
            except Exception:
                return 999
        return len(seen)


def main() -> None:
    t0 = time.time()
    lb = pl.read_parquet(DATA / "moov2_proposer_leaderboard.parquet")
    prop_set = set(lb["proposer"].to_list())
    edf = pl.read_parquet(DATA / "ch2_proposer_erc20_edges.parquet")
    print(f"Loaded {edf.height:,} non-infra ERC-20 edges across MOOV2 proposers", flush=True)

    cp_rows = []
    for r in edf.iter_rows(named=True):
        if r["from"] in prop_set:
            cp_rows.append({"proposer": r["from"], "cp": r["to"], "dir": "OUT", "usd": r["usd"]})
        if r["to"] in prop_set:
            cp_rows.append({"proposer": r["to"], "cp": r["from"], "dir": "IN", "usd": r["usd"]})
    cpdf = pl.DataFrame(cp_rows)
    agg = cpdf.group_by(["proposer", "cp"]).agg(
        n_tx=pl.len(),
        usd_in=pl.col("usd").filter(pl.col("dir") == "IN").sum().fill_null(0.0),
        usd_out=pl.col("usd").filter(pl.col("dir") == "OUT").sum().fill_null(0.0),
        usd_tot=pl.col("usd").sum(),
    ).filter(pl.col("usd_tot") >= 250.0)

    uniq_cps = sorted(set(agg["cp"].to_list()))
    print(f"Checking {len(uniq_cps)} counterparties (>= $250) on Polymarket Data API...", flush=True)
    pm_map = {}
    with ThreadPoolExecutor(max_workers=16) as ex:
        for res in ex.map(check_pm, uniq_cps):
            pm_map[res["addr"]] = res

    cp_cnt = agg.group_by("cp").agg(n_p=pl.col("proposer").n_unique(), tot=pl.col("usd_tot").sum())
    to_fan = cp_cnt.filter(
        pl.col("cp").is_in([a for a, v in pm_map.items() if v["has_trades"]])
        | (pl.col("n_p") >= 2)
    )["cp"].to_list()
    print(f"Running fast 50k-block fan-in filter on {len(to_fan)} trader/multi-proposer hubs...", flush=True)

    with httpx.Client(timeout=15.0) as c:
        head = int(rpc_call(c, "eth_blockNumber", []), 16)
    fan_map = {}
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(fast_fan_in, a, head): a for a in to_fan}
        for f in as_completed(futs):
            fan_map[futs[f]] = f.result()

    enriched = agg.with_columns(
        pl.col("cp").map_elements(lambda x: bool(pm_map.get(x, {}).get("has_trades", False)), return_dtype=pl.Boolean).alias("cp_trades_pm"),
        pl.col("cp").map_elements(lambda x: float(pm_map.get(x, {}).get("open_val", 0.0)), return_dtype=pl.Float64).alias("cp_open_val"),
        pl.col("cp").map_elements(lambda x: str(pm_map.get(x, {}).get("uname", "")), return_dtype=pl.String).alias("cp_uname"),
        pl.col("cp").map_elements(lambda x: int(fan_map.get(x, -1)), return_dtype=pl.Int64).alias("cp_fan_in_26h"),
        pl.col("cp").is_in(list(prop_set)).alias("cp_is_proposer"),
    ).sort("usd_tot", descending=True)
    enriched.write_parquet(DATA / "ch2_proposer_counterparties.parquet")

    # 1-hop Private Proposer <-> Polymarket Trader links (fan_in <= 20)
    priv = enriched.filter((pl.col("cp_trades_pm") == True) & (pl.col("cp_fan_in_26h") >= 0) & (pl.col("cp_fan_in_26h") <= 20))
    print(f"\n=== 1-HOP PRIVATE PROPOSER <-> POLYMARKET TRADER LINKS: {priv.height} (unique proposers={priv['proposer'].n_unique()}, unique traders={priv['cp'].n_unique()}) ===", flush=True)
    for r in priv.head(50).iter_rows(named=True):
        print(f"  LINK1: prop={r['proposer']} <-> trader={r['cp']} ({r['cp_uname'][:18]:18s}) | n={r['n_tx']:4d} tot=${r['usd_tot']:11,.0f} (in=${r['usd_in']:9,.0f} out=${r['usd_out']:9,.0f}) | open=${r['cp_open_val']:9,.0f} fan={r['cp_fan_in_26h']}")

    # Shared private hubs across >= 2 MOOV2 proposers (Sybil Farms & Rotations!)
    shared = (
        enriched.filter((pl.col("cp_fan_in_26h") >= 0) & (pl.col("cp_fan_in_26h") <= 20))
        .group_by("cp")
        .agg(
            proposers=pl.col("proposer").unique().sort().implode(),
            n_p=pl.col("proposer").n_unique(),
            tot=pl.col("usd_tot").sum(),
            trades=pl.col("cp_trades_pm").first(),
            uname=pl.col("cp_uname").first(),
            fan=pl.col("cp_fan_in_26h").first(),
        )
        .filter(pl.col("n_p") >= 2)
        .sort("tot", descending=True)
    )
    print(f"\n=== SHARED PRIVATE HUBS ACROSS MULTIPLE MOOV2 PROPOSERS (SYBIL FARMS / ROTATIONS): {shared.height} ===", flush=True)
    for r in shared.head(40).iter_rows(named=True):
        print(f"  HUB: {r['cp']} (trades={str(r['trades']):5s} {r['uname'][:14]:14s} fan={r['fan']:2d}) -> {r['n_p']:2d} proposers (${r['tot']:12,.0f}): {[p[:10] for p in r['proposers']]}")

    # Direct Proposer <-> Proposer transfers!
    p2p = enriched.filter(pl.col("cp_is_proposer") == True)
    print(f"\n=== DIRECT PROPOSER <-> PROPOSER TRANSFERS (ROTATIONS / SYBIL FARMS): {p2p.height} ===", flush=True)
    for r in p2p.head(40).iter_rows(named=True):
        print(f"  P2P: {r['proposer']} <-> {r['cp']} | n={r['n_tx']:4d} tot=${r['usd_tot']:11,.0f}")

    print(f"\nDONE ERC-20 graph analysis in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
