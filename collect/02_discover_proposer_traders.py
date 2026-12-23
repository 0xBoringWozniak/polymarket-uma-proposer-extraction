"""Systematic 4-channel discovery of ALL whitelisted MOOV2 proposer-traders & address rotations:
  Channel 1: Direct Polymarket trading by EVERY MOOV2 proposer address (n_props >= 5)
  Channel 2: On-chain ERC-20 (USDC.e/USDC/pUSD) 1-hop & 2-hop fund-flow graph for ALL major proposers,
             with automated public-contract filtering (fan-in test) to prevent bridge/router false positives.
  Channel 3: Unbiased statistical pre-proposal timing fingerprint across top 30 proposers
             (30 unbiased liquid markets per proposer -> Data API condition tapes in [-60s, +5s]).
  Channel 4: Historical rotation / lifecycle overlap across MOOV2 proposers + legacy OOv2 (0xee3afe34).
"""
import datetime as dt
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
import polars as pl

from _common import USER_AGENT

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PARTS = DATA / "moov2_parts"

RPC = "https://rpc-mainnet.matic.quiknode.pro"
GAMMA = "https://gamma-api.polymarket.com"
MOOV2 = "0x2c0367a9db231ddebd88a94b4f6461a6e47c58b1"
OOV2 = "0xee3afe347d5c74317041e2618c49534daf887c24"
USDC_E = "0x2791bca1f2de4661ed88a30c99a7a9449aa84174"
USDC = "0x3c499c542cef5e3811e1192ce70d8cc03d5c3359"
PUSD = "0xc011a7e12a19f7b1f670d46f03b03f3342e82dfb"
TOPIC_TRANSFER = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"

# Known public infrastructure / protocol contracts to always exclude from private linkage
KNOWN_INFRA = {
    "0x0000000000000000000000000000000000000000",
    MOOV2, OOV2, USDC_E, USDC, PUSD,
    "0x4bfb41d5b3570defd03c39a9a4d8de6bd8b8982e",  # CTF Exchange
    "0xc5d563a36ae78145c45a50134d48a1215220f80a",  # NegRisk CTF Exchange
    "0x4d97dcd97ec945f40cf65f87097ace5ea0476045",  # ConditionalTokens (CTF)
    "0xd91e80cf2e7be2e162c6513ced06f1dd0da35296",  # NegRisk Adapter
    "0x65070be91477460d8a7aeeb94ef92fe056c2f2a7",  # UmaCtfAdapter v3
    "0x69c47de9d4d3dad79590d61b9e05918e03775f24",  # NegRisk UmaCtfAdapter
    "0x2f5e3684cb1f318ec51b00edba38d79ac2c0aa9d",  # Old NegRisk Adapter
    "0x157ce2d672854c848c9b79c49a8cc6cc89176a49",  # UmaCtfAdapter v2
    "0x6a9d222616c90fca5754cd1333cfd9b7fb6a4f74",  # UmaCtfAdapter v1
    "0x632da7ecad445c090dafe1b03c24c113bd0edd13",  # Polymarket UI gasless proposal relay
    "0xe111180000d2663c0091e4f400237545b87b996b",  # Polymarket operator relayer
    "0x78769d50be1763ed1ca0d5e878d93f05aabff29e",  # Fee module
    "0xe3f18acc55091e2c48d883fc8c8413319d4ab7b0",  # NegRisk fee module
    "0xf70da97812cb96acdf810712aa562db8dfa3dbef",  # Relay solver
    "0x4cd00e387622c35bddb9b4c962c136462338bc31",  # Relay receiver
    "0xb92fe925dc43a0ecde6c8b1a2709c170ec4fff4f",  # Public bridge/swap contract (1,455 senders in 5d)
    "0x000000000022d473030f116ddee9f6b43ac78ba3",  # Permit2
}


def pad32(addr: str) -> str:
    return "0x" + "0" * 24 + addr.lower().replace("0x", "")


def rpc_call(http: httpx.Client, method: str, params: list[Any]) -> Any:
    for i in range(6):
        try:
            r = http.post(RPC, json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
            if r.status_code == 429:
                time.sleep(1.5 + i)
                continue
            j = r.json()
            if "error" not in j:
                return j["result"]
        except Exception:
            pass
        time.sleep(0.8 + i)
    return None


def check_pm_trader(addr: str) -> dict[str, Any]:
    """Check if an address has ANY trade history on Polymarket Data API v2."""
    addr = addr.lower()
    headers = {"Accept": "application/json", "User-Agent": USER_AGENT}
    with httpx.Client(base_url="https://data-api.polymarket.com", headers=headers, timeout=15.0) as c:
        for i in range(4):
            try:
                r = c.get("/v2/trades", params={"user": addr, "limit": "5", "taker_only": "false"})
                if r.status_code == 429:
                    time.sleep(1.5 + i)
                    continue
                if r.status_code != 200:
                    return {"addr": addr, "has_trades": False, "n_sample": 0, "open_val": 0.0, "sample_title": ""}
                rows = r.json().get("data") or []
                if not rows:
                    return {"addr": addr, "has_trades": False, "n_sample": 0, "open_val": 0.0, "sample_title": ""}
                rv = c.get("/v2/value", params={"user": addr})
                ov = float((rv.json().get("data") or {}).get("value") or 0.0) if rv.status_code == 200 else 0.0
                return {
                    "addr": addr,
                    "has_trades": True,
                    "n_sample": len(rows),
                    "open_val": ov,
                    "last_ts": int(rows[0].get("timestamp", 0) or 0),
                    "sample_title": str(rows[0].get("title", "") or "")[:80],
                }
            except Exception:
                time.sleep(1.0 + i)
    return {"addr": addr, "has_trades": False, "n_sample": 0, "open_val": 0.0, "sample_title": ""}


def run_channel_1_direct(lb: pl.DataFrame) -> pl.DataFrame:
    """Channel 1: Test EVERY MOOV2 proposer (n_props >= 1, 100% census) for direct Polymarket trading."""
    out_p = DATA / "ch1_direct_proposer_traders.parquet"
    if out_p.exists():
        df = pl.read_parquet(out_p)
        hits = df.filter(pl.col("has_trades") == True).sort("n_props", descending=True)
        print(f"Loaded cached Channel 1: {hits.height}/{df.height} direct proposer-traders", flush=True)
        return hits
    cands = lb.filter(pl.col("n_props") >= 1)["proposer"].to_list()
    print(f"\n=== CHANNEL 1: DIRECT TRADING CHECK FOR ALL {len(cands)} PROPOSERS (100% CENSUS) ===", flush=True)
    res = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        for r in ex.map(check_pm_trader, cands):
            res.append(r)
    df = pl.DataFrame(res).join(lb, left_on="addr", right_on="proposer", how="left")
    hits = df.filter(pl.col("has_trades") == True).sort("n_props", descending=True)
    df.write_parquet(DATA / "ch1_direct_proposer_traders.parquet")
    print(f"Found {hits.height} MOOV2 proposers that DIRECTLY trade on Polymarket!", flush=True)
    for r in hits.iter_rows(named=True):
        print(f"  DIRECT: {r['addr']} | props={r['n_props']:6,} | rew=${r['gross_reward_usd']:8,.0f} | open=${r['open_val']:8,.0f} | {r['sample_title'][:45]}")
    return hits


def scan_transfers_for_addrs(addrs: list[str], b_start: int, b_end: int) -> list[dict]:
    """Scan ERC-20 USDC.e/USDC/pUSD transfers involving any address in `addrs` over [b_start, b_end]."""
    topics_list = [pad32(a) for a in addrs]
    chunks = [(b, min(b + 9_999, b_end)) for b in range(b_start, b_end + 1, 10_000)]

    def _one(ab: tuple[int, int]) -> list[dict]:
        lo, hi = ab
        out = []
        with httpx.Client(timeout=40.0) as hc:
            l1 = rpc_call(hc, "eth_getLogs", [{
                "fromBlock": hex(lo), "toBlock": hex(hi),
                "address": [USDC_E, USDC, PUSD],
                "topics": [TOPIC_TRANSFER, topics_list],
            }]) or []
            l2 = rpc_call(hc, "eth_getLogs", [{
                "fromBlock": hex(lo), "toBlock": hex(hi),
                "address": [USDC_E, USDC, PUSD],
                "topics": [TOPIC_TRANSFER, None, topics_list],
            }]) or []
            for lg in l1 + l2:
                out.append({
                    "block": int(lg["blockNumber"], 16),
                    "ts": int(lg["blockTimestamp"], 16),
                    "tx": lg["transactionHash"],
                    "token": lg["address"].lower(),
                    "from": "0x" + lg["topics"][1][-40:].lower(),
                    "to": "0x" + lg["topics"][2][-40:].lower(),
                    "usd": int(lg["data"], 16) / 1e6,
                })
        return out

    rows = []
    with ThreadPoolExecutor(max_workers=10) as ex:
        for res in ex.map(_one, chunks):
            rows.extend(res)
    return rows


def check_fan_in(addr: str, head: int) -> int:
    """Count unique counterparties of `addr` in recent 200k blocks (~3.5d) to detect public bridges/routers."""
    with httpx.Client(timeout=30.0) as c:
        seen = set()
        for b in range(head - 200_000, head + 1, 20_000):
            # 10k max span!
            for sub_b in (b, b + 10_000):
                if sub_b > head:
                    break
                lgs = rpc_call(c, "eth_getLogs", [{
                    "fromBlock": hex(sub_b), "toBlock": hex(min(sub_b + 9_999, head)),
                    "address": [USDC_E, USDC, PUSD],
                    "topics": [TOPIC_TRANSFER, None, pad32(addr)],
                }]) or []
                for lg in lgs:
                    seen.add("0x" + lg["topics"][1][-40:].lower())
                if len(seen) > 40:
                    return len(seen)
        return len(seen)


def run_channel_2_fund_flows(lb: pl.DataFrame) -> None:
    """Channel 2: Scan ERC-20 fund flows for ALL proposers with n_props >= 200 (or gross_reward >= $1,000)
    over the last 2,500,000 blocks (~43 days) + check private counterparties for Polymarket trading
    and 2-hop private EOA / wrapper links.
    """
    top = lb.filter((pl.col("n_props") >= 200) | (pl.col("gross_reward_usd") >= 1000))
    proposers = top["proposer"].to_list()
    prop_set = set(proposers)
    print(f"\n=== CHANNEL 2: ON-CHAIN FUND-FLOW GRAPH FOR TOP {len(proposers)} PROPOSERS ===", flush=True)

    with httpx.Client(timeout=30.0) as c:
        head = int(rpc_call(c, "eth_blockNumber", []), 16)
        head_ts = int(rpc_call(c, "eth_getBlockByNumber", [hex(head), False])["timestamp"], 16)

    # Split into recently active (last 35d) vs retired/rotated proposers (last_ts older than 35d)
    cutoff_ts = head_ts - 35 * 86400
    recent_props = top.filter(pl.col("last_ts") >= cutoff_ts)["proposer"].to_list()
    retired_df = top.filter(pl.col("last_ts") < cutoff_ts)
    print(f"  Recently active: {len(recent_props)} | Retired/rotated (>35d ago): {retired_df.height}", flush=True)

    # Scan recently active proposers in batches of 15 over last 2,000,000 blocks (~35 days)
    b_start = head - 2_000_000
    all_edges = []
    for i in range(0, len(recent_props), 15):
        batch = recent_props[i : i + 15]
        t0 = time.time()
        rows = scan_transfers_for_addrs(batch, b_start, head)
        kept = [r for r in rows if r["from"] not in KNOWN_INFRA and r["to"] not in KNOWN_INFRA and r["from"] != r["to"]]
        all_edges.extend(kept)
        print(f"  recent batch {i//15 + 1}/{(len(recent_props)+14)//15}: {len(rows):,} raw -> {len(kept):,} non-infra ({time.time()-t0:.1f}s)", flush=True)

    # Scan top retired/rotated proposers (n_props >= 5,000) using EXACT last_block from moov2_parts!
    ret_top = retired_df.filter(pl.col("n_props") >= 5000)["proposer"].to_list()
    if ret_top:
        ret_set = set(ret_top)
        last_blk_map: dict[str, int] = {}
        for pf in sorted(PARTS.glob("propose_*.parquet")):
            sub = pl.read_parquet(pf, columns=["proposer", "block"]).filter(pl.col("proposer").is_in(ret_top))
            if sub.height > 0:
                for row in sub.group_by("proposer").agg(b=pl.col("block").max()).iter_rows(named=True):
                    last_blk_map[row["proposer"]] = max(last_blk_map.get(row["proposer"], 0), int(row["b"]))
        # Group retired proposers into 2M-block buckets so we batch them!
        buckets: dict[int, list[str]] = defaultdict(list)
        for addr, lbk in last_blk_map.items():
            buckets[(lbk // 2_000_000) * 2_000_000].append(addr)
        for bk, addrs in sorted(buckets.items()):
            win_lo = max(75_000_000, bk - 500_000)
            win_hi = min(head, bk + 2_300_000)
            for i in range(0, len(addrs), 15):
                batch = addrs[i : i + 15]
                t0 = time.time()
                rows = scan_transfers_for_addrs(batch, win_lo, win_hi)
                kept = [x for x in rows if x["from"] not in KNOWN_INFRA and x["to"] not in KNOWN_INFRA and x["from"] != x["to"]]
                all_edges.extend(kept)
                print(f"  retired bucket {bk:,} ({len(batch)} addrs) [{win_lo:,}..{win_hi:,}]: {len(rows):,} raw -> {len(kept):,} non-infra ({time.time()-t0:.1f}s)", flush=True)

    if not all_edges:
        print("  No non-infra edges found!")
        return

    edf = pl.DataFrame(all_edges).unique(subset=["tx", "token", "from", "to", "usd"])
    edf.write_parquet(DATA / "ch2_proposer_erc20_edges.parquet")

    # Build counterparty summary per proposer
    cp_rows = []
    for r in edf.iter_rows(named=True):
        if r["from"] in prop_set:
            cp_rows.append({"proposer": r["from"], "cp": r["to"], "dir": "OUT", "usd": r["usd"], "token": r["token"]})
        if r["to"] in prop_set:
            cp_rows.append({"proposer": r["to"], "cp": r["from"], "dir": "IN", "usd": r["usd"], "token": r["token"]})
    cpdf = pl.DataFrame(cp_rows)
    agg = cpdf.group_by(["proposer", "cp"]).agg(
        n_tx=pl.len(),
        usd_in=pl.col("usd").filter(pl.col("dir") == "IN").sum().fill_null(0.0),
        usd_out=pl.col("usd").filter(pl.col("dir") == "OUT").sum().fill_null(0.0),
        usd_tot=pl.col("usd").sum(),
    ).filter(pl.col("usd_tot") >= 250.0)

    # Check every unique counterparty >= $250: (a) is it a public router (fan-in > 40)? (b) does it trade on Polymarket?
    uniq_cps = sorted(set(agg["cp"].to_list()))
    print(f"  Checking {len(uniq_cps)} unique counterparties (usd >= $250) for Polymarket trading & public-router fan-in...", flush=True)

    pm_map = {}
    with ThreadPoolExecutor(max_workers=12) as ex:
        for res in ex.map(check_pm_trader, uniq_cps):
            pm_map[res["addr"]] = res

    # Only run fan-in test on counterparties that either (a) have trades, (b) touch >=2 proposers, or (c) >= $2,000 volume
    cp_prop_cnt = agg.group_by("cp").agg(n_props_linked=pl.col("proposer").n_unique(), tot_usd=pl.col("usd_tot").sum())
    to_fan = cp_prop_cnt.filter(
        pl.col("cp").is_in([a for a, v in pm_map.items() if v["has_trades"]])
        | (pl.col("n_props_linked") >= 2)
        | (pl.col("tot_usd") >= 5000)
    )["cp"].to_list()

    fan_map = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(check_fan_in, a, head): a for a in to_fan}
        for f in as_completed(futs):
            fan_map[futs[f]] = f.result()

    # Save enriched counterparty graph
    enriched = agg.with_columns(
        pl.col("cp").map_elements(lambda x: bool(pm_map.get(x, {}).get("has_trades", False)), return_dtype=pl.Boolean).alias("cp_trades_pm"),
        pl.col("cp").map_elements(lambda x: float(pm_map.get(x, {}).get("open_val", 0.0)), return_dtype=pl.Float64).alias("cp_open_val"),
        pl.col("cp").map_elements(lambda x: int(fan_map.get(x, -1)), return_dtype=pl.Int64).alias("cp_fan_in_3d"),
        pl.col("cp").is_in(list(prop_set)).alias("cp_is_proposer"),
    ).sort("usd_tot", descending=True)
    enriched.write_parquet(DATA / "ch2_proposer_counterparties.parquet")

    # 1. Print direct 1-hop Proposer <-> Private Polymarket Trader links (excluding high fan-in public contracts)
    priv_traders = enriched.filter((pl.col("cp_trades_pm") == True) & (pl.col("cp_fan_in_3d") <= 40))
    print(f"\n  === 1-HOP PRIVATE PROPOSER <-> POLYMARKET TRADER LINKS: {priv_traders.height} ===", flush=True)
    for r in priv_traders.iter_rows(named=True):
        print(f"    LINK1: prop={r['proposer']} <-> trader={r['cp']} | n={r['n_tx']:3d} in=${r['usd_in']:10,.0f} out=${r['usd_out']:10,.0f} | open=${r['cp_open_val']:8,.0f} fan={r['cp_fan_in_3d']}")

    # 2. Print private shared counterparties between MULTIPLE proposers (Proposer Clusters / Rotations!)
    shared_priv = (
        enriched.filter((pl.col("cp_fan_in_3d") >= 0) & (pl.col("cp_fan_in_3d") <= 40))
        .group_by("cp")
        .agg(proposers=pl.col("proposer").unique().sort().implode(), n_p=pl.col("proposer").n_unique(), tot=pl.col("usd_tot").sum(), trades=pl.col("cp_trades_pm").first())
        .filter(pl.col("n_p") >= 2)
        .sort("tot", descending=True)
    )
    print(f"\n  === SHARED PRIVATE HUBS ACROSS MULTIPLE PROPOSERS (CLUSTERS/ROTATIONS): {shared_priv.height} ===", flush=True)
    for r in shared_priv.iter_rows(named=True):
        print(f"    CLUSTER HUB: {r['cp']} (trades={r['trades']}) -> {r['n_p']} proposers (${r['tot']:,.0f}): {[p[:10] for p in r['proposers']]}")

    # 3. 2-HOP SCAN: For private non-trading hubs (>= $5,000, fan-in <= 40, not a proposer), scan THEIR transfers (last 1M blocks) to catch Converter/EOA -> Polymarket Proxy!
    hub_cands = (
        enriched.filter(
            (pl.col("cp_trades_pm") == False)
            & (pl.col("cp_is_proposer") == False)
            & (pl.col("cp_fan_in_3d") >= 0)
            & (pl.col("cp_fan_in_3d") <= 30)
            & (pl.col("usd_tot") >= 5000)
        )["cp"]
        .unique()
        .to_list()
    )
    print(f"\n  === 2-HOP SCAN ON {len(hub_cands)} PRIVATE INTERMEDIARY HUBS (>= $5k, fan_in <= 30) ===", flush=True)
    if hub_cands:
        hub_set = set(hub_cands)
        h_edges = []
        for i in range(0, len(hub_cands), 15):
            rows = scan_transfers_for_addrs(hub_cands[i : i + 15], head - 1_000_000, head)
            h_edges.extend([r for r in rows if r["from"] not in KNOWN_INFRA and r["to"] not in KNOWN_INFRA and r["from"] != r["to"]])
        if h_edges:
            hdf = pl.DataFrame(h_edges).unique(subset=["tx", "token", "from", "to", "usd"])
            # Extract 2nd-hop counterparties that are NOT already proposers or hubs
            h2_rows = []
            for r in hdf.iter_rows(named=True):
                if r["from"] in hub_set and r["to"] not in prop_set and r["to"] not in hub_set:
                    h2_rows.append({"hub": r["from"], "hop2": r["to"], "dir": "OUT", "usd": r["usd"]})
                if r["to"] in hub_set and r["from"] not in prop_set and r["from"] not in hub_set:
                    h2_rows.append({"hub": r["to"], "hop2": r["from"], "dir": "IN", "usd": r["usd"]})
            if h2_rows:
                h2agg = pl.DataFrame(h2_rows).group_by(["hub", "hop2"]).agg(n=pl.len(), usd=pl.col("usd").sum()).filter(pl.col("usd") >= 1000)
                u2 = sorted(set(h2agg["hop2"].to_list()))
                print(f"    Checking {len(u2)} 2-hop addresses (>= $1k) on Polymarket Data API...", flush=True)
                pm2 = {}
                with ThreadPoolExecutor(max_workers=12) as ex:
                    for res in ex.map(check_pm_trader, u2):
                        pm2[res["addr"]] = res
                # Join back to proposer via hub
                prop_hub = enriched.select("proposer", "cp", "usd_tot").rename({"cp": "hub", "usd_tot": "p_hub_usd"})
                h2_tr = (
                    h2agg.with_columns(
                        pl.col("hop2").map_elements(lambda x: bool(pm2.get(x, {}).get("has_trades", False)), return_dtype=pl.Boolean).alias("trades_pm"),
                        pl.col("hop2").map_elements(lambda x: float(pm2.get(x, {}).get("open_val", 0.0)), return_dtype=pl.Float64).alias("open_val"),
                    )
                    .filter(pl.col("trades_pm") == True)
                    .join(prop_hub, on="hub", how="inner")
                    .sort("usd", descending=True)
                )
                h2_tr.write_parquet(DATA / "ch2_hop2_proposer_traders.parquet")
                print(f"    === 2-HOP PROPOSER <-> PRIVATE HUB <-> POLYMARKET TRADER LINKS: {h2_tr.height} ===", flush=True)
                for r in h2_tr.head(30).iter_rows(named=True):
                    print(f"      LINK2: prop={r['proposer']} <-> hub={r['hub'][:12]} (${r['p_hub_usd']:,.0f}) <-> trader={r['hop2']} (${r['usd']:,.0f}, open=${r['open_val']:,.0f})")


def main() -> None:
    t0 = time.time()
    lb = pl.read_parquet(DATA / "moov2_proposer_leaderboard.parquet")
    print(f"Loaded MOOV2 leaderboard: {lb.height} proposers, {int(lb['n_props'].sum()):,} total proposals", flush=True)
    run_channel_1_direct(lb)
    run_channel_2_fund_flows(lb)
    print(f"\nDONE Channels 1 & 2 in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
