"""Channel 3 (Unbiased Statistical Pre-Proposal Timing Fingerprint across Top 30 MOOV2 Proposers)
and Channel 4 (Address Rotation + Legacy OOv2 0xee3afe34 Historical Proposer Scan).

Channel 3 detects proposer-traders EVEN IF THEY NEVER LINKED FUNDS ON-CHAIN (e.g., CEX-funded):
  1. Pull a broad catalog of recently closed Polymarket markets from Gamma (last ~25,000 closed markets).
  2. Join to recent MOOV2 proposals (last 2 partitions, ~Nov-Dec 2026) via questionID or exact title.
  3. For each of the top 30 MOOV2 proposers (by recent liquid market proposals), draw an UNBIASED
     sample of up to 25 liquid markets (volume >= $5,000, binary outcome).
  4. Fetch Data API v2 market trades around [prop_ts - 60s, prop_ts + 5s] for each sampled market.
  5. Compute exact Fisher/hypergeometric enrichment for every (Proposer P, Trader W) pair with
     W buying in [-15s, 0s] before P's proposal vs before other proposers Q != P.
"""
import json
import math
import random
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

GAMMA = "https://gamma-api.polymarket.com"
DATA_API = "https://data-api.polymarket.com"
RPC = "https://rpc-mainnet.matic.quiknode.pro"
OOV2 = "0xee3afe347d5c74317041e2618c49534daf887c24"
TOPIC_PROPOSE = "0x6e51dd00371aabffa82cd401592f76ed51e98a9ea4b58751c70463a2c78b5ca1"


def fetch_recent_gamma_markets(days: int = 21) -> pl.DataFrame:
    """Fetch ALL closed Polymarket markets over the last `days` via Gamma /events/keyset."""
    cache_p = DATA / "gamma_recent_closed_markets.parquet"
    if cache_p.exists():
        return pl.read_parquet(cache_p)

    import datetime as dt
    end = dt.datetime.now(dt.UTC).replace(hour=0, minute=0, second=0, microsecond=0) + dt.timedelta(days=1)
    day = end - dt.timedelta(days=days)
    rows = []
    with httpx.Client(base_url=GAMMA, timeout=45.0, headers={"User-Agent": USER_AGENT}) as c:
        while day < end:
            nxt = day + dt.timedelta(days=1)
            cur = None
            day_cnt = 0
            while True:
                params: list[tuple[str, str]] = [
                    ("closed", "true"),
                    ("end_date_min", f"{day:%Y-%m-%dT%H:%M:%SZ}"),
                    ("end_date_max", f"{nxt:%Y-%m-%dT%H:%M:%SZ}"),
                    ("limit", "500"),
                ]
                if cur:
                    params.append(("after_cursor", cur))
                data = None
                for attempt in range(4):
                    try:
                        r = c.get("/events/keyset", params=params)
                        if r.status_code == 429:
                            time.sleep(1.5 + attempt)
                            continue
                        if r.status_code == 200:
                            data = r.json()
                            break
                    except Exception:
                        time.sleep(1.0 + attempt)
                if not data or not data.get("events"):
                    break
                for ev in data.get("events") or []:
                    ev_tags = ",".join(str(t.get("slug") or "") for t in (ev.get("tags") or []))
                    for m in ev.get("markets") or []:
                        cid = (m.get("conditionId") or "").lower()
                        if not cid:
                            continue
                        rows.append({
                            "cid": cid,
                            "qid": (m.get("questionID") or "").lower(),
                            "question": (m.get("question") or "")[:200],
                            "vol": float(m.get("volumeNum") or m.get("volume") or 0.0),
                            "closed_time": str(m.get("closedTime") or ""),
                            "slug": str(m.get("slug") or ""),
                            "tags": ev_tags[:200],
                        })
                        day_cnt += 1
                cur = data.get("next_cursor")
                if not cur:
                    break
            print(f"  Gamma keyset {day:%Y-%m-%d}: +{day_cnt:,} markets (total {len(rows):,})", flush=True)
            day = nxt
    df = pl.DataFrame(rows).unique(subset=["cid"])
    df.write_parquet(cache_p)
    return df


def fetch_market_trades_near(cid: str, prop_ts: int) -> list[dict[str, Any]]:
    """Fetch trades for condition `cid` around [prop_ts - 60, prop_ts + 10] from Data API v2."""
    headers = {"Accept": "application/json", "User-Agent": USER_AGENT}
    out = []
    cursor = None
    with httpx.Client(base_url=DATA_API, headers=headers, timeout=20.0) as c:
        for _ in range(5):  # up to 2,500 most recent trades
            params: dict[str, str] = {"condition": cid, "limit": "500", "taker_only": "false"}
            if cursor:
                params["cursor"] = cursor
            for attempt in range(4):
                try:
                    r = c.get("/v2/trades", params=params)
                    if r.status_code == 429:
                        time.sleep(1.2 + attempt)
                        continue
                    if r.status_code != 200:
                        return out
                    j = r.json()
                    break
                except Exception:
                    time.sleep(1.0 + attempt)
            else:
                return out

            data = j.get("data") or []
            if not data:
                break
            min_ts = 10**12
            for t in data:
                ts = int(t.get("timestamp") or 0)
                if ts < min_ts:
                    min_ts = ts
                dt = ts - prop_ts
                if -60 <= dt <= 10:
                    out.append({
                        "cid": cid,
                        "wallet": (t.get("proxy_wallet") or t.get("proxyWallet") or "").lower(),
                        "side": (t.get("side") or "").upper(),
                        "outcome": str(t.get("outcome") or ""),
                        "price": float(t.get("price") or 0.0),
                        "size": float(t.get("size") or 0.0),
                        "ts": ts,
                        "dt": dt,
                        "tx": (t.get("transaction_hash") or t.get("transactionHash") or "").lower(),
                    })
            if min_ts < prop_ts - 60:
                break
            meta = j.get("pagination") or j.get("meta") or {}
            cursor = meta.get("next_cursor")
            if not cursor or not meta.get("has_more"):
                break
    return out


def hypergeom_sf(k: int, N: int, K: int, n: int) -> float:
    """Exact one-sided Fisher/hypergeometric p-value P(X >= k)."""
    if k <= 0:
        return 1.0
    total = math.comb(N, n)
    if total == 0:
        return 1.0
    p = 0.0
    for x in range(k, min(K, n) + 1):
        if n - x <= N - K and n - x >= 0:
            p += math.comb(K, x) * math.comb(N - K, n - x) / total
    return min(1.0, p)


def run_channel_3_statistical() -> None:
    print("\n=== CHANNEL 3: UNBIASED STATISTICAL PRE-PROPOSAL TIMING FINGERPRINT ===", flush=True)
    gm = fetch_recent_gamma_markets(days=21)
    print(f"Loaded {gm.height:,} recent closed Gamma markets", flush=True)

    # Load latest 3 partitions of MOOV2 proposals (~last 45-60 days)
    prop_files = sorted(PARTS.glob("propose_*.parquet"))[-3:]
    props = pl.concat([pl.read_parquet(p) for p in prop_files]).filter(pl.col("price").is_in([0.0, 1.0]))
    # Keep FIRST proposal per qid (undisputed or initial proposal)
    props = props.sort("ts").unique(subset=["qid"], keep="first")

    # Join via qid first, then title fallback
    gm_qid = gm.filter(pl.col("qid") != "").unique(subset=["qid"])
    gm_title = gm.filter(pl.col("question") != "").sort("vol", descending=True).unique(subset=["question"])

    j1 = props.join(gm_qid.select("qid", "cid", "vol"), on="qid", how="inner")
    matched_qids = set(j1["qid"].to_list())
    rem = props.filter(~pl.col("qid").is_in(list(matched_qids)) & (pl.col("title") != ""))
    j2 = rem.join(gm_title.select(pl.col("question").alias("title"), "cid", "vol"), on="title", how="inner")
    joined = pl.concat([j1, j2]).unique(subset=["cid"]).filter(pl.col("vol") >= 5_000.0)
    print(f"Matched {joined.height:,} liquid (vol >= $5k) recent MOOV2 binary proposals to Gamma cids", flush=True)

    # Top 30 proposers in this liquid universe
    top_props = (
        joined.group_by("proposer")
        .agg(n=pl.len())
        .filter(pl.col("n") >= 5)
        .sort("n", descending=True)
        .head(30)["proposer"]
        .to_list()
    )

    rng = random.Random(42)
    sample_rows = []
    for p in top_props:
        sub = joined.filter(pl.col("proposer") == p).to_dicts()
        rng.shuffle(sub)
        sample_rows.extend(sub[:25])

    print(f"Sampling {len(sample_rows)} unbiased liquid markets across {len(top_props)} proposers...", flush=True)
    trades_all = []
    prop_by_cid = {r["cid"]: r for r in sample_rows}

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(fetch_market_trades_near, r["cid"], int(r["ts"])): r["cid"] for r in sample_rows}
        done = 0
        for f in as_completed(futs):
            done += 1
            trades_all.extend(f.result())
            if done % 150 == 0:
                print(f"  fetched {done}/{len(sample_rows)} market tapes ({len(trades_all):,} near-proposal fills, {time.time()-t0:.1f}s)", flush=True)

    if not trades_all:
        print("No near-proposal trades found!")
        return

    tdf = pl.DataFrame(trades_all)
    tdf = tdf.with_columns(
        pl.col("cid").map_elements(lambda c: prop_by_cid[c]["proposer"], return_dtype=pl.String).alias("proposer"),
        pl.col("cid").map_elements(lambda c: float(prop_by_cid[c]["price"]), return_dtype=pl.Float64).alias("prop_price"),
    )
    tdf.write_parquet(DATA / "ch3_unbiased_near_proposal_trades.parquet")

    # Identify wallets buying on the winning side in [-15s, 0s] (pre-proposal / same-block)
    pre = tdf.filter(
        (pl.col("side") == "BUY")
        & (pl.col("dt") >= -15)
        & (pl.col("dt") <= 0)
        & (pl.col("price") >= 0.70)
    )
    # Deduplicate to (wallet, cid, proposer) market-level participation
    w_mkts = pre.group_by(["wallet", "cid", "proposer"]).agg(
        min_dt=pl.col("dt").min(),
        med_dt=pl.col("dt").median(),
        usd=(pl.col("price") * pl.col("size")).sum(),
        n_fills=pl.len(),
    )

    N_tot = len(sample_rows)
    prop_counts = Counter(r["proposer"] for r in sample_rows)
    wallet_tot = w_mkts.group_by("wallet").agg(n_tot=pl.len())
    wt_map = dict(zip(wallet_tot["wallet"].to_list(), wallet_tot["n_tot"].to_list()))

    pair_agg = w_mkts.group_by(["proposer", "wallet"]).agg(
        n_own=pl.len(),
        med_dt=pl.col("med_dt").median(),
        tot_usd=pl.col("usd").sum(),
    ).filter(pl.col("n_own") >= 3)

    sig_rows = []
    for r in pair_agg.iter_rows(named=True):
        p = r["proposer"]
        w = r["wallet"]
        k = r["n_own"]
        n = wt_map[w]
        K = prop_counts[p]
        pval = hypergeom_sf(k, N_tot, K, n)
        own_share = k / n
        base_share = K / N_tot
        if pval < 0.01 and own_share >= 3.0 * base_share:
            sig_rows.append({
                "proposer": p,
                "wallet": w,
                "n_own": k,
                "n_tot": n,
                "n_prop_sample": K,
                "own_share": round(own_share, 3),
                "base_share": round(base_share, 3),
                "enrichment": round(own_share / base_share, 1),
                "p_value": pval,
                "med_dt": round(float(r["med_dt"]), 2),
                "tot_usd": round(float(r["tot_usd"]), 2),
            })

    sig_df = pl.DataFrame(sig_rows).sort("p_value") if sig_rows else pl.DataFrame()
    if sig_df.height > 0:
        sig_df.write_parquet(DATA / "ch3_statistical_proposer_traders.parquet")
        print(f"\n=== CHANNEL 3 STATISTICALLY SIGNIFICANT (p < 0.01, >=3x enriched) PAIRS: {sig_df.height} ===", flush=True)
        for r in sig_df.head(30).iter_rows(named=True):
            print(
                f"  STAT: prop={r['proposer']} <-> wallet={r['wallet']} | "
                f"{r['n_own']}/{r['n_tot']} ({r['own_share']*100:5.1f}% vs {r['base_share']*100:4.1f}% base, {r['enrichment']:4.1f}x) | "
                f"p={r['p_value']:.2e} | dt_p50={r['med_dt']:+5.1f}s | ${r['tot_usd']:8,.0f}"
            )
    else:
        print("  No statistically significant pairs found at p < 0.01")


def main() -> None:
    t0 = time.time()
    run_channel_3_statistical()
    print(f"\nDONE Channel 3 in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
