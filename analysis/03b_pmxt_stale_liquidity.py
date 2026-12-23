"""Stage 3b: Public PMXT L2 Pseudo-Stale Pre-Proposal Liquidity Depth Census (100% public, zero bulk disk).

Uses Polars zero-disk HTTP Range predicate pushdown directly against the public HuggingFace PMXT L2 mirror
(`phobia76/pmxt-l2-dump`, Feb 22 - Aug 10, 2026) to measure exact resting L2 ask depth and maximum
theoretically extractable profit ("pseudo-stale liquidity rent") right before MOOV2 `ProposePrice` across
ALL 7 Polymarket categories (feed vs. no-feed), plus 1-second orderbook sweeps for flagship own-proposal
front-runs.

Outputs:
  data/pmxt_stale_liquidity_markets.parquet  — Per-market L2 depth & rent at t = -60,-15,-5,0,+15,+60s
  data/pmxt_stale_liquidity_summary.json     — Category-level & aggregate summary (active vs all books)
  data/pmxt_flagship_sweeps.json             — 1-second L2 trajectories for Figure 4a (100% public PMXT)
"""
import datetime as dt
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "collect"))
from _common import GAMMA_URL, USER_AGENT  # noqa: E402

DATA = ROOT / "data"
PMXT_BASE = "https://huggingface.co/datasets/phobia76/pmxt-l2-dump/resolve/main/hours"


def fetch_winning_token_ids(cids: list[str]) -> dict[str, dict[str, Any]]:
    """Fetch exact `clobTokenIds` and winning `asset_id` from Gamma /markets for sampled cids."""
    cache_p = DATA / "pmxt_target_tokens.json"
    cache: dict[str, dict[str, Any]] = json.loads(cache_p.read_text()) if cache_p.exists() else {}
    missing = [c for c in sorted(set(cids)) if c not in cache]
    if missing:
        print(f"Fetching Gamma clobTokenIds for {len(missing):,} PMXT target markets...", flush=True)
        batches = [missing[i : i + 30] for i in range(0, len(missing), 30)]

        def _one(b: list[str]) -> list[tuple[str, dict[str, Any]]]:
            out = []
            with httpx.Client(base_url=GAMMA_URL, timeout=25.0, headers={"User-Agent": USER_AGENT}) as c:
                params = [("condition_ids", x) for x in b] + [("closed", "true"), ("limit", "100")]
                for attempt in range(4):
                    try:
                        r = c.get("/markets", params=params)
                        if r.status_code == 429:
                            time.sleep(1.5 + attempt)
                            continue
                        if r.status_code == 200:
                            for m in r.json() or []:
                                cid = (m.get("conditionId") or "").lower()
                                outcomes = m.get("outcomes") or "[]"
                                oprices = m.get("outcomePrices") or "[]"
                                tids = m.get("clobTokenIds") or "[]"
                                if isinstance(outcomes, str):
                                    outcomes = json.loads(outcomes)
                                if isinstance(oprices, str):
                                    oprices = [float(x) for x in json.loads(oprices)]
                                if isinstance(tids, str):
                                    tids = json.loads(tids)
                                if len(outcomes) == len(oprices) == len(tids) and len(tids) >= 2:
                                    mx = max(oprices)
                                    if mx >= 0.999:
                                        widx = oprices.index(mx)
                                        out.append((cid, {
                                            "win_token": str(tids[widx]),
                                            "win_outcome": str(outcomes[widx]),
                                            "lose_token": str(tids[1 - widx]) if len(tids) == 2 else "",
                                        }))
                            break
                    except Exception:
                        time.sleep(0.8 + attempt)
            return out

        with ThreadPoolExecutor(max_workers=12) as ex:
            for res in ex.map(_one, batches):
                for cid, val in res:
                    cache[cid] = val
        cache_p.write_text(json.dumps(cache))
    return cache


def compute_book_metrics(asks: dict[float, float], bids: dict[float, float]) -> dict[str, float]:
    """Compute exact L2 top-of-book, resting ask depth, and max extractable profit below $1.00."""
    valid_asks = [(p, q) for p, q in asks.items() if q > 1e-6 and 0.0 < p <= 1.0]
    valid_bids = [(p, q) for p, q in bids.items() if q > 1e-6 and 0.0 <= p < 1.0]
    best_ask = min((p for p, _ in valid_asks), default=1.0)
    best_bid = max((p for p, _ in valid_bids), default=0.0)
    ask_usd_lt99 = sum(p * q for p, q in valid_asks if p < 0.99)
    ask_usd_lt995 = sum(p * q for p, q in valid_asks if p < 0.995)
    ask_usd_lt100 = sum(p * q for p, q in valid_asks if p < 1.0)
    rent_lt99 = sum((1.0 - p) * q for p, q in valid_asks if p < 0.99)
    rent_lt995 = sum((1.0 - p) * q for p, q in valid_asks if p < 0.995)
    rent_lt100 = sum((1.0 - p) * q for p, q in valid_asks if p < 1.0)
    return {
        "best_ask": round(best_ask, 4),
        "best_bid": round(best_bid, 4),
        "spread": round(max(0.0, best_ask - best_bid), 4),
        "ask_usd_lt99": round(ask_usd_lt99, 2),
        "ask_usd_lt995": round(ask_usd_lt995, 2),
        "ask_usd_lt100": round(ask_usd_lt100, 2),
        "rent_lt99": round(rent_lt99, 2),
        "rent_lt995": round(rent_lt995, 2),
        "rent_lt100": round(rent_lt100, 2),
    }


def process_pmxt_hour(hr_key: str, markets_in_hr: list[dict[str, Any]], flagship_cids: set[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Zero-disk remote Polars scan of one PMXT hourly parquet; reconstruct exact L2 winning-token books."""
    # hr_key format: "2026/05/18/2026-05-18T20"
    parts = hr_key.split("/")
    url = f"{PMXT_BASE}/{parts[0]}/{parts[1]}/{parts[2]}/polymarket_orderbook_{parts[3]}.parquet"
    target_bytes = [m["cid"].encode("ascii") for m in markets_in_hr]

    cache_dir = DATA / "pmxt_hr_cache"
    cache_dir.mkdir(exist_ok=True)
    safe_key = hr_key.replace("/", "_")
    cpath = cache_dir / f"{safe_key}.json"
    if cpath.exists():
        cached = json.loads(cpath.read_text())
        return cached["results"], cached["sweeps"]

    try:
        df = (
            pl.scan_parquet(url, storage_options={"timeout": "45s", "connect_timeout": "15s"})
            .filter(pl.col("market").is_in(target_bytes))
            .select(["timestamp", "market", "event_type", "asset_id", "bids", "asks", "price", "size", "side", "best_bid", "best_ask"])
            .collect()
        )
    except Exception as e:
        print(f"  WARN hour {hr_key} failed: {str(e)[:90]}", flush=True)
        return [], {}

    if df.height == 0:
        return [], {}

    # Convert timestamp to integer milliseconds and market bytes to lowercase string
    df = df.with_columns(
        pl.col("timestamp").dt.epoch("ms").alias("ts_ms"),
        pl.col("market").cast(pl.String).str.to_lowercase().alias("cid"),
    ).sort("ts_ms")

    results = []
    sweeps: dict[str, Any] = {}
    checkpoints = [-60, -15, -5, 0, 15, 60]

    for m in markets_in_hr:
        cid = m["cid"]
        win_tok = m["win_token"]
        prop_ts = int(m["prop1_ts"])
        prop_ms = prop_ts * 1000

        sub = df.filter((pl.col("cid") == cid) & (pl.col("asset_id") == win_tok))
        if sub.height == 0:
            continue

        asks: dict[float, float] = {}
        bids: dict[float, float] = {}
        has_book = False
        last_best_ask: float | None = None
        last_best_bid: float | None = None

        # Pre-compute event counts for active vs frozen-book verification
        n_ev_pre300 = int(sub.filter((pl.col("ts_ms") >= prop_ms - 300_000) & (pl.col("ts_ms") <= prop_ms)).height)
        n_ev_pre60 = int(sub.filter((pl.col("ts_ms") >= prop_ms - 60_000) & (pl.col("ts_ms") <= prop_ms)).height)
        n_ev_post60 = int(sub.filter((pl.col("ts_ms") > prop_ms) & (pl.col("ts_ms") <= prop_ms + 60_000)).height)
        n_trades_near = int(sub.filter((pl.col("event_type") == "last_trade_price") & (pl.col("ts_ms") >= prop_ms - 300_000) & (pl.col("ts_ms") <= prop_ms + 60_000)).height)

        cp_idx = 0
        cp_metrics: dict[int, dict[str, float]] = {}
        sweep_1s: dict[int, tuple[float, float, float]] = {}  # rel_s -> (best_bid, best_ask, rent_lt100)
        is_flag = cid in flagship_cids

        for r in sub.iter_rows(named=True):
            tms = int(r["ts_ms"])
            # Emit any checkpoints we just crossed BEFORE applying this event
            while cp_idx < len(checkpoints) and tms > prop_ms + checkpoints[cp_idx] * 1000:
                cp = checkpoints[cp_idx]
                if has_book:
                    cp_metrics[cp] = compute_book_metrics(asks, bids)
                elif last_best_ask is not None:
                    cp_metrics[cp] = {
                        "best_ask": round(last_best_ask, 4),
                        "best_bid": round(last_best_bid or 0.0, 4),
                        "spread": round(max(0.0, last_best_ask - (last_best_bid or 0.0)), 4),
                        "ask_usd_lt99": -1.0, "ask_usd_lt995": -1.0, "ask_usd_lt100": -1.0,
                        "rent_lt99": -1.0, "rent_lt995": -1.0, "rent_lt100": -1.0,
                    }
                cp_idx += 1

            ev = r["event_type"]
            if ev == "book":
                asks.clear()
                bids.clear()
                if r["asks"]:
                    try:
                        for p_s, q_s in json.loads(r["asks"]):
                            q = float(q_s)
                            if q > 0:
                                asks[round(float(p_s), 4)] = q
                    except Exception:
                        pass
                if r["bids"]:
                    try:
                        for p_s, q_s in json.loads(r["bids"]):
                            q = float(q_s)
                            if q > 0:
                                bids[round(float(p_s), 4)] = q
                    except Exception:
                        pass
                has_book = True
                if asks:
                    last_best_ask = min(asks.keys())
                if bids:
                    last_best_bid = max(bids.keys())
            elif ev == "price_change":
                if r["price"] is not None and r["size"] is not None and r["side"]:
                    p = round(float(r["price"]), 4)
                    q = float(r["size"])
                    side_u = str(r["side"]).upper()
                    book = asks if side_u == "SELL" else bids
                    if q <= 1e-9:
                        book.pop(p, None)
                    else:
                        book[p] = q
                if r["best_ask"] is not None:
                    last_best_ask = float(r["best_ask"])
                if r["best_bid"] is not None:
                    last_best_bid = float(r["best_bid"])

            if is_flag and prop_ms - 60_000 <= tms <= prop_ms + 30_000:
                rel_s = int((tms - prop_ms) // 1000)
                if has_book:
                    bm = compute_book_metrics(asks, bids)
                    sweep_1s[rel_s] = (bm["best_bid"], bm["best_ask"], bm["rent_lt100"])
                elif last_best_ask is not None:
                    sweep_1s[rel_s] = (round(last_best_bid or 0.0, 4), round(last_best_ask, 4), -1.0)

        # Fill remaining checkpoints using final state
        while cp_idx < len(checkpoints):
            cp = checkpoints[cp_idx]
            if has_book:
                cp_metrics[cp] = compute_book_metrics(asks, bids)
            elif last_best_ask is not None:
                cp_metrics[cp] = {
                    "best_ask": round(last_best_ask, 4),
                    "best_bid": round(last_best_bid or 0.0, 4),
                    "spread": round(max(0.0, last_best_ask - (last_best_bid or 0.0)), 4),
                    "ask_usd_lt99": -1.0, "ask_usd_lt995": -1.0, "ask_usd_lt100": -1.0,
                    "rent_lt99": -1.0, "rent_lt995": -1.0, "rent_lt100": -1.0,
                }
            cp_idx += 1

        if -5 not in cp_metrics or 0 not in cp_metrics:
            continue

        row: dict[str, Any] = {
            "cid": cid,
            "segment": m["segment"],
            "own_prop1": bool(m["own_prop1"]),
            "cluster": m["cluster"],
            "prop1_ts": prop_ts,
            "mkt_vol": float(m["vol"]),
            "question": m["question"][:120],
            "has_full_book": has_book and (cp_metrics[-5]["rent_lt100"] >= 0),
            "n_ev_pre300": n_ev_pre300,
            "n_ev_pre60": n_ev_pre60,
            "n_ev_post60": n_ev_post60,
            "n_trades_near": n_trades_near,
            # Dead/frozen sports book guard: active if >=2 WS updates near proposal OR ask already >=0.98
            "is_active_book": (n_ev_pre300 + n_ev_post60 >= 2) and not (cp_metrics[-5]["best_ask"] < 0.95 and n_ev_pre60 == 0 and n_ev_post60 == 0),
        }
        for cp in checkpoints:
            cm = cp_metrics.get(cp)
            sfx = f"m{abs(cp)}" if cp < 0 else f"p{cp}"
            row[f"ask_{sfx}"] = cm["best_ask"] if cm else None
            row[f"bid_{sfx}"] = cm["best_bid"] if cm else None
            row[f"depth99_{sfx}"] = cm["ask_usd_lt99"] if cm else None
            row[f"depth995_{sfx}"] = cm["ask_usd_lt995"] if cm else None
            row[f"depth100_{sfx}"] = cm["ask_usd_lt100"] if cm else None
            row[f"rent99_{sfx}"] = cm["rent_lt99"] if cm else None
            row[f"rent995_{sfx}"] = cm["rent_lt995"] if cm else None
            row[f"rent100_{sfx}"] = cm["rent_lt100"] if cm else None
        results.append(row)

        if is_flag and len(sweep_1s) >= 5:
            sweeps[cid] = {
                "cid": cid,
                "cluster": m["cluster"],
                "segment": m["segment"],
                "question": m["question"],
                "prop1_ts": prop_ts,
                "fill_dt": m.get("dt_s"),
                "fill_p": m.get("avg_buy_p"),
                "buy_cost": m.get("buy_cost"),
                "rows": [[s, v[0], v[1], v[2]] for s, v in sorted(sweep_1s.items())],
            }

    cpath.write_text(json.dumps({"results": results, "sweeps": sweeps}))
    return results, sweeps


def main() -> None:
    t0 = time.time()
    rec = pl.read_parquet(DATA / "reconciled_own_and_cf_positions.parquet").filter(pl.col("resolved"))
    # PMXT normalized v2 coverage: 2026-05-01 (1777593600) .. 2026-08-10 (1786320000), safely inside the hour (minute 02..57)
    in_pmxt = (
        rec.filter(
            (pl.col("prop1_ts") >= 1777593600)
            & (pl.col("prop1_ts") <= 1786320000)
            & ((pl.col("prop1_ts") % 3600) >= 120)
            & ((pl.col("prop1_ts") % 3600) <= 3480)
        )
        .sort("buy_cost", descending=True)
        .unique(subset=["cid"], keep="first")
        .with_columns(
            pl.from_epoch("prop1_ts", time_unit="s").dt.strftime("%Y/%m/%d/%Y-%m-%dT%H").alias("hr_key")
        )
    )

    # Select flagship own-proposal front-runs ([-60s, 0s]) across DIVERSE categories for Figure 4a!
    flag_df = (
        rec.filter(
            pl.col("own_prop1") & pl.col("resolved")
            & (pl.col("prop1_ts") >= 1777593600) & (pl.col("prop1_ts") <= 1786320000)
            & ((pl.col("prop1_ts") % 3600) >= 120) & ((pl.col("prop1_ts") % 3600) <= 3480)
            & (pl.col("dt_s") >= -60) & (pl.col("dt_s") <= 0)
            & (pl.col("buy_cost") >= 1500)
        )
        .sort("buy_cost", descending=True)
        .unique(subset=["cid"], keep="first")
        .with_columns(pl.from_epoch("prop1_ts", time_unit="s").dt.strftime("%Y/%m/%d/%Y-%m-%dT%H").alias("hr_key"))
    )
    # Pick top 3 per category (up to 15 flagship candidates)
    flag_rows = []
    for seg in ["other", "politics_geo", "macro_kpi_fin", "culture_social", "crypto", "sports_esports"]:
        sub = flag_df.filter(pl.col("segment") == seg).head(3).to_dicts()
        flag_rows.extend(sub)
    flag_cids = {r["cid"] for r in flag_rows}
    flag_hrs = {r["hr_key"] for r in flag_rows}

    # Select 30 diverse high-density hours covering ALL 7 categories (prioritizing no-feed categories too!)
    nf_hrs = (
        in_pmxt.filter(pl.col("segment").is_in(["politics_geo", "culture_social", "macro_kpi_fin", "weather", "crypto"]))
        .group_by("hr_key").agg(n_nf=pl.len())
        .sort("n_nf", descending=True)
        .head(20)["hr_key"].to_list()
    )
    all_hrs = (
        in_pmxt.group_by("hr_key").agg(n=pl.len())
        .sort("n", descending=True)
        .head(15)["hr_key"].to_list()
    )
    selected_hrs = sorted(set(flag_hrs) | set(nf_hrs) | set(all_hrs))[:40]
    sampled = in_pmxt.filter(pl.col("hr_key").is_in(selected_hrs))
    # Cap per hour at 40 markets (prioritizing non-sports + flagship cids so every category gets rich sample!)
    by_hr: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for hr in selected_hrs:
        sub = sampled.filter(pl.col("hr_key") == hr)
        # Always include flagship cids first, then no-feed/crypto/macro/weather, then sports
        s_flag = sub.filter(pl.col("cid").is_in(list(flag_cids))).to_dicts()
        s_nf = sub.filter((~pl.col("cid").is_in(list(flag_cids))) & (pl.col("segment") != "sports_esports")).head(30).to_dicts()
        s_sp = sub.filter((~pl.col("cid").is_in(list(flag_cids))) & (pl.col("segment") == "sports_esports")).head(15).to_dicts()
        by_hr[hr] = s_flag + s_nf + s_sp

    all_target_cids = sorted({m["cid"] for ms in by_hr.values() for m in ms})
    print(f"Selected {len(selected_hrs)} PMXT hours covering {len(all_target_cids):,} resolved MOOV2 markets across all 7 categories", flush=True)

    tok_map = fetch_winning_token_ids(all_target_cids)
    # Attach win_token to each market dict
    for hr in list(by_hr.keys()):
        enriched = []
        for m in by_hr[hr]:
            tk = tok_map.get(m["cid"])
            if tk:
                m["win_token"] = tk["win_token"]
                enriched.append(m)
        by_hr[hr] = enriched

    all_res = []
    all_sweeps: dict[str, Any] = {}
    # Process hours sequentially (or 3 workers max!) to keep RAM < 500 MB and ZERO temp disk!
    done = 0
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(process_pmxt_hour, hr, ms, flag_cids): hr for hr, ms in by_hr.items() if ms}
        for f in as_completed(futs):
            done += 1
            res, sw = f.result()
            all_res.extend(res)
            all_sweeps.update(sw)
            if done % 4 == 0 or done == len(futs):
                print(f"  PMXT hours {done:2d}/{len(futs)} | matched markets={len(all_res):,} | sweeps={len(all_sweeps)} ({time.time()-t0:.1f}s)", flush=True)

    mdf = pl.DataFrame(all_res)
    # Join clean re-classified segment & exact is_disputed from Stage 3 reconciliation (reproducible!)
    rec_meta = (
        rec.select(["cid", "segment", "is_disputed"])
        .unique(subset=["cid"], keep="first")
        .rename({"segment": "clean_segment"})
    )
    mdf = (
        mdf.join(rec_meta, on="cid", how="left")
        .with_columns(
            pl.coalesce([pl.col("clean_segment"), pl.col("segment")]).alias("segment"),
            pl.col("is_disputed").fill_null(False),
            # Strictly symmetric, outcome-independent activity filter (no conditioning on best_ask!)
            (pl.col("n_ev_pre60") + pl.col("n_ev_post60") >= 2).alias("is_sym_active"),
            (pl.col("ask_m5") < 1.0).alias("has_quoted_ask_m5"),
            ((pl.col("ask_m5") >= 1.0) & (pl.col("bid_m5") >= 0.98)).alias("is_swept_empty_m5"),
        )
        .drop("clean_segment")
    )
    mdf.write_parquet(DATA / "pmxt_stale_liquidity_markets.parquet")
    (DATA / "pmxt_flagship_sweeps.json").write_text(json.dumps(all_sweeps, indent=2))

    fb = mdf.filter(pl.col("has_full_book"))
    und_all = fb.filter(~pl.col("is_disputed"))
    act = fb.filter(pl.col("is_sym_active"))
    und = act.filter(~pl.col("is_disputed"))
    dsp = act.filter(pl.col("is_disputed"))
    und_quoted = und.filter(pl.col("has_quoted_ask_m5"))

    def _ts_curve(df: pl.DataFrame) -> dict[str, Any]:
        if df.height == 0:
            return {}
        out = {}
        for sfx in ["m60", "m15", "m5", "p0", "p15", "p60"]:
            out[sfx] = {
                "ask_med": round(float(df[f"ask_{sfx}"].median()), 4),
                "pct_ge99": round(float((df[f"ask_{sfx}"] >= 0.99).mean() * 100), 1),
                "depth99_p50": round(float(df[f"depth99_{sfx}"].median()), 2),
                "depth99_p90": round(float(df[f"depth99_{sfx}"].quantile(0.9)), 2),
                "rent99_p50": round(float(df[f"rent99_{sfx}"].median()), 2),
                "rent99_p90": round(float(df[f"rent99_{sfx}"].quantile(0.9)), 2),
                "rent99_mean": round(float(df[f"rent99_{sfx}"].mean()), 2),
                "rent100_p50": round(float(df[f"rent100_{sfx}"].median()), 2),
                "rent100_p90": round(float(df[f"rent100_{sfx}"].quantile(0.9)), 2),
                "rent100_mean": round(float(df[f"rent100_{sfx}"].mean()), 2),
            }
        return out

    def _summarize(df: pl.DataFrame) -> dict[str, Any]:
        if df.height == 0:
            return {"n": 0}
        return {
            "n": df.height,
            "ask_m60_med": round(float(df["ask_m60"].median()), 4),
            "ask_m5_med": round(float(df["ask_m5"].median()), 4),
            "ask_p0_med": round(float(df["ask_p0"].median()), 4),
            "ask_p60_med": round(float(df["ask_p60"].median()), 4),
            "pct_ge99_m60": round(float((df["ask_m60"] >= 0.99).mean() * 100), 1),
            "pct_ge99_m5": round(float((df["ask_m5"] >= 0.99).mean() * 100), 1),
            "pct_quoted_ask_m5": round(float(df["has_quoted_ask_m5"].mean() * 100), 1),
            "pct_swept_empty_m5": round(float(df["is_swept_empty_m5"].mean() * 100), 1),
            "depth99_m5_p50": round(float(df["depth99_m5"].median()), 2),
            "depth99_m5_p90": round(float(df["depth99_m5"].quantile(0.90)), 2),
            "rent99_m5_p50": round(float(df["rent99_m5"].median()), 2),
            "rent99_m5_p90": round(float(df["rent99_m5"].quantile(0.90)), 2),
            "rent99_m5_mean": round(float(df["rent99_m5"].mean()), 2),
            "rent100_m5_p50": round(float(df["rent100_m5"].median()), 2),
            "rent100_m5_p90": round(float(df["rent100_m5"].quantile(0.90)), 2),
            "rent100_m5_mean": round(float(df["rent100_m5"].mean()), 2),
        }

    feed_segs = ["crypto", "sports_esports", "macro_kpi_fin", "weather"]
    nofeed_segs = ["politics_geo", "culture_social", "other"]
    und_by_seg = {seg: _summarize(und.filter(pl.col("segment") == seg)) for seg in sorted(und["segment"].unique().to_list())}

    summary = {
        "n_hours_scanned": len(by_hr),
        "n_total_matched_markets": mdf.height,
        "n_full_book_markets": fb.height,
        "n_sym_active_books": act.height,
        "n_sym_active_undisputed": und.height,
        "n_sym_active_disputed": dsp.height,
        "n_quiet_excluded": fb.height - act.height,
        "undisputed_sym_active": _summarize(und),
        "undisputed_all_full_books": _summarize(und_all),
        "undisputed_quoted_asks_only": _summarize(und_quoted),
        "disputed_sym_active": _summarize(dsp),
        "undisputed_feed": _summarize(und.filter(pl.col("segment").is_in(feed_segs))),
        "undisputed_nofeed": _summarize(und.filter(pl.col("segment").is_in(nofeed_segs))),
        "undisputed_by_segment": und_by_seg,
        "curves": {
            "undisputed_active": {"n": und.height, "t": _ts_curve(und)},
            "undisputed_feed": {"n": und.filter(pl.col("segment").is_in(feed_segs)).height, "t": _ts_curve(und.filter(pl.col("segment").is_in(feed_segs)))},
            "undisputed_nofeed": {"n": und.filter(pl.col("segment").is_in(nofeed_segs)).height, "t": _ts_curve(und.filter(pl.col("segment").is_in(nofeed_segs)))},
            "disputed_active": {"n": dsp.height, "t": _ts_curve(dsp)},
        },
        "flagship_sweeps_captured": len(all_sweeps),
    }
    (DATA / "pmxt_stale_liquidity_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n================ PUBLIC PMXT PRE-PROPOSAL L2 DEPTH SUMMARY ({time.time()-t0:.1f}s) ================", flush=True)
    print(json.dumps(summary, indent=2))
    print("\nCaptured flagship sweeps:")
    for cid, sw in all_sweeps.items():
        print(f"  {cid[:12]} | {sw['cluster']:18s} | {sw['segment']:14s} | dt={sw['fill_dt']} | p={sw['fill_p']} | ${sw['buy_cost']} | n_pts={len(sw['rows'])} | {sw['question'][:45]}")


if __name__ == "__main__":
    main()
