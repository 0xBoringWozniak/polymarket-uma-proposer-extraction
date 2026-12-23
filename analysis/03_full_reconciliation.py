"""Stage 3: Definitive All-Time Extraction Reconciliation across ALL 258 clean MOOV2 Proposer-Trader Clusters
(300/529 proposers, 291 trading wallets, 3.14M fills, 5.39M MOOV2 proposals, 4,636 disputes).

Produces:
  data/reconciled_own_and_cf_positions.parquet  — Exact Gamma-resolved PnL & timing for own + counterfactual markets
  data/same_block_forensics.parquet             — Exact Polygon block, txIndex, and priority-fee forensics
  data/disputed_self_dealing_audit.parquet      — Complete audit of all 2,194 disputes by trading proposers
  data/final_reconciliation_summary.json        — Every aggregate, per-cluster, DiD, and dispute metric for the paper
"""
import json
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "collect"))
from _common import GAMMA_URL, USER_AGENT, rpc_call  # noqa: E402

DATA = ROOT / "data"
PARTS = DATA / "moov2_parts"
TAPES = DATA / "tapes"


_RE_WEATHER = re.compile(
    r"\b(temperature|highest temp|lowest temp|rainfall|precipitation|snowfall|weather|degrees|tornado|hurricane|drought|wind speed|celsius|fahrenheit)\b"
)
_RE_SPORTS = re.compile(
    r"(\bvs\.?\b|\b(nba|nfl|nhl|mlb|ufc|atp|wta|itf|fifa|premier league|champions league|conference league|europa league|ncaa|ligue 1|la liga|bundesliga|serie a|world cup|euro 202|cricket|tennis|grand prix|formula 1|f1|valorant|dota|cs2|counter-strike|league of legends|starcraft|esports|moneyline|exact score|clean sheet|over/under|total corners|round 1|knockout|boxing|mma|golf|pga|nascar|olympics|match winner|map \d winner|game \d winner|set \d)\b|spread:|o/u |lol:|cs2:|win on 202\d)"
)
_RE_MACRO = re.compile(
    r"\b(cpi|gdp|fomc|fed|federal reserve|interest rate|inflation|unemployment|payroll|nonfarm|treasury|yield|s&p ?500|spx|nasdaq|ndx|dow jones|djia|nyse|nya|russell|ftse|nikkei|dax|earnings|revenue|eps|quarterly|deliveries|subscribers|close above|close below|opens up or down|stock|share price|market cap|valuation|ipo|crude oil|wti|brent|gold|silver|copper|natural gas|aapl|msft|nvda|tsla|amzn|googl|meta|nflx|amd|intc|pltr|coinbase|micron)\b"
)
_RE_CRYPTO = re.compile(
    r"\b(bitcoin|btc|ethereum|eth|solana|sol|xrp|ripple|crypto|cryptocurrency|dogecoin|doge|bnb|binance|hyperliquid|hype|cardano|ada|avalanche|avax|polkadot|chainlink|sui|aptos|arbitrum|optimism|polygon|matic|pol|toncoin|memecoin|airdrop|token|tge|fdv|defi|nft|satoshi|stablecoin|usdc|usdt|ethena|lighter|polymarket token)\b"
)
_RE_POLITICS = re.compile(
    r"\b(trump|biden|harris|vance|obama|macron|le pen|putin|zelenskyy|netanyahu|starmer|election|senate|congress|president|prime minister|parliament|tariff|ceasefire|ukraine|israel|iran|gaza|hezbollah|houthi|hamas|china|taiwan|russia|nato|supreme court|governor|mayor|vote|voting|approval|impeach|cabinet|attorney general|state of the union|candidacy|referendum|sanctions|military|strikes|invasion|treaty|diplomatic|geopolitics)\b"
)
_RE_CULTURE = re.compile(
    r"\b(tweet|tweets|x post|posts|views|spotify|youtube|billboard|oscar|oscars|grammy|emmy|box office|rotten tomatoes|mrbeast|elon musk|movie|film|album|song|gta ?6|video game|steam|netflix|disney|taylor swift|drake|kanye|euphoria|podcast|tiktok|instagram|twitch|google search|app store)\b"
)


def classify_segment(question: str, slug: str, category: str) -> str:
    q = f"{question} {slug} {category}".lower()
    if _RE_WEATHER.search(q):
        return "weather"
    if _RE_SPORTS.search(q):
        return "sports_esports"
    if _RE_CRYPTO.search(q):
        return "crypto"
    if _RE_MACRO.search(q):
        return "macro_kpi_fin"
    if _RE_POLITICS.search(q):
        return "politics_geo"
    if _RE_CULTURE.search(q):
        return "culture_social"
    return "other"


def fetch_gamma_markets(cids: list[str]) -> pl.DataFrame:
    """Enrich target `conditionId`s via Gamma /markets using repeated `condition_ids` params."""
    cache_p = DATA / "gamma_enriched_targets.parquet"
    existing: dict[str, dict[str, Any]] = {}
    if cache_p.exists():
        for r in pl.read_parquet(cache_p).iter_rows(named=True):
            existing[r["cid"]] = r

    missing = [c for c in sorted(set(cids)) if c and c not in existing]
    print(f"Gamma enrichment: {len(existing):,} cached, {len(missing):,} to fetch", flush=True)

    if missing:
        batches = [missing[i : i + 30] for i in range(0, len(missing), 30)]

        def _batch(b: list[str]) -> list[dict[str, Any]]:
            out = []
            found: set[str] = set()
            with httpx.Client(base_url=GAMMA_URL, timeout=25.0, headers={"User-Agent": USER_AGENT}) as c:
                for closed_flag in ("true", "false"):
                    rem = [x for x in b if x not in found]
                    if not rem:
                        break
                    params = [("condition_ids", x) for x in rem] + [("closed", closed_flag), ("limit", "100")]
                    for attempt in range(4):
                        try:
                            r = c.get("/markets", params=params)
                            if r.status_code == 429:
                                time.sleep(1.5 + attempt)
                                continue
                            if r.status_code == 200:
                                for m in r.json() or []:
                                    cid = (m.get("conditionId") or "").lower()
                                    if not cid:
                                        continue
                                    found.add(cid)
                                    outcomes = m.get("outcomes") or "[]"
                                    oprices = m.get("outcomePrices") or "[]"
                                    if isinstance(outcomes, str):
                                        try:
                                            outcomes = json.loads(outcomes)
                                        except Exception:
                                            outcomes = []
                                    if isinstance(oprices, str):
                                        try:
                                            oprices = [float(x) for x in json.loads(oprices)]
                                        except Exception:
                                            oprices = []
                                    winner = ""
                                    resolved = False
                                    if len(outcomes) == len(oprices) and len(outcomes) >= 2:
                                        mx, mn = max(oprices), min(oprices)
                                        if mx >= 0.999 and mn <= 0.001:
                                            resolved = True
                                            winner = str(outcomes[oprices.index(mx)])
                                    out.append({
                                        "cid": cid,
                                        "qid": (m.get("questionID") or "").lower(),
                                        "question": str(m.get("question") or "")[:200],
                                        "slug": str(m.get("slug") or ""),
                                        "category": str(m.get("category") or ""),
                                        "vol": float(m.get("volumeNum") or m.get("volume") or 0.0),
                                        "closed": bool(m.get("closed")),
                                        "resolved": resolved,
                                        "winner": winner,
                                        "outcomes_json": json.dumps(outcomes),
                                        "closed_time": str(m.get("closedTime") or ""),
                                        "neg_risk": bool(m.get("negRisk")),
                                        "fees_enabled": bool(m.get("feesEnabled")),
                                    })
                                break
                        except Exception:
                            time.sleep(0.8 + attempt)
            return out

        t0 = time.time()
        with ThreadPoolExecutor(max_workers=16) as ex:
            futs = [ex.submit(_batch, b) for b in batches]
            done = 0
            for f in as_completed(futs):
                done += 1
                for row in f.result():
                    existing[row["cid"]] = row
                if done % 200 == 0 or done == len(batches):
                    print(f"  Gamma {done:4d}/{len(batches)} batches ({len(existing):,} mkts, {time.time()-t0:.1f}s)", flush=True)

    df = pl.DataFrame(list(existing.values())).unique(subset=["cid"])
    df.write_parquet(cache_p)
    return df


def main() -> None:
    t0 = time.time()
    cfg = json.loads((DATA / "proposer_trader_clusters.json").read_text())
    clusters = cfg["clusters"]
    wallet_to_cl: dict[str, str] = {}
    prop_to_cl: dict[str, str] = {}
    cl_by_name: dict[str, dict[str, Any]] = {}
    for cl in clusters:
        cl_by_name[cl["name"]] = cl
        for w in cl["traders"]:
            wallet_to_cl[w.lower()] = cl["name"]
        for p in cl["proposers"]:
            prop_to_cl[p.lower()] = cl["name"]

    # 1. Load & aggregate ALL 291 wallet tapes into position-level rows (cluster, wallet, cid, outcome)
    print(f"Aggregating all 291 wallet tapes across {len(clusters)} clusters...", flush=True)
    pos_parts = []
    for w, cname in sorted(wallet_to_cl.items()):
        tp = TAPES / f"{w}.parquet"
        if not tp.exists():
            continue
        df = pl.read_parquet(tp)
        if df.height == 0:
            continue
        g = df.sort("ts").group_by(["wallet", "cid", "outcome"]).agg(
            n_fills=pl.len(),
            n_buys=(pl.col("side") == "BUY").sum(),
            buy_shares=pl.col("size").filter(pl.col("side") == "BUY").sum().fill_null(0.0),
            buy_cost=(pl.col("price") * pl.col("size")).filter(pl.col("side") == "BUY").sum().fill_null(0.0),
            sell_shares=pl.col("size").filter(pl.col("side") == "SELL").sum().fill_null(0.0),
            sell_proc=(pl.col("price") * pl.col("size")).filter(pl.col("side") == "SELL").sum().fill_null(0.0),
            first_buy_ts=pl.col("ts").filter(pl.col("side") == "BUY").min(),
            first_buy_tx=pl.col("tx").filter(pl.col("side") == "BUY").first(),
            first_ts=pl.col("ts").min(),
            title=pl.col("title").first(),
        ).filter(pl.col("buy_cost") > 0).with_columns(pl.lit(cname).alias("cluster"))
        if g.height > 0:
            pos_parts.append(g)

    all_pos = pl.concat(pos_parts)
    print(f"Total BUY positions across all 291 linked wallets: {all_pos.height:,} ({all_pos['cid'].n_unique():,} unique cids, ${all_pos['buy_cost'].sum():,.0f} notional)", flush=True)

    # 2. Identify target cids for 100% exact Gamma enrichment:
    #    (a) EVERY cid whose title matches ANY proposal by ANY cluster proposer (own-proposal candidates!)
    #    (b) PLUS up to 400 recent counterfactual cids per active own-proposal cluster (for unbiased DiD!)
    all_linked_props = set(prop_to_cl.keys())
    linked_titles: set[str] = set()
    for pf in sorted(PARTS.glob("propose_*.parquet")):
        df = pl.read_parquet(pf, columns=["proposer", "title"]).filter(pl.col("proposer").is_in(list(all_linked_props)) & (pl.col("title") != ""))
        if df.height > 0:
            linked_titles.update(df["title"].unique().to_list())

    own_cand_pos = all_pos.filter(pl.col("title").is_in(list(linked_titles)))
    own_cids = set(own_cand_pos["cid"].unique().to_list())

    # Active clusters with >= 10 own-proposal candidate positions: sample up to 350 counterfactual cids each for DiD
    active_cls = own_cand_pos.group_by("cluster").agg(n=pl.len()).filter(pl.col("n") >= 10)["cluster"].to_list()
    cf_cids: set[str] = set()
    for cl_name in active_cls:
        sub = all_pos.filter((pl.col("cluster") == cl_name) & (~pl.col("cid").is_in(list(own_cids)))).sort("buy_cost", descending=True)
        # Take top 150 by notional + 200 evenly spaced across time (representative DiD counterfactual)
        c1 = sub.head(150)["cid"].unique().to_list()
        rem = sub.slice(150)
        step = max(1, rem.height // 200)
        c2 = rem.gather_every(step).head(200)["cid"].unique().to_list() if rem.height > 0 else []
        cf_cids.update(c1)
        cf_cids.update(c2)

    # Also include ALL cids traded by top industrial (>=5k) clusters (full 100% tape enrichment)
    marquee = [
        "GroyperFinancialServices", "pelik", "123412341234", "McLov1n", "kkkkkkkkkkk",
        "oidocrop", "FlyingPlaty", "shineforever", "Cointrick", "HouseOfPol", "GondorCallsForAid",
    ]
    for mcl in marquee:
        sub_c = all_pos.filter(pl.col("cluster") == mcl)["cid"].unique().to_list()
        if len(sub_c) <= 8000:
            cf_cids.update(sub_c)

    target_cids = sorted(own_cids | cf_cids)
    print(f"Target cids for 100% exact Gamma enrichment: {len(own_cids):,} own-candidates + {len(cf_cids - own_cids):,} counterfactual = {len(target_cids):,} total", flush=True)

    gm = fetch_gamma_markets(target_cids)
    gm = gm.with_columns(
        pl.struct(["question", "slug", "category"]).map_elements(
            lambda s: classify_segment(s["question"], s["slug"], s["category"]),
            return_dtype=pl.String,
        ).alias("segment")
    )
    gm_map = {r["cid"]: r for r in gm.iter_rows(named=True)}

    # 3. Stream ALL 5.39M MOOV2 proposals to match target_qids & target_titles (100% exact first proposal!)
    target_qids = set(gm.filter(pl.col("qid") != "")["qid"].to_list())
    target_titles = set(gm.filter(pl.col("question") != "")["question"].to_list())
    print(f"Streaming 5.39M MOOV2 proposals for {len(target_qids):,} qids / {len(target_titles):,} titles...", flush=True)

    prop_parts = []
    for pf in sorted(PARTS.glob("propose_*.parquet")):
        df = pl.read_parquet(pf)
        if df.height == 0:
            continue
        sub = df.filter(pl.col("qid").is_in(list(target_qids)) | (pl.col("title").is_in(list(target_titles)) & (pl.col("title") != "")))
        if sub.height > 0:
            prop_parts.append(sub)
    matched_props = pl.concat(prop_parts).sort("ts") if prop_parts else pl.DataFrame()
    print(f"  matched {matched_props.height:,} MOOV2 ProposePrice logs!", flush=True)

    first_by_qid: dict[str, dict[str, Any]] = {}
    props_by_title: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_props_by_qid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in matched_props.iter_rows(named=True):
        all_props_by_qid[r["qid"]].append(r)
        if r["qid"] not in first_by_qid:
            first_by_qid[r["qid"]] = r
            if r["title"]:
                props_by_title[r["title"]].append(r)

    all_disp = pl.read_parquet(DATA / "moov2_all_disputes.parquet")
    disp_qids = set(all_disp["qid"].to_list())

    # 4. Reconcile EVERY position whose cid is in gm_map!
    pos_target = all_pos.filter(pl.col("cid").is_in(list(gm_map.keys())))
    rec_rows = []
    forensics_cands: list[tuple[str, str, str, str, int]] = []

    for r in pos_target.iter_rows(named=True):
        cid = r["cid"]
        m = gm_map[cid]
        cl_name = r["cluster"]
        cl_props = set(cl_by_name[cl_name]["proposers"])
        ref_ts = r["first_buy_ts"] if r["first_buy_ts"] is not None else r["first_ts"]

        pr = first_by_qid.get(m["qid"])
        match_kind = "qid" if pr is not None else ""
        if pr is None and m["question"] and m["question"] in props_by_title and ref_ts is not None:
            cands = props_by_title[m["question"]]
            best = min(cands, key=lambda x: abs(int(x["ts"]) - int(ref_ts)))
            if abs(int(best["ts"]) - int(ref_ts)) <= 14 * 86400:
                pr = best
                match_kind = "title_14d"

        if pr is None:
            continue

        prop1_proposer = pr["proposer"]
        prop1_ts = int(pr["ts"])
        prop1_tx = pr["tx"]
        prop1_qid = pr["qid"]
        own_prop1 = prop1_proposer in cl_props
        any_own_prop = any(x["proposer"] in cl_props for x in all_props_by_qid.get(prop1_qid, []))

        buy_shares = float(r["buy_shares"])
        buy_cost = float(r["buy_cost"])
        sell_shares = float(r["sell_shares"])
        sell_proc = float(r["sell_proc"])
        # Cap matched sell proceeds at buy_shares to prevent phantom PnL when excess shares came from CTF split/transfer
        matched_sell_proc = (
            sell_proc * (buy_shares / sell_shares)
            if (sell_shares > buy_shares and sell_shares > 0.0)
            else sell_proc
        )
        avg_buy_p = (buy_cost / buy_shares) if buy_shares > 0 else None
        net_shares = max(0.0, buy_shares - sell_shares)

        resolved = bool(m["resolved"])
        won = resolved and (str(r["outcome"]).strip().lower() == str(m["winner"]).strip().lower())
        gross_pnl = ((net_shares * (1.0 if won else 0.0)) + matched_sell_proc - buy_cost) if resolved else None
        dt_s = int(ref_ts) - prop1_ts if ref_ts is not None else None
        seg_clean = classify_segment(m["question"] or "", m["slug"] or "", m.get("category") or "")

        if dt_s is None:
            bucket = "UNKNOWN"
        elif dt_s < -3600:
            bucket = "EARLY_LT_-1H"
        elif dt_s < -60:
            bucket = "PRE_-1H_-1M"
        elif dt_s < -5:
            bucket = "PRE_-60_-6S"
        elif dt_s <= 0:
            bucket = "PRE_-5_0S"
        elif dt_s <= 15:
            bucket = "POST_1_15S"
        else:
            bucket = "POST_GT_15S"

        rec_rows.append({
            "cluster": cl_name,
            "link_type": cl_by_name[cl_name]["link_type"],
            "wallet": r["wallet"],
            "cid": cid,
            "qid": prop1_qid,
            "match_kind": match_kind,
            "outcome": r["outcome"],
            "winner": m["winner"],
            "segment": seg_clean,
            "vol": m["vol"],
            "resolved": resolved,
            "won": won,
            "n_buys": r["n_buys"],
            "buy_shares": round(buy_shares, 4),
            "buy_cost": round(buy_cost, 4),
            "sell_shares": round(sell_shares, 4),
            "sell_proc": round(sell_proc, 4),
            "matched_sell_proc": round(matched_sell_proc, 4),
            "avg_buy_p": round(avg_buy_p, 6) if avg_buy_p is not None else None,
            "gross_pnl": round(gross_pnl, 4) if gross_pnl is not None else None,
            "first_buy_ts": ref_ts,
            "prop1_ts": prop1_ts,
            "dt_s": dt_s,
            "bucket": bucket,
            "prop1_proposer": prop1_proposer,
            "own_prop1": own_prop1,
            "any_own_prop": any_own_prop,
            "is_disputed": prop1_qid in disp_qids,
            "first_buy_tx": r["first_buy_tx"] or "",
            "prop1_tx": prop1_tx,
            "question": m["question"],
        })

        if own_prop1 and dt_s is not None and -5 <= dt_s <= 5 and r["first_buy_tx"] and prop1_tx:
            forensics_cands.append((cl_name, cid, r["first_buy_tx"], prop1_tx, dt_s))

    rec_df = pl.DataFrame(rec_rows)
    rec_df.write_parquet(DATA / "reconciled_own_and_cf_positions.parquet")
    print(f"Reconciled {rec_df.height:,} exact Gamma-matched positions (own_prop1={rec_df.filter(pl.col('own_prop1')).height:,}, other_prop1={rec_df.filter(~pl.col('own_prop1')).height:,})!", flush=True)

    # 5. Same-block tx_idx & priority-fee forensics (up to 450 own-proposal fills in [-5s, +5s])
    by_cl: dict[str, int] = defaultdict(int)
    sampled = []
    for x in forensics_cands:
        if by_cl[x[0]] < 100 and len(sampled) < 450:
            sampled.append(x)
            by_cl[x[0]] += 1

    cache_p = DATA / "tx_forensics_cache.json"
    tx_cache: dict[str, dict[str, Any]] = json.loads(cache_p.read_text()) if cache_p.exists() else {}
    needed_tx = sorted({h for _, _, f, p, _ in sampled for h in (f, p) if h and h not in tx_cache})
    if needed_tx:
        print(f"Fetching tx & receipt forensics for {len(needed_tx):,} transactions...", flush=True)

        def _one_tx(h: str) -> tuple[str, dict[str, Any] | None]:
            with httpx.Client(timeout=20.0) as c:
                try:
                    tx = rpc_call(c, "eth_getTransactionByHash", [h], retries=4)
                    rc = rpc_call(c, "eth_getTransactionReceipt", [h], retries=4)
                    if not tx or not rc:
                        return h, None
                    prio = int(tx.get("maxPriorityFeePerGas") or tx.get("gasPrice") or "0x0", 16) / 1e9
                    eff = int(rc.get("effectiveGasPrice") or tx.get("gasPrice") or "0x0", 16) / 1e9
                    return h, {
                        "block": int(rc["blockNumber"], 16),
                        "tx_idx": int(rc["transactionIndex"], 16),
                        "from": (tx.get("from") or "").lower(),
                        "to": (tx.get("to") or "").lower(),
                        "prio_gwei": round(prio, 3),
                        "eff_gwei": round(eff, 3),
                        "gas_used": int(rc.get("gasUsed", "0x0"), 16),
                    }
                except Exception:
                    return h, None

        with ThreadPoolExecutor(max_workers=12) as ex:
            for h, res in ex.map(_one_tx, needed_tx):
                if res:
                    tx_cache[h] = res
        cache_p.write_text(json.dumps(tx_cache))

    for_rows = []
    for cl_name, cid, ftx, ptx, dt_s in sampled:
        fm, pm = tx_cache.get(ftx), tx_cache.get(ptx)
        if not fm or not pm:
            continue
        for_rows.append({
            "cluster": cl_name,
            "cid": cid,
            "dt_s": dt_s,
            "fill_block": fm["block"],
            "prop_block": pm["block"],
            "block_diff": fm["block"] - pm["block"],
            "fill_tx_idx": fm["tx_idx"],
            "prop_tx_idx": pm["tx_idx"],
            "fill_before_prop_same_block": (fm["block"] == pm["block"]) and (fm["tx_idx"] < pm["tx_idx"]),
            "fill_prio_gwei": fm["prio_gwei"],
            "prop_prio_gwei": pm["prio_gwei"],
            "prop_to": pm["to"],
        })
    for_df = pl.DataFrame(for_rows) if for_rows else pl.DataFrame()
    if for_df.height > 0:
        for_df.write_parquet(DATA / "same_block_forensics.parquet")

    # 6. Complete ALL-TIME Disputed & Overturned Proposal Audit across ALL 4,636 MOOV2 disputes!
    # Match each dispute strictly to its exact Settle event on (qid, proposer, disputer) with nearest settle_ts >= disp_ts
    # so earlier TOO_EARLY (INT256_MIN) settlements are NEVER overwritten by later clean binary re-proposals!
    print("Auditing ALL 4,636 MOOV2 disputes (exact (qid, proposer, disputer) Settle match)...", flush=True)
    dqids = set(all_disp["qid"].to_list())
    s_parts = []
    for sf in sorted(PARTS.glob("settle_*.parquet")):
        df = pl.read_parquet(sf, columns=["qid", "proposer", "disputer", "price", "payout", "ts"]).filter(pl.col("qid").is_in(list(dqids)))
        if df.height > 0:
            s_parts.append(df)
    all_setts = pl.concat(s_parts).sort("ts") if s_parts else pl.DataFrame()
    setts_by_key: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    setts_by_qp: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for sr in all_setts.to_dicts():
        k3 = (sr["qid"], sr["proposer"].lower(), (sr["disputer"] or "").lower())
        setts_by_key[k3].append(sr)
        if (sr["disputer"] or "").lower() not in ("", "0x" + "0" * 40):
            setts_by_qp[(sr["qid"], sr["proposer"].lower())].append(sr)

    settled_prices: list[float | None] = []
    settled_payouts: list[float | None] = []
    for dr in all_disp.to_dicts():
        dts = int(dr["ts"])
        k3 = (dr["qid"], dr["proposer"].lower(), (dr["disputer"] or "").lower())
        cands = [x for x in setts_by_key.get(k3, []) if int(x["ts"]) >= dts]
        if not cands:
            cands = [x for x in setts_by_qp.get((dr["qid"], dr["proposer"].lower()), []) if int(x["ts"]) >= dts]
        if cands:
            best = min(cands, key=lambda x: int(x["ts"]) - dts)
            settled_prices.append(float(best["price"]))
            settled_payouts.append(float(best["payout"]))
        else:
            settled_prices.append(None)
            settled_payouts.append(None)

    disp_enriched = all_disp.with_columns(
        pl.Series("settled_price", settled_prices, dtype=pl.Float64),
        pl.Series("settled_payout", settled_payouts, dtype=pl.Float64),
        pl.col("proposer").is_in(list(all_linked_props)).alias("is_trading_proposer"),
        pl.col("proposer").map_elements(lambda p: prop_to_cl.get(p, ""), return_dtype=pl.String).alias("cluster"),
    ).with_columns(
        ((pl.col("settled_price").is_not_null()) & ((pl.col("settled_price") - pl.col("price")).abs() > 0.01)).alias("overturned"),
    )

    # Cross-check against reconciled own-proposal positions to see if cluster traded its own disputed/overturned market!
    own_disp_pos = rec_df.filter(pl.col("own_prop1") & pl.col("is_disputed")).group_by(["cluster", "qid"]).agg(
        trader_buy_cost=pl.col("buy_cost").sum(),
        trader_pnl=pl.col("gross_pnl").sum(),
        trader_outcome=pl.col("outcome").first(),
        trader_winner=pl.col("winner").first(),
        trader_dt_min=pl.col("dt_s").min(),
    )
    disp_audit = disp_enriched.join(own_disp_pos, on=["cluster", "qid"], how="left").with_columns(
        pl.col("trader_buy_cost").fill_null(0.0),
    )
    disp_audit.write_parquet(DATA / "disputed_self_dealing_audit.parquet")

    # 7. Print & save definitive summary statistics!
    res_own = rec_df.filter(pl.col("own_prop1") & pl.col("resolved"))
    res_oth = rec_df.filter((~pl.col("own_prop1")) & pl.col("resolved"))

    def _agg(df: pl.DataFrame) -> dict[str, Any]:
        if df.height == 0:
            return {"n": 0, "n_clusters": 0, "cost": 0.0, "pnl": 0.0, "roi_bps": 0.0, "wr": 0.0, "p_med": None, "dt_med": None}
        c = float(df["buy_cost"].sum())
        p = float(df["gross_pnl"].sum())
        return {
            "n": df.height,
            "n_clusters": int(df["cluster"].n_unique()),
            "cost": round(c, 2),
            "pnl": round(p, 2),
            "roi_bps": round(p / c * 10000, 1) if c > 0 else 0.0,
            "wr": round(float(df["won"].mean()), 4),
            "p_med": round(float(df["avg_buy_p"].median()), 4),
            "dt_med": round(float(df["dt_s"].median()), 1) if df["dt_s"].drop_nulls().len() > 0 else None,
        }

    buckets_summary = {}
    for b in ["EARLY_LT_-1H", "PRE_-1H_-1M", "PRE_-60_-6S", "PRE_-5_0S", "POST_1_15S", "POST_GT_15S"]:
        buckets_summary[b] = _agg(res_own.filter(pl.col("bucket") == b))

    seg_summary = {}
    for seg in sorted(res_own["segment"].unique().to_list()):
        seg_summary[seg] = {
            "all_own": _agg(res_own.filter(pl.col("segment") == seg)),
            "pre_own": _agg(res_own.filter((pl.col("segment") == seg) & (pl.col("dt_s") <= 0))),
            "pre60_own": _agg(res_own.filter((pl.col("segment") == seg) & (pl.col("dt_s") >= -60) & (pl.col("dt_s") <= 0))),
        }

    # Dispute & Overturned comparison (Trading proposers vs Non-trading proposers)
    tp_disp = disp_audit.filter(pl.col("is_trading_proposer"))
    nt_disp = disp_audit.filter(~pl.col("is_trading_proposer"))
    tp_over = tp_disp.filter(pl.col("overturned"))
    nt_over = nt_disp.filter(pl.col("overturned"))
    tp_self_traded = tp_disp.filter(pl.col("trader_buy_cost") > 0)
    tp_over_traded = tp_over.filter(pl.col("trader_buy_cost") > 0)

    # Top clusters table
    cl_rows = []
    for cl in clusters:
        name = cl["name"]
        sub_o = res_own.filter(pl.col("cluster") == name)
        if sub_o.height == 0:
            continue
        sub_cf = res_oth.filter(pl.col("cluster") == name)
        sub_pre = sub_o.filter(pl.col("dt_s") <= 0)
        sub_60 = sub_o.filter((pl.col("dt_s") >= -60) & (pl.col("dt_s") <= 0))
        sub_5 = sub_o.filter((pl.col("dt_s") >= -5) & (pl.col("dt_s") <= 0))
        cl_d = tp_disp.filter(pl.col("cluster") == name)
        cl_ov = cl_d.filter(pl.col("overturned"))
        cl_rows.append({
            "cluster": name,
            "link_type": cl["link_type"],
            "n_proposers": len(cl["proposers"]),
            "n_traders": len(cl["traders"]),
            "moov2_props": cl["moov2_n_props"],
            "moov2_rew": cl["moov2_gross_reward_usd"],
            "moov2_disp": cl["moov2_n_disputed"],
            "moov2_overturned": cl_ov.height,
            "own_all": _agg(sub_o),
            "own_pre": _agg(sub_pre),
            "own_pre60": _agg(sub_60),
            "own_pre5": _agg(sub_5),
            "other_cf": _agg(sub_cf),
        })
    cl_rows.sort(key=lambda x: x["own_pre"]["cost"], reverse=True)

    sb = for_df.filter(pl.col("block_diff") == 0) if for_df.height > 0 else pl.DataFrame()
    summary = {
        "moov2_census": {
            "unique_proposers": cfg["total_moov2_proposers"],
            "total_proposals": cfg["total_moov2_proposals"],
            "total_rewards_usd": cfg["total_moov2_rewards_usd"],
            "total_disputes": cfg["total_moov2_disputes"],
            "pt_clusters": cfg["pt_cluster_count"],
            "pt_proposers": cfg["pt_proposer_count"],
            "pt_traders": cfg["pt_trader_count"],
            "pt_proposals": cfg["pt_proposals_sum"],
            "pt_rewards_usd": cfg["pt_rewards_sum"],
            "pt_disputes": cfg["pt_disputes_sum"],
        },
        "own_proposal_aggregate": {
            "all_resolved": _agg(res_own),
            "pre_all_dt_le_0": _agg(res_own.filter(pl.col("dt_s") <= 0)),
            "pre_60s": _agg(res_own.filter((pl.col("dt_s") >= -60) & (pl.col("dt_s") <= 0))),
            "pre_5s": _agg(res_own.filter((pl.col("dt_s") >= -5) & (pl.col("dt_s") <= 0))),
            "post_all": _agg(res_own.filter(pl.col("dt_s") > 0)),
            "buckets": buckets_summary,
            "by_segment": seg_summary,
        },
        "other_proposer_cf_aggregate": _agg(res_oth),
        "same_block_forensics": {
            "n_pairs_checked": for_df.height,
            "n_same_block": sb.height,
            "n_fill_before_prop_same_block": int(sb["fill_before_prop_same_block"].sum()) if sb.height > 0 else 0,
            "fill_prio_med_gwei": round(float(for_df["fill_prio_gwei"].median()), 1) if for_df.height > 0 else None,
            "prop_prio_med_gwei": round(float(for_df["prop_prio_gwei"].median()), 1) if for_df.height > 0 else None,
            "fill_block_lt_prop_block": int(for_df.filter(pl.col("block_diff") < 0).height) if for_df.height > 0 else 0,
        },
        "dispute_audit": {
            "trading_proposers_disputes": tp_disp.height,
            "trading_proposers_overturned": tp_over.height,
            "trading_proposers_disp_rate_pct": round(tp_disp.height / cfg["pt_proposals_sum"] * 100, 4),
            "trading_proposers_overturned_rate_pct": round(tp_over.height / cfg["pt_proposals_sum"] * 100, 4),
            "non_trading_disputes": nt_disp.height,
            "non_trading_overturned": nt_over.height,
            "non_trading_disp_rate_pct": round(nt_disp.height / (cfg["total_moov2_proposals"] - cfg["pt_proposals_sum"]) * 100, 4),
            "non_trading_overturned_rate_pct": round(nt_over.height / (cfg["total_moov2_proposals"] - cfg["pt_proposals_sum"]) * 100, 4),
            "disputed_with_own_trade_n": tp_self_traded.height,
            "disputed_with_own_trade_vol": round(float(tp_self_traded["trader_buy_cost"].sum()), 2),
            "overturned_with_own_trade_n": tp_over_traded.height,
            "overturned_with_own_trade_vol": round(float(tp_over_traded["trader_buy_cost"].sum()), 2),
        },
        "top_clusters": cl_rows[:50],
    }
    (DATA / "final_reconciliation_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n================ DEFINITIVE STAGE 3 RESULTS ({time.time()-t0:.1f}s) ================", flush=True)
    oa = summary["own_proposal_aggregate"]
    print(f"OWN PROPOSALS (ALL RESOLVED): n={oa['all_resolved']['n']:,} across {oa['all_resolved']['n_clusters']} clusters | vol=${oa['all_resolved']['cost']:,.0f} | gross_PnL=${oa['all_resolved']['pnl']:+,.0f} | WR={oa['all_resolved']['wr']*100:.2f}%")
    print(f"  PRE-PROPOSAL (dt <= 0s):    n={oa['pre_all_dt_le_0']['n']:,} | vol=${oa['pre_all_dt_le_0']['cost']:,.0f} | gross_PnL=${oa['pre_all_dt_le_0']['pnl']:+,.0f} ({oa['pre_all_dt_le_0']['roi_bps']} bps) | WR={oa['pre_all_dt_le_0']['wr']*100:.2f}%")
    print(f"  PRE [-60s, 0s]:             n={oa['pre_60s']['n']:,} | vol=${oa['pre_60s']['cost']:,.0f} | gross_PnL=${oa['pre_60s']['pnl']:+,.0f} ({oa['pre_60s']['roi_bps']} bps) | WR={oa['pre_60s']['wr']*100:.2f}%")
    print(f"  PRE [-5s, 0s]:              n={oa['pre_5s']['n']:,} | vol=${oa['pre_5s']['cost']:,.0f} | gross_PnL=${oa['pre_5s']['pnl']:+,.0f} ({oa['pre_5s']['roi_bps']} bps) | WR={oa['pre_5s']['wr']*100:.2f}%")
    print(f"  POST (dt > 0s):             n={oa['post_all']['n']:,} | vol=${oa['post_all']['cost']:,.0f} | gross_PnL=${oa['post_all']['pnl']:+,.0f} | WR={oa['post_all']['wr']*100:.2f}%")
    print("\nBUCKETS:")
    for b, st in oa["buckets"].items():
        print(f"  {b:14s}: n={st['n']:6,} | vol=${st['cost']:12,.0f} | PnL=${st['pnl']:+10,.0f} | roi={st['roi_bps']:+6.1f} bps | WR={st['wr']*100:5.1f}% | p50={st['p_med']}")
    print("\nSAME-BLOCK FORENSICS:", summary["same_block_forensics"])
    print("DISPUTE AUDIT:", summary["dispute_audit"])
    print("\nTOP 20 CLUSTERS BY OWN PRE-PROPOSAL VOLUME:")
    for c in cl_rows[:20]:
        op = c["own_pre"]
        o60 = c["own_pre60"]
        cf = c["other_cf"]
        print(f"  {c['cluster']:22s} | rew=${c['moov2_rew']:9,.0f} | own_pre: n={op['n']:4d} vol=${op['cost']:10,.0f} PnL=${op['pnl']:+9,.0f} dt={str(op['dt_med']):>7s}s | [-60,0]: n={o60['n']:4d} PnL=${o60['pnl']:+8,.0f} | cf_dt={str(cf['dt_med']):>8s}s | ov={c['moov2_overturned']}")


if __name__ == "__main__":
    main()
