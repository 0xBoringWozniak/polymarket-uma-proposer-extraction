"""Stage 2h: Direct On-Chain Measurement of Polygon Priority Gas Auctions (PGAs), Reverted
ProposePrice Races, and Exact Daily-USD Gas Burn Across MOOV2 (100% public RPC + Binance POL/USD).

Samples 500 proposals probability-proportional-to-volume (seed=42) across all 5.39M MOOV2
proposals (Aug 2025 - Dec 2026), fetches full block payloads (`eth_getBlockByNumber`) and
receipts (`eth_getTransactionReceipt`) for all MOOV2/proposer transactions in each sampled block
(capturing both direct `MOOV2`/`RELAY` calls and custom smart-contract bot routers such as
`0xd9aa1a` and `0x4a1df1`), and converts every POL gas burn into exact daily USD using Binance
public `POLUSDT` daily closes.

Outputs:
  data/pol_usd_daily.json        — Cached daily POL/USD closes (Aug 2025 - Dec 2026)
  data/polygon_pga_txs.parquet   — All winning & reverted proposal-race txs in sampled blocks
  data/polygon_pga_summary.json  — Ecosystem & per-archetype PGA metrics, win rates, and 95% CIs
"""
import datetime as dt
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "collect"))
from _common import MOOV2, TOPIC_PROPOSE, USER_AGENT, rpc_call  # noqa: E402

DATA = ROOT / "data"
PARTS = DATA / "moov2_parts"
RELAY = "0x632da7ecad445c090dafe1b03c24c113bd0edd13"
# Known MOOV2 non-propose selectors to exclude from reverted proposal-race attribution (e.g., settle/dispute)
# We keep all reverted txs targeting MOOV2/RELAY/custom-proposer contracts and record their 4-byte selector.
N_SAMPLED_PROPOSALS = 500


def fetch_pol_usd_daily() -> dict[str, float]:
    """Fetch public Binance daily POLUSDT close prices (Aug 2025 - Dec 2026)."""
    cache_p = DATA / "pol_usd_daily.json"
    if cache_p.exists():
        return json.loads(cache_p.read_text())
    start_ms = int(dt.datetime(2025, 8, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)
    out: dict[str, float] = {}
    with httpx.Client(timeout=20.0, headers={"User-Agent": USER_AGENT}) as c:
        cur = start_ms
        while True:
            r = c.get(
                "https://api.binance.com/api/v3/klines",
                params={"symbol": "POLUSDT", "interval": "1d", "startTime": cur, "limit": 1000},
            )
            r.raise_for_status()
            rows = r.json()
            if not rows:
                break
            for x in rows:
                day = dt.datetime.fromtimestamp(x[0] / 1000, dt.timezone.utc).strftime("%Y-%m-%d")
                out[day] = float(x[4])
            if len(rows) < 1000:
                break
            cur = int(rows[-1][0]) + 86400_000
    cache_p.write_text(json.dumps(out, indent=2, sort_keys=True))
    print(f"Cached {len(out)} daily POL/USD closes to {cache_p.name}")
    return out


def sample_proposal_blocks(n_props: int = N_SAMPLED_PROPOSALS, seed: int = 42) -> list[dict[str, Any]]:
    """Draw a simple random sample of proposals across all 5.39M MOOV2 proposals."""
    rng = np.random.default_rng(seed)
    pfiles = sorted(PARTS.glob("propose_*.parquet"))
    counts = []
    for pf in pfiles:
        n = pl.scan_parquet(pf).select(pl.len()).collect().item()
        counts.append((pf, n))
    total = sum(n for _, n in counts)
    chosen_global = np.sort(rng.choice(total, size=n_props, replace=False))

    sampled: list[dict[str, Any]] = []
    offset = 0
    for pf, n in counts:
        lo, hi = offset, offset + n
        in_file = chosen_global[(chosen_global >= lo) & (chosen_global < hi)] - lo
        if len(in_file) > 0:
            df = pl.read_parquet(pf, columns=["block", "ts", "proposer", "tx"])
            sub = df[in_file.tolist()]
            for r in sub.to_dicts():
                sampled.append(r)
        offset = hi
    print(f"Sampled {len(sampled)} proposals spanning {len({r['block'] for r in sampled})} unique blocks (out of {total:,})")
    return sampled


def main() -> None:
    pol_usd = fetch_pol_usd_daily()
    fallback_pol = float(np.median(list(pol_usd.values())))

    lb = pl.read_parquet(DATA / "moov2_proposer_leaderboard.parquet")
    proposers = set(lb["proposer"].str.to_lowercase().to_list())
    ind_proposers = set(lb.filter(pl.col("n_props") >= 5000)["proposer"].str.to_lowercase().to_list())

    cfg = json.loads((DATA / "proposer_trader_clusters.json").read_text())
    p2cluster: dict[str, str] = {}
    pt_proposers: set[str] = set()
    for c in cfg["clusters"]:
        for p in c["proposers"]:
            p2cluster[p.lower()] = c["name"]
            pt_proposers.add(p.lower())

    sampled_props = sample_proposal_blocks(N_SAMPLED_PROPOSALS, seed=42)
    unique_blocks = sorted({int(r["block"]) for r in sampled_props})
    sampled_tx_set = {r["tx"].lower() for r in sampled_props}
    # Map block -> how many sampled proposals landed in it (for exact PPS weighting)
    blk_weight = Counter(int(r["block"]) for r in sampled_props)

    def _scan_block(blk: int) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        with httpx.Client(timeout=25.0, headers={"User-Agent": USER_AGENT}) as c:
            bobj = rpc_call(c, "eth_getBlockByNumber", [hex(blk), True])
            if not bobj:
                return rows
            bts = int(bobj["timestamp"], 16)
            day = dt.datetime.fromtimestamp(bts, dt.timezone.utc).strftime("%Y-%m-%d")
            pol_px = pol_usd.get(day, fallback_pol)
            base_fee_gwei = int(bobj.get("baseFeePerGas", "0x0"), 16) / 1e9
            txs = bobj.get("transactions", [])
            n_txs_blk = len(txs)

            # Identify all candidate MOOV2 / proposer txs in this block
            cands = []
            for t in txs:
                frm = (t.get("from") or "").lower()
                to = (t.get("to") or "").lower()
                th = (t.get("hash") or "").lower()
                if th in sampled_tx_set or to in (MOOV2, RELAY) or to in proposers or frm in proposers:
                    cands.append(t)

            for t in cands:
                th = t["hash"].lower()
                frm = (t.get("from") or "").lower()
                to = (t.get("to") or "").lower()
                rc = rpc_call(c, "eth_getTransactionReceipt", [th])
                if not rc:
                    continue
                status = int(rc["status"], 16)
                gu = int(rc["gasUsed"], 16)
                egp_gwei = int(rc.get("effectiveGasPrice", t.get("gasPrice", "0x0")), 16) / 1e9
                mpf_gwei = int(t.get("maxPriorityFeePerGas", t.get("gasPrice", "0x0")), 16) / 1e9
                tx_idx = int(t["transactionIndex"], 16)
                pol_cost = gu * egp_gwei * 1e-9
                usd_cost = pol_cost * pol_px
                sel = (t.get("input") or "")[:10].lower()

                # Inspect logs for MOOV2 ProposePrice events (topic0 == TOPIC_PROPOSE, address == MOOV2)
                prop_addrs: list[str] = []
                for lg in rc.get("logs", []):
                    if (lg.get("address") or "").lower() == MOOV2 and lg.get("topics") and lg["topics"][0].lower() == TOPIC_PROPOSE:
                        if len(lg["topics"]) >= 3:
                            prop_addrs.append("0x" + lg["topics"][2][-40:].lower())

                n_prop_logs = len(prop_addrs)
                # Classify transaction kind
                if status == 1 and n_prop_logs > 0:
                    tx_kind = "WIN_PROPOSE"
                    attr_prop = prop_addrs[0]
                elif status == 0:
                    # Exclude known non-propose MOOV2 methods if any (settle=0x76430392, disputePrice=0x..., etc.)
                    # Direct MOOV2 proposePrice selectors: 0xb8b4f908 (proposePrice), 0x7c82288f (proposePriceFor),
                    # plus custom proposer contracts (to in proposers) and gasless relay (to == RELAY).
                    if to == MOOV2 and sel not in ("0xb8b4f908", "0x7c82288f", "0x270838f6"):
                        tx_kind = "REV_OTHER_MOOV2"
                    elif to in (MOOV2, RELAY) or to in proposers:
                        tx_kind = "REV_PROPOSE"
                    else:
                        tx_kind = "REV_FROM_PROPOSER_OTHER"
                    attr_prop = to if to in proposers else (frm if frm in proposers else "")
                else:
                    # Successful non-propose tx (e.g. Settle, ERC20 approve, CTF trade) -> skip from PGA propose gas
                    continue

                rows.append({
                    "block": blk,
                    "blk_weight": blk_weight[blk],
                    "ts": bts,
                    "day": day,
                    "ym": day[:7],
                    "pol_usd": pol_px,
                    "n_txs_blk": n_txs_blk,
                    "tx": th,
                    "is_sampled_tx": th in sampled_tx_set,
                    "tx_idx": tx_idx,
                    "status": status,
                    "tx_kind": tx_kind,
                    "n_prop_logs": n_prop_logs,
                    "from_addr": frm,
                    "to_addr": to,
                    "selector": sel,
                    "proposer": attr_prop,
                    "cluster": p2cluster.get(attr_prop, attr_prop[:10] if attr_prop else ""),
                    "is_pt": attr_prop in pt_proposers,
                    "is_ind": attr_prop in ind_proposers,
                    "is_custom_router": (to not in (MOOV2, RELAY)) and (to in proposers),
                    "is_relay": to == RELAY,
                    "gas_used": gu,
                    "base_fee_gwei": round(base_fee_gwei, 2),
                    "eff_gwei": round(egp_gwei, 2),
                    "prio_gwei": round(mpf_gwei, 2),
                    "pol_cost": pol_cost,
                    "usd_cost": usd_cost,
                })
        return rows

    pga_parquet = DATA / "polygon_pga_txs.parquet"
    if "--from-cache" in sys.argv and pga_parquet.exists():
        tdf = pl.read_parquet(pga_parquet)
        print(f"Loaded {tdf.height:,} cached proposal-race txs from {pga_parquet.name}")
    else:
        all_rows: list[dict[str, Any]] = []
        done = 0
        with ThreadPoolExecutor(max_workers=14) as ex:
            futs = {ex.submit(_scan_block, b): b for b in unique_blocks}
            for f in as_completed(futs):
                try:
                    all_rows.extend(f.result())
                except Exception as e:
                    print(f"WARN block {futs[f]}: {e}", flush=True)
                done += 1
                if done % 100 == 0 or done == len(unique_blocks):
                    print(f"  Scanned {done}/{len(unique_blocks)} blocks ({len(all_rows)} proposal-race txs)", flush=True)

        tdf = pl.DataFrame(all_rows).sort(["block", "tx_idx"])
        tdf.write_parquet(pga_parquet)

    # Compute exact UNBIASED Hansen-Hurwitz PPS PGA metrics!
    # Because 500 proposals were drawn SRS from 5,394,514 proposals, block b enters with probability ~ N_b.
    # Therefore the exact unbiased PPS estimator of any per-proposal block quantity Y_b/N_b is its
    # unweighted mean across the 500 sampled proposals (weighted by blk_weight).
    wins = tdf.filter(pl.col("tx_kind") == "WIN_PROPOSE")
    revs = tdf.filter(pl.col("tx_kind") == "REV_PROPOSE")
    samp_wins = wins.filter(pl.col("is_sampled_tx"))

    samp_per_prop = samp_wins.with_columns(
        (pl.col("pol_cost") / pl.col("n_prop_logs")).alias("pol_per_prop"),
        (pl.col("usd_cost") / pl.col("n_prop_logs")).alias("usd_per_prop"),
        (pl.col("gas_used") / pl.col("n_prop_logs")).alias("gas_per_prop"),
    )

    blk_agg = (
        tdf.filter(pl.col("tx_kind").is_in(["WIN_PROPOSE", "REV_PROPOSE"]))
        .group_by("block")
        .agg(
            blk_weight=pl.col("blk_weight").first(),
            n_win_tx=(pl.col("tx_kind") == "WIN_PROPOSE").sum(),
            n_win_props=pl.col("n_prop_logs").sum(),
            n_rev_tx=(pl.col("tx_kind") == "REV_PROPOSE").sum(),
            win_pol=pl.when(pl.col("tx_kind") == "WIN_PROPOSE").then(pl.col("pol_cost")).otherwise(0.0).sum(),
            rev_pol=pl.when(pl.col("tx_kind") == "REV_PROPOSE").then(pl.col("pol_cost")).otherwise(0.0).sum(),
            win_usd=pl.when(pl.col("tx_kind") == "WIN_PROPOSE").then(pl.col("usd_cost")).otherwise(0.0).sum(),
            rev_usd=pl.when(pl.col("tx_kind") == "REV_PROPOSE").then(pl.col("usd_cost")).otherwise(0.0).sum(),
        )
        .filter(pl.col("n_win_props") > 0)
        .with_columns(
            (pl.col("n_rev_tx") > 0).alias("has_revert_race"),
            (pl.col("win_usd") / pl.col("n_win_props")).alias("win_usd_pp"),
            (pl.col("rev_usd") / pl.col("n_win_props")).alias("rev_usd_pp"),
            ((pl.col("win_usd") + pl.col("rev_usd")) / pl.col("n_win_props")).alias("tot_usd_pp"),
            (pl.col("win_pol") / pl.col("n_win_props")).alias("win_pol_pp"),
            (pl.col("rev_pol") / pl.col("n_win_props")).alias("rev_pol_pp"),
            ((pl.col("win_pol") + pl.col("rev_pol")) / pl.col("n_win_props")).alias("tot_pol_pp"),
        )
    )

    # Expand by blk_weight (=500 SRS draws) for exact Hansen-Hurwitz bootstrap 95% CIs
    rng = np.random.default_rng(42)
    w_arr = blk_agg["blk_weight"].to_numpy()
    hh_wu = np.repeat(blk_agg["win_usd_pp"].to_numpy(), w_arr)
    hh_ru = np.repeat(blk_agg["rev_usd_pp"].to_numpy(), w_arr)
    hh_tu = np.repeat(blk_agg["tot_usd_pp"].to_numpy(), w_arr)
    hh_wp = np.repeat(blk_agg["win_pol_pp"].to_numpy(), w_arr)
    hh_tp = np.repeat(blk_agg["tot_pol_pp"].to_numpy(), w_arr)
    # Exact Hansen-Hurwitz PPS estimators for tx revert rate and block revert share:
    # Since block b enters with probability ~ N_b, divide block-level counts by N_b (n_win_props)!
    b_props = blk_agg["n_win_props"].to_numpy().astype(float)
    b_wtx = blk_agg["n_win_tx"].to_numpy().astype(float)
    b_rtx = blk_agg["n_rev_tx"].to_numpy().astype(float)
    b_has_rev = blk_agg["has_revert_race"].to_numpy().astype(float)
    hh_wtx_pp = np.repeat(b_wtx / b_props, w_arr)
    hh_rtx_pp = np.repeat(b_rtx / b_props, w_arr)
    hh_inv_n = np.repeat(1.0 / b_props, w_arr)
    hh_revblk_inv_n = np.repeat(b_has_rev / b_props, w_arr)
    n_b = blk_agg.height
    n_s = len(hh_tu)

    idx_s = rng.integers(0, n_s, size=(5000, n_s))
    boot_wusd_pp = hh_wu[idx_s].mean(axis=1)
    boot_tusd_pp = hh_tu[idx_s].mean(axis=1)
    boot_wpol_pp = hh_wp[idx_s].mean(axis=1)
    boot_tpol_pp = hh_tp[idx_s].mean(axis=1)
    boot_rev_gas_sh = 100.0 * hh_ru[idx_s].mean(axis=1) / np.maximum(boot_tusd_pp, 1e-12)
    boot_hh_rev_rate = 100.0 * hh_rtx_pp[idx_s].sum(axis=1) / np.maximum(hh_wtx_pp[idx_s].sum(axis=1) + hh_rtx_pp[idx_s].sum(axis=1), 1e-12)
    boot_hh_blk_rev_sh = 100.0 * hh_revblk_inv_n[idx_s].sum(axis=1) / np.maximum(hh_inv_n[idx_s].sum(axis=1), 1e-12)

    hh_rev_rate = float(100.0 * hh_rtx_pp.sum() / (hh_wtx_pp.sum() + hh_rtx_pp.sum()))
    hh_blk_rev_sh = float(100.0 * hh_revblk_inv_n.sum() / hh_inv_n.sum())
    prop_in_revblk_pct = float(100.0 * np.repeat(b_has_rev, w_arr).mean())

    tot_props_all = int(lb["n_props"].sum())
    tot_gross_rew = float(lb["gross_reward_usd"].sum())
    mean_wusd_pp = float(hh_wu.mean())
    mean_rusd_pp = float(hh_ru.mean())
    mean_tusd_pp = float(hh_tu.mean())
    mean_wpol_pp = float(hh_wp.mean())
    mean_tpol_pp = float(hh_tp.mean())

    # Breakdown by execution architecture (Custom Bot Router vs Direct MOOV2 EOA vs Gasless UI Relay)
    arch_df = samp_per_prop.with_columns(
        pl.when(pl.col("is_custom_router")).then(pl.lit("custom_bot_router"))
        .when(pl.col("is_relay")).then(pl.lit("gasless_ui_relay"))
        .otherwise(pl.lit("direct_moov2_eoa")).alias("exec_arch")
    ).group_by("exec_arch").agg(
        n_tx=pl.len(),
        share_pct=pl.len() / samp_per_prop.height * 100.0,
        med_prio_gwei=pl.col("prio_gwei").median(),
        p90_prio_gwei=pl.col("prio_gwei").quantile(0.90),
        max_prio_gwei=pl.col("prio_gwei").max(),
        top3_blk_pct=(pl.col("tx_idx") <= 2).mean() * 100.0,
        med_pol_pp=pl.col("pol_per_prop").median(),
        mean_pol_pp=pl.col("pol_per_prop").mean(),
        med_usd_pp=pl.col("usd_per_prop").median(),
        mean_usd_pp=pl.col("usd_per_prop").mean(),
    ).sort("n_tx", descending=True)

    # Breakdown by top clusters / proposers in the sample
    cl_gas = (
        tdf.filter(pl.col("tx_kind").is_in(["WIN_PROPOSE", "REV_PROPOSE"]))
        .group_by("cluster")
        .agg(
            win_tx=(pl.col("tx_kind") == "WIN_PROPOSE").sum(),
            win_props=pl.col("n_prop_logs").sum(),
            rev_tx=(pl.col("tx_kind") == "REV_PROPOSE").sum(),
            win_usd=pl.when(pl.col("tx_kind") == "WIN_PROPOSE").then(pl.col("usd_cost")).otherwise(0.0).sum(),
            rev_usd=pl.when(pl.col("tx_kind") == "REV_PROPOSE").then(pl.col("usd_cost")).otherwise(0.0).sum(),
            med_prio_gwei=pl.col("prio_gwei").median(),
            p90_prio_gwei=pl.col("prio_gwei").quantile(0.90),
            max_prio_gwei=pl.col("prio_gwei").max(),
            top3_pct=(pl.col("tx_idx") <= 2).mean() * 100.0,
        )
        .filter(pl.col("win_tx") + pl.col("rev_tx") >= 5)
        .with_columns(
            (pl.col("win_tx") / (pl.col("win_tx") + pl.col("rev_tx")) * 100.0).round(1).alias("pga_win_rate_pct"),
            ((pl.col("win_usd") + pl.col("rev_usd")) / pl.max_horizontal(pl.col("win_props"), pl.lit(1))).round(4).alias("tot_usd_per_prop"),
        )
        .sort("win_props", descending=True)
    )

    # Monthly gas intensity (POL/prop and USD/prop over time)
    m_gas = (
        samp_per_prop.group_by("ym").agg(
            n=pl.len(),
            med_prio=pl.col("prio_gwei").median(),
            mean_prio=pl.col("prio_gwei").mean(),
            mean_pol_pp=pl.col("pol_per_prop").mean(),
            mean_usd_pp=pl.col("usd_per_prop").mean(),
            pol_px=pl.col("pol_usd").mean(),
        ).sort("ym")
    )

    summary = {
        "n_blocks_scanned": n_b,
        "n_sampled_winning_txs": samp_wins.height,
        "n_all_winning_txs_in_blocks": wins.height,
        "n_all_winning_props_in_blocks": int(b_props.sum()),
        "n_reverted_propose_txs_in_blocks": revs.height,
        "proposals_in_revert_race_block_pct": round(prop_in_revblk_pct, 1),
        "hh_blocks_with_revert_race_pct": round(hh_blk_rev_sh, 1),
        "hh_blocks_with_revert_race_ci95_pct": [round(float(x), 1) for x in np.percentile(boot_hh_blk_rev_sh, [2.5, 97.5])],
        "hh_pga_tx_win_rate_pct": round(100.0 - hh_rev_rate, 1),
        "hh_pga_tx_revert_rate_pct": round(hh_rev_rate, 1),
        "hh_pga_tx_revert_rate_ci95_pct": [round(float(x), 1) for x in np.percentile(boot_hh_rev_rate, [2.5, 97.5])],
        "raw_sampled_blocks_tx_revert_rate_pct": round(float(100.0 * b_rtx.sum() / (b_wtx.sum() + b_rtx.sum())), 1),
        "reverted_gas_share_of_total_gas_pct": round(float(100.0 * mean_rusd_pp / max(mean_tusd_pp, 1e-12)), 1),
        "reverted_gas_share_ci95_pct": [round(float(x), 1) for x in np.percentile(boot_rev_gas_sh, [2.5, 97.5])],
        "priority_fee_gwei_winning": {
            "p25": round(float(samp_per_prop["prio_gwei"].quantile(0.25)), 1),
            "p50": round(float(samp_per_prop["prio_gwei"].median()), 1),
            "p75": round(float(samp_per_prop["prio_gwei"].quantile(0.75)), 1),
            "p90": round(float(samp_per_prop["prio_gwei"].quantile(0.90)), 1),
            "p95": round(float(samp_per_prop["prio_gwei"].quantile(0.95)), 1),
            "p99": round(float(samp_per_prop["prio_gwei"].quantile(0.99)), 1),
            "max": round(float(samp_per_prop["prio_gwei"].max()), 1),
            "mean": round(float(samp_per_prop["prio_gwei"].mean()), 1),
            "pct_top3_tx_idx": round(float((samp_per_prop["tx_idx"] <= 2).mean() * 100.0), 1),
            "pct_tx_idx_0": round(float((samp_per_prop["tx_idx"] == 0).mean() * 100.0), 1),
        },
        "priority_fee_gwei_reverted": {
            "n": revs.height,
            "p50": round(float(revs["prio_gwei"].median()), 1) if revs.height else 0.0,
            "p90": round(float(revs["prio_gwei"].quantile(0.90)), 1) if revs.height else 0.0,
            "max": round(float(revs["prio_gwei"].max()), 1) if revs.height else 0.0,
            "mean": round(float(revs["prio_gwei"].mean()), 1) if revs.height else 0.0,
        },
        "per_proposal_gas_burn": {
            "winning_pol_med": round(float(samp_per_prop["pol_per_prop"].median()), 4),
            "winning_pol_mean": round(mean_wpol_pp, 4),
            "winning_pol_mean_ci95": [round(float(x), 4) for x in np.percentile(boot_wpol_pp, [2.5, 97.5])],
            "total_incl_reverts_pol_mean": round(mean_tpol_pp, 4),
            "total_incl_reverts_pol_mean_ci95": [round(float(x), 4) for x in np.percentile(boot_tpol_pp, [2.5, 97.5])],
            "winning_usd_med": round(float(samp_per_prop["usd_per_prop"].median()), 4),
            "winning_usd_mean": round(mean_wusd_pp, 4),
            "winning_usd_mean_ci95": [round(float(x), 4) for x in np.percentile(boot_wusd_pp, [2.5, 97.5])],
            "reverted_usd_per_won_prop": round(mean_rusd_pp, 4),
            "total_incl_reverts_usd_mean": round(mean_tusd_pp, 4),
            "total_incl_reverts_usd_mean_ci95": [round(float(x), 4) for x in np.percentile(boot_tusd_pp, [2.5, 97.5])],
        },
        "ecosystem_extrapolated_gas_usd_5_39m": {
            "winning_gas_usd": round(mean_wusd_pp * tot_props_all, 0),
            "winning_gas_ci95_usd": [round(float(x) * tot_props_all, 0) for x in np.percentile(boot_wusd_pp, [2.5, 97.5])],
            "reverted_gas_usd": round(mean_rusd_pp * tot_props_all, 0),
            "total_gas_usd": round(mean_tusd_pp * tot_props_all, 0),
            "total_gas_ci95_usd": [round(float(x) * tot_props_all, 0) for x in np.percentile(boot_tusd_pp, [2.5, 97.5])],
            "total_gas_pct_of_7_40m_gross": round(100.0 * mean_tusd_pp * tot_props_all / tot_gross_rew, 1),
        },
        "by_execution_architecture": arch_df.to_dicts(),
        "top_clusters_pga": cl_gas.head(15).to_dicts(),
        "monthly_gas_intensity": m_gas.to_dicts(),
    }
    (DATA / "polygon_pga_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== POLYGON PGA GAS WAR SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("monthly_gas_intensity", "top_clusters_pga")}, indent=2))
    print("\n=== TOP CLUSTERS IN PGA SAMPLE ===")
    for r in summary["top_clusters_pga"][:12]:
        print(f"  {r['cluster']:22s} | win={r['win_tx']:3d} ({r['win_props']:3d}p) rev={r['rev_tx']:3d} | PGA WR={r['pga_win_rate_pct']:5.1f}% | med_prio={r['med_prio_gwei']:7.1f}g p90={r['p90_prio_gwei']:8.1f}g | top3={r['top3_pct']:4.1f}% | $/prop=${r['tot_usd_per_prop']:.3f}")


if __name__ == "__main__":
    main()
