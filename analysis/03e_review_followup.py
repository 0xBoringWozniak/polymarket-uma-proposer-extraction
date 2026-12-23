"""Stage 3e: Follow-up precision checks for peer-review revision.

1. Selection-free Within-Proposer + Month + Title-Category FE test of RQ4 across ALL
   3,251,417 linked MOOV2 proposals (classifying on-chain MOOV2 `title` directly).
2. Final-market-settlement verification and round-1/round-2 breakdown of all 41
   economically conflicted & 63 self-harming binary overturned proposals.
3. Exact bond/payout tier table (explaining $227 bonus & $470 self-dispute fee).
4. Channel-3 ERC-20 precision/recall separating same-cluster wallets vs cross-cluster
   edges across threshold grid.
5. Within-category MOOV2 dispute-rate evolution (Sep 2025-Apr 2026 vs May-Dec 2026)
   replacing the non-like-for-like cross-study 11.7x comparison.
6. Trader-First 1.06x bootstrap 95% CI, exact effective two-sided cluster counts for
   Table 4, and non-proposer / within-market [-60s,0] benchmark details.
"""
import datetime as dt
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PARTS = DATA / "moov2_parts"


def classify_title(title: str | None) -> str:
    """Fast deterministic title classifier matching the 7 Polymarket categories."""
    if not title:
        return "Other / Niche"
    t = title.lower()
    if any(k in t for k in [
        "bitcoin", "btc", "ethereum", "eth ", "solana", "sol ", "xrp", "dogecoin", "doge",
        "crypto", "fdv", "token", "binance", "coinbase", "memecoin", "airdrop", "ethereum",
        "usdc", "usdt", "hyperliquid", "bnb", "sui ", "ada ", "avax", "chainlink", "uniswap",
    ]):
        return "Crypto"
    if any(k in t for k in [
        " vs.", " vs ", "win on 202", "spread:", "o/u ", "over/under", "nba", "nfl", "nhl",
        "mlb", "ufc", "atp", "wta", "fifa", "premier league", "champions league", "la liga",
        "serie a", "bundesliga", "ligue 1", "ncaa", "counter-strike", "cs2", "dota", "lol:",
        "valorant", "esports", "touchdown", "rebounds", "assists", "points scored", "goals",
        "match winner", "game 1", "game 2", "map 1", "set 1", "round 1", "bo3", "bo5",
        "f1 ", "formula 1", "pga ", "tennis", "soccer", "football", "basketball", "baseball",
        "hockey", "boxing", "mma", "cricket", "fc ", "united", "celtics", "lakers", "yankees",
    ]):
        return "Sports / Esports"
    if any(k in t for k in [
        "temperature", "highest temp", "lowest temp", "rainfall", "snowfall", "hurricane",
        "weather", "°f", "°c", "degrees", "precipitation", "wind speed",
    ]):
        return "Weather"
    if any(k in t for k in [
        "fed ", "federal reserve", "fomc", "interest rate", "cpi", "inflation", "gdp",
        "unemployment", "payroll", "s&p 500", "nasdaq", "dow jones", "nvda", "aapl", "tsla",
        "msft", "amzn", "googl", "meta ", "earnings", "eps", "revenue", "stock", "close above",
        "close below", "treasury", "yield", "oil ", "gold ", "silver ", "wti", "crude",
        "recession", "rate cut", "basis points", "bps",
    ]):
        return "Macro / KPI / Fin"
    if any(k in t for k in [
        "trump", "biden", "election", "senate", "congress", "president", "prime minister",
        "governor", "democrat", "republican", "gop", "ukraine", "russia", "china", "iran",
        "israel", "gaza", "hamas", "houthi", "tariff", "nato", "eu ", "parliament", "vote",
        "ceasefire", "strike ", "war ", "supreme court", "cabinet", "white house", "poll",
    ]):
        return "Politics / Geo"
    if any(k in t for k in [
        "tweet", "post ", "x post", "truth social", "elon musk", "youtube", "spotify",
        "oscar", "grammy", "emmy", "box office", "movie", "album", "netflix", "rotten tomatoes",
        "gta", "tiktok", "followers", "subscribers", "taylor swift", "mrbeast", "say '", 'say "',
    ]):
        return "Culture / Social"
    return "Other / Niche"


def build_fe_matrix(df: pl.DataFrame, fe_cols: list[str], extra_cols: list[np.ndarray]) -> np.ndarray:
    cols = [np.ones((df.height, 1), dtype=float)]
    for arr in extra_cols:
        cols.append(arr.reshape(-1, 1))
    for col in fe_cols:
        vals = df[col].to_list()
        uniq = sorted(set(vals))
        if len(uniq) <= 1:
            continue
        idx_map = {v: i for i, v in enumerate(uniq[1:])}
        mat = np.zeros((df.height, len(uniq) - 1), dtype=float)
        for row_i, v in enumerate(vals):
            j = idx_map.get(v)
            if j is not None:
                mat[row_i, j] = 1.0
        cols.append(mat)
    return np.hstack(cols)


def exact_fe_lpm_cells(df_in: pl.DataFrame, y_col: str, x_col: str, fe_cols: list[str], cl_col: str = "cluster") -> dict[str, Any]:
    grp_cols = list(dict.fromkeys([cl_col, *fe_cols, x_col]))
    agg = df_in.group_by(grp_cols).agg(n=pl.len(), sy=pl.col(y_col).sum())
    y_cell = (agg["sy"] / agg["n"]).to_numpy() * 100.0
    x_cell = agg[x_col].to_numpy()
    w_cell = agg["n"].to_numpy().astype(float)
    X_cell = build_fe_matrix(agg, fe_cols, [x_cell])
    sw = np.sqrt(w_cell)
    beta, *_ = np.linalg.lstsq(X_cell * sw[:, None], y_cell * sw, rcond=None)
    yhat_cell = X_cell @ beta
    cell_sum_resid = agg["sy"].to_numpy() * 100.0 - w_cell * yhat_cell
    XtX_inv = np.linalg.pinv((X_cell * sw[:, None]).T @ (X_cell * sw[:, None]))
    cl_arr = agg[cl_col].to_numpy()
    uniq_cl, inv = np.unique(cl_arr, return_inverse=True)
    G = len(uniq_cl)
    N_tot = int(w_cell.sum())
    K = X_cell.shape[1]
    scores = X_cell * cell_sum_resid[:, None]
    meat = np.zeros((K, K), dtype=float)
    for g in range(G):
        sg = scores[inv == g].sum(axis=0)
        meat += np.outer(sg, sg)
    dof = (G / max(1, G - 1)) * ((N_tot - 1) / max(1, N_tot - K))
    vcov = dof * (XtX_inv @ meat @ XtX_inv)
    se = float(np.sqrt(max(0.0, vcov[1, 1])))
    b1 = float(beta[1])
    tval = b1 / se if se > 0 else 0.0
    df = max(1, G - 1)
    pval = float(2.0 * stats.t.sf(abs(tval), df=df))
    tc = float(stats.t.ppf(0.975, df=df))
    return {
        "N": N_tot,
        "G_clusters": G,
        "coef_pp": round(b1, 4),
        "se_cr1_pp": round(se, 4),
        "ci95_pp": [round(b1 - tc * se, 4), round(b1 + tc * se, 4)],
        "tstat": round(tval, 2),
        "p_cr1": round(pval, 6),
    }


def main() -> None:
    out: dict[str, Any] = {}
    cfg = json.loads((DATA / "proposer_trader_clusters.json").read_text())
    lb = pl.read_parquet(DATA / "moov2_proposer_leaderboard.parquet")
    rec_all = pl.read_parquet(DATA / "reconciled_own_and_cf_positions.parquet")
    rec = rec_all.filter(pl.col("resolved"))
    disp_raw = pl.read_parquet(DATA / "moov2_all_disputes.parquet")
    ch2c = pl.read_parquet(DATA / "ch2c_crypto_proxy_census.parquet").filter(pl.col("has_trades"))
    erc20 = pl.read_parquet(DATA / "ch2_proposer_erc20_edges.parquet")
    sts = json.loads((DATA / "statistical_tests_summary.json").read_text())
    rev = json.loads((DATA / "review_revisions_summary.json").read_text())

    pt_props = {p.lower() for c in cfg["clusters"] for p in c["proposers"]}
    p2cl = {p.lower(): c["name"] for c in cfg["clusters"] for p in c["proposers"]}
    w2cl = {w.lower(): c["name"] for c in cfg["clusters"] for w in c["traders"]}
    lb_map = {r["proposer"].lower(): (int(r["first_ts"]), int(r["n_props"]), float(r["gross_reward_usd"])) for r in lb.to_dicts()}
    cl_props_map = {c["name"]: sum(lb_map.get(p.lower(), (0, 0, 0.0))[1] for p in c["proposers"]) for c in cfg["clusters"]}
    v2_ts = int(dt.datetime(2026, 4, 28, 0, 0, 0, tzinfo=dt.timezone.utc).timestamp())

    # 1. Load all proposals with title & classify category vectorized via Polars regex!
    all_props = pl.concat([
        pl.read_parquet(f, columns=["qid", "title", "ts", "proposer", "price"])
        for f in sorted(PARTS.glob("propose_*.parquet"))
    ]).with_columns(
        pl.col("proposer").str.to_lowercase(),
        pl.col("title").fill_null("").str.to_lowercase().alias("tl"),
    ).with_columns(
        pl.when(pl.col("tl").str.contains(r"bitcoin|\bbtc\b|ethereum|\beth\b|solana|\bsol\b|\bxrp\b|dogecoin|crypto|\bfdv\b|memecoin|airdrop|hyperliquid|\bbnb\b|\bsui\b|chainlink|uniswap"))
        .then(pl.lit("Crypto"))
        .when(pl.col("tl").str.contains(r" vs\.? |spread:|o/u |over/under|\bnba\b|\bnfl\b|\bnhl\b|\bmlb\b|\bufc\b|\batp\b|\bwta\b|premier league|champions league|la liga|serie a|bundesliga|ligue 1|\bncaa\b|counter-strike|\bcs2\b|dota|valorant|esports|touchdown|rebounds|assists|game [1-7]|map [1-5]|set [1-5]|round [1-5]|bo3|bo5|tennis|soccer|football|basketball|baseball|hockey|cricket|\bfc\b|win on 202"))
        .then(pl.lit("Sports / Esports"))
        .when(pl.col("tl").str.contains(r"temperature|highest temp|lowest temp|rainfall|snowfall|hurricane|weather|°f|°c|precipitation"))
        .then(pl.lit("Weather"))
        .when(pl.col("tl").str.contains(r"federal reserve|\bfomc\b|\bfed\b|interest rate|\bcpi\b|inflation|\bgdp\b|unemployment|payroll|s&p 500|nasdaq|\bnvda\b|\baapl\b|\btsla\b|\bmsft\b|\bamzn\b|earnings|\beps\b|close above|close below|treasury|yield|recession|rate cut|basis points|crude|wti"))
        .then(pl.lit("Macro / KPI / Fin"))
        .when(pl.col("tl").str.contains(r"trump|biden|election|senate|congress|president|prime minister|governor|democrat|republican|\bgop\b|ukraine|russia|china|iran|israel|gaza|hamas|houthi|tariff|\bnato\b|parliament|ceasefire|supreme court|cabinet|white house"))
        .then(pl.lit("Politics / Geo"))
        .when(pl.col("tl").str.contains(r"tweet|x post|truth social|elon musk|youtube|spotify|oscar|grammy|emmy|box office|movie|album|netflix|rotten tomatoes|\bgta\b|tiktok|taylor swift|mrbeast|say ['\"]"))
        .then(pl.lit("Culture / Social"))
        .otherwise(pl.lit("Other / Niche"))
        .alias("tcat")
    ).drop("tl")

    all_settles = pl.concat([
        pl.read_parquet(f, columns=["qid", "ts", "proposer", "disputer", "price", "payout"])
        for f in sorted(PARTS.glob("settle_*.parquet"))
    ]).with_columns(pl.col("proposer").str.to_lowercase(), pl.col("disputer").str.to_lowercase())

    zero_addr = "0x" + "0" * 40
    s_disp = all_settles.filter(pl.col("disputer") != zero_addr).rename({"ts": "settle_ts", "price": "settle_price"}).sort("settle_ts")
    disp_s = disp_raw.with_columns(pl.col("proposer").str.to_lowercase(), pl.col("disputer").str.to_lowercase()).rename({"ts": "disp_ts", "price": "prop_price"}).sort("disp_ts")
    dj = disp_s.join_asof(
        s_disp.select(["qid", "proposer", "disputer", "settle_ts", "settle_price", "payout"]),
        left_on="disp_ts", right_on="settle_ts", by=["qid", "proposer", "disputer"], strategy="forward",
    ).with_columns(
        (pl.col("proposer") == pl.col("disputer")).alias("self_disp"),
        pl.when(pl.col("settle_ts").is_null()).then(pl.lit("UNSETTLED"))
        .when(pl.col("settle_price") < -1e10).then(pl.lit("TOO_EARLY"))
        .when((pl.col("settle_price") - pl.col("prop_price")).abs() < 1e-6).then(pl.lit("UPHELD"))
        .otherwise(pl.lit("OVERTURNED")).alias("kind"),
    ).sort(["qid", "disp_ts"]).with_columns(
        pl.col("disp_ts").rank("ordinal").over("qid").alias("disp_round")
    )

    qid_final = all_settles.sort("ts").group_by("qid").agg(final_settle_price=pl.col("price").last(), n_settles=pl.len())
    dj = dj.join(qid_final, on="qid", how="left").with_columns(
        (pl.col("final_settle_price").is_not_null() & ((pl.col("final_settle_price") - pl.col("prop_price")).abs() > 1e-6)).alias("diff_final")
    )

    # Selection-free Within-Proposer + Month + Exogenous-Title-Category FE on ALL 3,251,417 linked proposals!
    disp_flags = dj.group_by(["qid", "proposer"]).agg(
        is_disp=pl.lit(1),
        is_ov=(pl.col("kind") == "OVERTURNED").any().cast(pl.Int8),
        is_ov_final=pl.col("diff_final").any().cast(pl.Int8),
    )
    pos_flags = rec_all.filter(pl.col("own_prop1")).group_by(["qid", "cluster"]).agg(
        held_pre=(pl.col("dt_s") <= 0).any().cast(pl.Int8),
        held_any=pl.lit(1),
    )
    lp = (
        all_props.filter(pl.col("proposer").is_in(list(pt_props)))
        .with_columns(
            pl.col("proposer").replace_strict(p2cl).alias("cluster"),
            pl.from_epoch("ts", time_unit="s").dt.strftime("%Y-%m").alias("ym"),
        )
        .join(disp_flags, on=["qid", "proposer"], how="left")
        .join(pos_flags, on=["qid", "cluster"], how="left")
        .with_columns(
            pl.col("is_disp").fill_null(0).cast(pl.Float64),
            pl.col("is_ov").fill_null(0).cast(pl.Float64),
            pl.col("is_ov_final").fill_null(0).cast(pl.Float64),
            pl.col("held_pre").fill_null(0).cast(pl.Float64),
            pl.col("held_any").fill_null(0).cast(pl.Float64),
            (pl.col("cluster").replace_strict(cl_props_map, default=0) < 5000).alias("is_whale"),
        )
    )

    out["rq4_selection_free_proposer_ym_cat_fe"] = {
        "all_3.25M_disp_on_held_pre": exact_fe_lpm_cells(lp, "is_disp", "held_pre", ["proposer", "ym", "tcat"]),
        "all_3.25M_ov_on_held_pre": exact_fe_lpm_cells(lp, "is_ov", "held_pre", ["proposer", "ym", "tcat"]),
        "all_3.25M_ov_final_on_held_pre": exact_fe_lpm_cells(lp, "is_ov_final", "held_pre", ["proposer", "ym", "tcat"]),
        "all_3.25M_disp_on_held_any": exact_fe_lpm_cells(lp, "is_disp", "held_any", ["proposer", "ym", "tcat"]),
        "ind_3.18M_disp_on_held_pre": exact_fe_lpm_cells(lp.filter(~pl.col("is_whale")), "is_disp", "held_pre", ["proposer", "ym", "tcat"]),
        "ind_3.18M_ov_on_held_pre": exact_fe_lpm_cells(lp.filter(~pl.col("is_whale")), "is_ov", "held_pre", ["proposer", "ym", "tcat"]),
        "dir_71k_disp_on_held_pre": exact_fe_lpm_cells(lp.filter(pl.col("is_whale")), "is_disp", "held_pre", ["proposer", "ym", "tcat"]),
        "dir_71k_ov_on_held_pre": exact_fe_lpm_cells(lp.filter(pl.col("is_whale")), "is_ov", "held_pre", ["proposer", "ym", "tcat"]),
        "cat_dist_all_5.39M": all_props.group_by("tcat").agg(n=pl.len()).sort("n", descending=True).to_dicts(),
    }

    # 2. Within-category MOOV2 dispute rate Pre-V2 vs Post-V2 (replacing non-like-for-like 11.7x)
    all_disp_qids = dj.group_by(["qid", "proposer"]).agg(d=pl.lit(1))
    cat_v2 = (
        all_props.join(all_disp_qids, on=["qid", "proposer"], how="left")
        .with_columns(
            pl.col("d").fill_null(0),
            (pl.col("ts") >= v2_ts).alias("post_v2"),
        )
        .group_by(["tcat", "post_v2"])
        .agg(n_props=pl.len(), n_disp=pl.col("d").sum())
        .with_columns((pl.col("n_disp") / pl.col("n_props") * 100.0).round(4).alias("disp_pct"))
        .sort(["tcat", "post_v2"])
        .to_dicts()
    )
    out["within_category_dispute_pre_post_v2"] = cat_v2

    # 3. Verify all 41 conflicted binary cases & 63 self-harming cases against FINAL market settlement & dispute round!
    # Re-identify exact 41 and 63 qids via same logic as 03c
    d_aud = pl.read_parquet(DATA / "disputed_self_dealing_audit.parquet")
    ov_own = d_aud.filter(pl.col("is_trading_proposer") & pl.col("overturned") & (pl.col("trader_buy_cost") > 0)).unique(subset=["cluster", "qid"], keep="first")
    # Match ov_own with dj (round + final settle)
    dj_by_qp = dj.group_by(["qid", "proposer"]).agg(
        max_round=pl.col("disp_round").max(),
        n_disps_on_qid=pl.len(),
        diff_final=pl.col("diff_final").any(),
        final_p=pl.col("final_settle_price").last(),
    )
    # Also check how many of the 41 binary conflicted cases had round-1 vs round-2+ and diff_final!
    cl_wallets = {c["name"]: [w.lower() for w in c["traders"]] for c in cfg["clusters"]}
    tapes_cache = {}
    for w in {w.lower() for c in cfg["clusters"] for w in c["traders"]}:
        p = DATA / "tapes" / f"{w}.parquet"
        if p.exists():
            tapes_cache[w] = pl.read_parquet(p, columns=["cid", "side", "outcome", "price", "size", "ts"])
    qid_info = {}
    for r in rec_all.select(["cluster", "qid", "cid", "winner"]).unique().to_dicts():
        qid_info.setdefault((r["cluster"], r["qid"]), []).append((r["cid"].lower(), str(r["winner"] or "").strip().lower()))
    dj_map = {(r["qid"], r["proposer"].lower()): r for r in dj_by_qp.to_dicts()}
    ss_fin_check = {"total": 0, "diff_final": 0, "round2plus_qid": 0}
    sh_fin_check = {"total": 0, "diff_final": 0, "round2plus_qid": 0}
    qid_disp_cnt = {r["qid"]: r["n"] for r in disp_raw.group_by("qid").agg(n=pl.len()).to_dicts()}
    for r in ov_own.to_dicts():
        cl, qid, pts, pp, sp = r["cluster"], r["qid"], int(r["ts"]), r["price"], r["settled_price"]
        if sp is None or sp < -1e10 or abs(sp - 0.5) < 0.01 or not (pp in (0.0, 1.0) and sp in (0.0, 1.0) and pp != sp):
            continue
        cinfo = qid_info.get((cl, qid), [])
        if not cinfo:
            continue
        cids = {x[0] for x in cinfo}; winner = cinfo[0][1]
        wb = wbu = ws = lb_s = lbu = ls = 0.0
        for w in cl_wallets.get(cl, []):
            tdf = tapes_cache.get(w)
            if tdf is None or tdf.height == 0:
                continue
            for t in tdf.filter(pl.col("cid").str.to_lowercase().is_in(list(cids))).to_dicts():
                if int(t["ts"]) > pts:
                    continue
                iw = str(t["outcome"]).strip().lower() == winner
                sh = float(t["size"]); u = sh * float(t["price"])
                if t["side"] == "BUY":
                    if iw: wb += sh; wbu += u
                    else: lb_s += sh; lbu += u
                else:
                    if iw: ws += sh
                    else: ls += sh
        wn = max(0.0, wb - ws); ln = max(0.0, lb_s - ls)
        wc = wn * (wbu / wb if wb > 0 else 0.0); lc = ln * (lbu / lb_s if lb_s > 0 else 0.0)
        info_d = dj_map.get((qid, r["proposer"].lower()), {})
        dfin = bool(info_d.get("diff_final", False))
        r2p = qid_disp_cnt.get(qid, 1) >= 2
        if ln > wn and lc > 1.0:
            ss_fin_check["total"] += 1
            ss_fin_check["diff_final"] += int(dfin)
            ss_fin_check["round2plus_qid"] += int(r2p)
        elif wn > ln and wc > 1.0:
            sh_fin_check["total"] += 1
            sh_fin_check["diff_final"] += int(dfin)
            sh_fin_check["round2plus_qid"] += int(r2p)
    out["binary_cases_final_payout_check"] = {"self_serving_41": ss_fin_check, "self_harming_63": sh_fin_check}

    # 4. Exact Bond Payout Tiers (from rev) + exact bonus/self-dispute decomposition
    out["payout_tiers"] = rev["protocol_timeline_and_dispute_mech"]["payout_tier_dist"]
    out["undisputed_settle_pre_post_v2"] = rev["protocol_timeline_and_dispute_mech"]["undisputed_settle_pre_post_v2"]

    # 5. Channel-3 ERC-20 precision/recall at CLUSTER level (separating same-cluster wallet vs cross-cluster error!)
    gt_props = set(ch2c["proposer"].str.to_lowercase().to_list())
    erc_norm = erc20.with_columns(pl.col("from").str.to_lowercase().alias("src"), pl.col("to").str.to_lowercase().alias("dst"))
    all_moov2_set = set(lb["proposer"].str.to_lowercase().to_list())
    erc_pair = (
        erc_norm.with_columns(pl.min_horizontal("src", "dst").alias("a"), pl.max_horizontal("src", "dst").alias("b"))
        .group_by(["a", "b"]).agg(usd=pl.col("usd").sum())
    )
    cp_props: dict[str, set[str]] = defaultdict(set)
    cp_usd: dict[tuple[str, str], float] = defaultdict(float)
    for r in erc_pair.to_dicts():
        a, b, u = r["a"], r["b"], float(r["usd"])
        if a in all_moov2_set and b not in all_moov2_set:
            cp_props[b].add(a); cp_usd[(a, b)] += u
        elif b in all_moov2_set and a not in all_moov2_set:
            cp_props[a].add(b); cp_usd[(b, a)] += u
    erc_props_in_scan = (set(erc_norm["src"].to_list()) | set(erc_norm["dst"].to_list())) & all_moov2_set
    gt_in_scan = gt_props & erc_props_in_scan
    ch3_cl_eval = []
    for min_u in [5_000, 10_000, 25_000, 50_000]:
        for max_fi in [5, 10, 15]:
            # Check all (p, w) where p in gt_in_scan, w in w2cl, u>=min_u, fanin<=max_fi
            same_cl = 0; cross_cl = 0; hit_props = set()
            for (p, w), u in cp_usd.items():
                if p in gt_in_scan and w in w2cl and u >= min_u and len(cp_props[w]) <= max_fi:
                    if p2cl.get(p) == w2cl.get(w):
                        same_cl += 1
                        hit_props.add(p)
                    else:
                        cross_cl += 1
            ch3_cl_eval.append({
                "min_usd": min_u, "max_fanin": max_fi,
                "same_cluster_edges": same_cl, "cross_cluster_edges": cross_cl,
                "cluster_precision_pct": round(same_cl / max(1, same_cl + cross_cl) * 100, 1),
                "proposer_recall_pct": round(len(hit_props) / max(1, len(gt_in_scan)) * 100, 1),
                "n_gt_props_in_scan": len(gt_in_scan),
            })
    out["ch3_cluster_level_validation"] = ch3_cl_eval

    # 6. Trader-First 1.06x bootstrap 95% CI + exact g_both_sides_300s + within-market [-60s,0]
    tf_mults = []
    for c in cfg["clusters"]:
        pinfo = [lb_map[p.lower()] for p in c["proposers"] if p.lower() in lb_map]
        if not pinfo:
            continue
        fp = min(x[0] for x in pinfo)
        wdfs = [tapes_cache[w.lower()] for w in c["traders"] if w.lower() in tapes_cache and tapes_cache[w.lower()].height > 0]
        if not wdfs:
            continue
        tdf = pl.concat(wdfs)
        w30 = 30 * 86400
        pr30 = tdf.filter((pl.col("ts") >= fp - w30) & (pl.col("ts") < fp))
        po30 = tdf.filter((pl.col("ts") >= fp) & (pl.col("ts") < fp + w30))
        pr_rate = float((pr30["price"] * pr30["size"]).sum()) / max(1.0, min(30.0, (fp - int(pr30["ts"].min())) / 86400.0)) if pr30.height else 0.0
        po_rate = float((po30["price"] * po30["size"]).sum()) / max(1.0, min(30.0, (int(po30["ts"].max()) - fp) / 86400.0)) if po30.height else 0.0
        if pr_rate >= 100:
            tf_mults.append(po_rate / pr_rate)
    arr_m = np.array(tf_mults)
    rng = np.random.default_rng(42)
    bm = [np.median(arr_m[rng.integers(0, len(arr_m), len(arr_m))]) for _ in range(5000)]
    out["trader_first_mult_ci"] = {
        "n_active_pre30": len(arr_m),
        "median_mult": round(float(np.median(arr_m)), 2),
        "ci95": [round(float(np.percentile(bm, 2.5)), 2), round(float(np.percentile(bm, 97.5)), 2)],
    }
    out["table4_effective_clusters"] = {
        "g_both_sides_300s": rev["econometrics_overhaul"]["table4_specs"]["g_both_sides_300s"],
        "g_both_sides_300s_ge5": rev["econometrics_overhaul"]["table4_specs"]["g_both_sides_300s_ge5"],
        "within_market_pre60": rev["econometrics_overhaul"]["within_market_pre60"],
    }

    (DATA / "review_followup_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
