"""
Final forensic audit fixes (reproducible):
1. Exact 1-to-1 proposal-to-dispute matching on all 3,251,417 linked proposals
   (sum(is_disp) == 2,194 exactly, eliminating 337 multi-round (qid,proposer) overcounts).
2. Re-estimate Table 11 (Proposer Address FE + Month FE + 7-Category FE, CR1 + WCB)
   on exact 1-to-1 proposal-level flags.
3. Clean RQ4 placebo: RivalHeldPre (another linked cluster held a pre-proposal position
   on the same market, avoiding HeldPostOnly reverse causality) + Gamma market volume control
   (log(1 + vol) and 6-bin volume FE).
4. Empirical test of wider-horizon ([-1h, 0] and All Pre) selective-winner-proposal mechanism:
   Full FE on Loss Probability, Entry-Price Discount, and ROI restricted to winning positions.
"""
import json, re
from pathlib import Path
import numpy as np
import polars as pl
from scipy import stats
import scipy.sparse as sp

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
PARTS = DATA / "moov2_parts"

def classify_title(t: str) -> str:
    if not t:
        return "Other / Niche"
    tl = t.lower()
    if re.search(r"\b(btc|bitcoin|eth|ethereum|sol|solana|xrp|doge|crypto|token|coin|defi|usdc|usdt|bnb|ada|avax|sui|hyperliquid|fdv|airdrop|mainnet)\b", tl):
        return "Crypto"
    if re.search(r"\b(temperature|weather|rain|snow|hurricane|storm|wind|celsius|fahrenheit|precip|highest temp|lowest temp)\b", tl):
        return "Weather"
    if re.search(r"\b(vs\.?|nba|nfl|nhl|mlb|ufc|mma|atp|wta|fifa|uefa|premier league|champions league|la liga|serie a|bundesliga|ligue 1|ncaa|esports|cs2|csgo|dota|valorant|lol:|league of legends|f1|formula 1|tennis|soccer|football|basketball|baseball|hockey|golf|boxing|cricket|playoffs|world cup|super bowl|win on 202|map \d|game \d|set \d|round \d|spread:|o/u )\b", tl):
        return "Sports / Esports"
    if re.search(r"\b(trump|biden|harris|election|senate|house|congress|president|governor|mayor|parliament|minister|putin|zelensky|ukraine|russia|china|taiwan|israel|gaza|iran|nato|tariff|sanction|ceasefire|treaty|supreme court|democrat|republican|gop|vote|poll|cabinet|impeach|war|strike on|invade)\b", tl):
        return "Politics / Geo"
    if re.search(r"\b(fed|fomc|cpi|inflation|gdp|unemployment|interest rate|bps|recession|s&p|nasdaq|dow|stock|earnings|revenue|ipo|tesla|apple|nvidia|microsoft|google|amazon|meta|oil|gold|treasury|yield|jobs report|payroll|rate cut|rate hike)\b", tl):
        return "Macro / KPI / Fin"
    if re.search(r"\b(tweet|tweets|x post|youtube|tiktok|spotify|billboard|oscar|grammy|emmy|box office|movie|album|song|netflix|taylor swift|elon musk|mrbeast|twitch|streamer|follower|subscriber|views|rotten tomatoes|metacritic|soundtrack|game of the year)\b", tl):
        return "Culture / Social"
    return "Other / Niche"

def exact_fe_lpm_multi(df: pl.DataFrame, y_col: str, x_cols: list[str], cell_cols: list[str], cluster_col: str = "cluster", wcb_B: int = 999, seed: int = 42):
    """Exact within-cell demeaned LPM (Frisch-Waugh-Lovell) for 1+ regressors with CR1 SEs and score WCB."""
    # Compute cell means for y and each x
    agg_exprs = [pl.col(y_col).mean().alias("_ym")] + [pl.col(xc).mean().alias(f"_xm_{i}") for i, xc in enumerate(x_cols)]
    sub = df.select([y_col, cluster_col] + x_cols + cell_cols)
    cell_m = sub.group_by(cell_cols).agg(agg_exprs)
    d = sub.join(cell_m, on=cell_cols, how="left")
    y_t = (d[y_col] - d["_ym"]).to_numpy().astype(np.float64)
    X_t = np.column_stack([(d[xc] - d[f"_xm_{i}"]).to_numpy().astype(np.float64) for i, xc in enumerate(x_cols)])
    cl = d[cluster_col].to_numpy()
    N, K = X_t.shape
    XtX = X_t.T @ X_t
    Xty = X_t.T @ y_t
    beta = np.linalg.solve(XtX, Xty)
    resid = y_t - X_t @ beta

    # Map clusters to integer codes
    u_cl, inv = np.unique(cl, return_inverse=True)
    G = len(u_cl)
    # Cluster scores: G x K
    S = np.zeros((G, K), dtype=np.float64)
    for k in range(K):
        np.add.at(S[:, k], inv, X_t[:, k] * resid)
    meat = S.T @ S
    bread = np.linalg.inv(XtX)
    n_cells = cell_m.height
    dof_adj = (G / max(1, G - 1)) * ((N - 1) / max(1, N - K - n_cells))
    V = dof_adj * (bread @ meat @ bread)

    res = {"N": int(N), "G": int(G), "n_cells": int(n_cells)}
    rng = np.random.default_rng(seed)
    for j, xc in enumerate(x_cols):
        b = float(beta[j])
        se = float(np.sqrt(max(0.0, V[j, j])))
        tval = b / se if se > 0 else np.nan
        pval = float(2.0 * stats.t.sf(abs(tval), df=G - 1))
        tc = float(stats.t.ppf(0.975, df=G - 1))
        # Score wild cluster bootstrap for regressor j (Kline & Santos 2012)
        p_wcb = None
        if wcb_B > 0 and j == 0:
            # Restricted residuals under H0: beta_j = 0
            if K == 1:
                e0 = y_t
                s0 = np.zeros(G, dtype=np.float64)
                np.add.at(s0, inv, X_t[:, 0] * e0)
                obs_t = abs(s0.sum()) / np.sqrt((s0 ** 2).sum() + 1e-30)
                W = rng.choice([-1.0, 1.0], size=(wcb_B, G))
                bs = W @ s0
                bse = np.sqrt((s0 ** 2).sum() + 1e-30)
                p_wcb = float((np.abs(bs) / bse >= obs_t).mean())
            else:
                # Partial out other regressors from X_t[:, 0] and y_t
                X_oth = X_t[:, 1:]
                P_inv = np.linalg.pinv(X_oth.T @ X_oth)
                x0_perp = X_t[:, 0] - X_oth @ (P_inv @ (X_oth.T @ X_t[:, 0]))
                y_perp = y_t - X_oth @ (P_inv @ (X_oth.T @ y_t))
                s0 = np.zeros(G, dtype=np.float64)
                np.add.at(s0, inv, x0_perp * y_perp)
                obs_t = abs(s0.sum()) / np.sqrt((s0 ** 2).sum() + 1e-30)
                W = rng.choice([-1.0, 1.0], size=(wcb_B, G))
                bs = W @ s0
                bse = np.sqrt((s0 ** 2).sum() + 1e-30)
                p_wcb = float((np.abs(bs) / bse >= obs_t).mean())
        res[xc] = {
            "coef_pp": round(b * 100, 4),
            "se_cr1_pp": round(se * 100, 4),
            "ci95_pp": [round((b - tc * se) * 100, 4), round((b + tc * se) * 100, 4)],
            "tstat": round(tval, 2),
            "p_cr1": round(pval, 6),
            "p_wcb": round(p_wcb, 4) if p_wcb is not None else None,
        }
    return res

def main():
    out = {}
    clusters = json.loads((DATA / "proposer_trader_clusters.json").read_text())["clusters"]
    p2cl = {p.lower(): c["name"] for c in clusters for p in c["proposers"]}
    cl_props_map = {c["name"]: c["moov2_n_props"] for c in clusters}
    pt_props = set(p2cl.keys())

    props = pl.concat([pl.read_parquet(p) for p in sorted(PARTS.glob("propose_*.parquet"))])
    disps = pl.concat([pl.read_parquet(p) for p in sorted(PARTS.glob("dispute_*.parquet"))])
    settles = pl.concat([pl.read_parquet(p) for p in sorted(PARTS.glob("settle_*.parquet"))])

    # Normalize lowercase proposer/disputer
    props = props.with_columns(pl.col("proposer").str.to_lowercase())
    disps = disps.with_columns(pl.col("proposer").str.to_lowercase(), pl.col("disputer").str.to_lowercase())
    settles = settles.with_columns(pl.col("proposer").str.to_lowercase(), pl.col("disputer").str.to_lowercase())

    # 1. Exact 1-to-1 dispute-to-settle matching
    zero = "0x" + "0" * 40
    d_set = settles.filter(pl.col("disputer") != zero)
    d_ord = disps.sort(["qid", "proposer", "disputer", "ts"]).with_columns(pl.cum_count("ts").over(["qid", "proposer", "disputer"]).alias("k"))
    s_ord = d_set.sort(["qid", "proposer", "disputer", "ts"]).with_columns(pl.cum_count("ts").over(["qid", "proposer", "disputer"]).alias("k"))
    # Final binary settle price per qid (last settle with price in {0, 0.5, 1})
    final_bin = settles.filter(pl.col("price").is_in([0.0, 0.5, 1.0])).sort(["qid", "ts"]).group_by("qid").last().select(["qid", pl.col("price").alias("final_bin_price")])
    dm = d_ord.join(
        s_ord.select(["qid", "proposer", "disputer", "k", pl.col("price").alias("s_price"), "payout"]),
        on=["qid", "proposer", "disputer", "k"], how="left"
    ).join(final_bin, on="qid", how="left").with_columns(
        is_self=(pl.col("proposer") == pl.col("disputer")),
        outcome=pl.when(pl.col("s_price").is_null()).then(pl.lit("UNSETTLED"))
         .when(pl.col("s_price") == pl.col("price")).then(pl.lit("UPHELD"))
         .when(pl.col("s_price") < -1e10).then(pl.lit("TOO_EARLY"))
         .otherwise(pl.lit("OVERTURNED")),
    ).with_columns(
        diff_final_bin=(pl.col("final_bin_price").is_not_null() & ((pl.col("final_bin_price") - pl.col("price")).abs() > 1e-6))
    )

    # 2. EXACT 1-to-1 proposal-to-dispute matching!
    # For each dispute, match to the single latest proposal by the same (qid, proposer) with prop_ts <= disp_ts
    # Using rank within (qid, proposer) sorted by ts: first verify every dispute has an exact matching proposal!
    linked_p = props.filter(pl.col("proposer").is_in(list(pt_props))).with_row_index("pid")
    linked_d = dm.filter(pl.col("proposer").is_in(list(pt_props)))
    assert linked_d.height == 2194, f"Expected 2194 linked disputes, got {linked_d.height}"

    # Match each linked dispute to exact single pid via join_asof (backward on ts, by=[qid, proposer])
    lp_sorted = linked_p.select(["pid", "qid", "proposer", "ts"]).sort("ts")
    ld_sorted = linked_d.select(["qid", "proposer", "ts", "outcome", "is_self", "diff_final_bin"]).sort("ts")
    matched_d = ld_sorted.join_asof(lp_sorted, on="ts", by=["qid", "proposer"], strategy="backward")
    n_unmatched = matched_d["pid"].null_count()
    n_unique_pid = matched_d["pid"].n_unique()
    print(f"Exact 1-to-1 proposal-dispute match: total={matched_d.height}, unmatched={n_unmatched}, unique_pid={n_unique_pid}")
    pid_flags = matched_d.drop_nulls("pid").group_by("pid").agg(
        is_disp=pl.lit(1),
        is_ov=(pl.col("outcome") == "OVERTURNED").any().cast(pl.Int8),
        is_ov_final=pl.col("diff_final_bin").any().cast(pl.Int8),
    )

    # 3. Position flags: HeldPre (own cluster), HeldPostOnly (own cluster), RivalHeldPre (OTHER linked cluster!)
    rec = pl.read_parquet(DATA / "reconciled_own_and_cf_positions.parquet")
    own_flags = rec.filter(pl.col("own_prop1")).group_by(["qid", "cluster"]).agg(
        held_any=pl.lit(1),
        held_pre=(pl.col("dt_s") <= 0).any().cast(pl.Int8),
        held_pre_qid_exact=((pl.col("dt_s") <= 0) & (pl.col("match_kind") == "qid")).any().cast(pl.Int8),
    ).with_columns(
        held_post_only=((pl.col("held_any") == 1) & (pl.col("held_pre") == 0)).cast(pl.Int8)
    )
    # RivalHeldPre: ANY linked cluster held a pre-proposal position on qid, where cluster != proposer's cluster
    # Count unique clusters holding pre-proposal position per qid (across ALL reconciled positions, both own_prop1 and cf!)
    pre_holders = rec.filter(pl.col("dt_s") <= 0).select(["qid", "cluster"]).unique()
    qid_pre_cnt = pre_holders.group_by("qid").agg(pl.len().alias("n_pre_cl"))
    # Gamma volume lookup by qid
    gamma_t = pl.read_parquet(DATA / "gamma_enriched_targets.parquet")
    g_vol = gamma_t.select(["qid", pl.col("vol").cast(pl.Float64).alias("g_vol")]).unique("qid")

    # Classify titles once on unique titles
    uniq_t = linked_p.select("title").unique().with_columns(
        pl.col("title").map_elements(classify_title, return_dtype=pl.Utf8).alias("tcat")
    )

    lp = (
        linked_p
        .with_columns(
            pl.col("proposer").replace_strict(p2cl).alias("cluster"),
            pl.from_epoch("ts", time_unit="s").dt.strftime("%Y-%m").alias("ym"),
        )
        .join(uniq_t, on="title", how="left")
        .join(pid_flags, on="pid", how="left")
        .join(own_flags, on=["qid", "cluster"], how="left")
        .join(qid_pre_cnt, on="qid", how="left")
        .join(g_vol, on="qid", how="left")
        .with_columns(
            pl.col("is_disp").fill_null(0).cast(pl.Float64),
            pl.col("is_ov").fill_null(0).cast(pl.Float64),
            pl.col("is_ov_final").fill_null(0).cast(pl.Float64),
            pl.col("held_any").fill_null(0).cast(pl.Float64),
            pl.col("held_pre").fill_null(0).cast(pl.Float64),
            pl.col("held_pre_qid_exact").fill_null(0).cast(pl.Float64),
            pl.col("held_post_only").fill_null(0).cast(pl.Float64),
            pl.col("n_pre_cl").fill_null(0),
            pl.col("cluster").replace_strict(cl_props_map, default=0).alias("cl_props"),
        )
        .with_columns(
            # RivalHeldPre = 1 if at least one OTHER linked cluster held a pre-proposal position on qid
            ((pl.col("n_pre_cl") - pl.col("held_pre").cast(pl.Int64)) > 0).cast(pl.Float64).alias("rival_held_pre"),
            pl.col("g_vol").is_not_null().cast(pl.Float64).alias("has_gamma"),
            pl.col("g_vol").fill_null(0.0).log1p().alias("log1p_vol"),
            pl.when(pl.col("g_vol").is_null()).then(pl.lit("no_g"))
             .when(pl.col("g_vol") <= 0).then(pl.lit("v0"))
             .when(pl.col("g_vol") < 1000).then(pl.lit("v1"))
             .when(pl.col("g_vol") < 10000).then(pl.lit("v2"))
             .when(pl.col("g_vol") < 100000).then(pl.lit("v3"))
             .when(pl.col("g_vol") < 1000000).then(pl.lit("v4"))
             .otherwise(pl.lit("v5")).alias("g_vol_bin"),
            (pl.col("cl_props") < 5000).alias("is_lf"),
        )
    )

    # Verify exact sum!
    tot_disp = int(lp["is_disp"].sum())
    hp1 = lp.filter(pl.col("held_pre") == 1)
    hp0 = lp.filter(pl.col("held_pre") == 0)
    rh1 = lp.filter((pl.col("held_pre") == 0) & (pl.col("rival_held_pre") == 1))
    rh0 = lp.filter((pl.col("held_pre") == 0) & (pl.col("rival_held_pre") == 0))
    out["rq4_exact_raw"] = {
        "n_total": lp.height,
        "total_disputed_props": tot_disp,
        "overall_disp_pct": round(tot_disp / lp.height * 100, 4),
        "held_pre_n": hp1.height,
        "held_pre_disp_n": int(hp1["is_disp"].sum()),
        "held_pre_disp_pct": round(hp1["is_disp"].mean() * 100, 4),
        "held_pre_ov_n": int(hp1["is_ov"].sum()),
        "held_pre_ov_pct": round(hp1["is_ov"].mean() * 100, 4),
        "no_pre_n": hp0.height,
        "no_pre_disp_n": int(hp0["is_disp"].sum()),
        "no_pre_disp_pct": round(hp0["is_disp"].mean() * 100, 4),
        "no_pre_ov_n": int(hp0["is_ov"].sum()),
        "no_pre_ov_pct": round(hp0["is_ov"].mean() * 100, 4),
        "raw_ratio_disp": round(hp1["is_disp"].mean() / hp0["is_disp"].mean(), 2),
        "rival_only_n": rh1.height,
        "rival_only_disp_pct": round(rh1["is_disp"].mean() * 100, 4),
        "neither_n": rh0.height,
        "neither_disp_pct": round(rh0["is_disp"].mean() * 100, 4),
    }
    print("\n=== RQ4 EXACT 1-TO-1 RAW RATES ===")
    print(json.dumps(out["rq4_exact_raw"], indent=2))

    # Re-estimate ALL Table 11 specs on exact 1-to-1 flags + RivalHeldPre placebo + Volume controls!
    cells = ["proposer", "ym", "tcat"]
    cells_vol = ["proposer", "ym", "tcat", "g_vol_bin"]
    specs = {
        "disp_all": exact_fe_lpm_multi(lp, "is_disp", ["held_pre"], cells, wcb_B=1999),
        "ov_all": exact_fe_lpm_multi(lp, "is_ov", ["held_pre"], cells, wcb_B=1999),
        "ov_final_all": exact_fe_lpm_multi(lp, "is_ov_final", ["held_pre"], cells, wcb_B=999),
        "disp_excl_groyper": exact_fe_lpm_multi(lp.filter(pl.col("cluster") != "GroyperFinancialServices"), "is_disp", ["held_pre"], cells, wcb_B=1999),
        "ov_excl_groyper": exact_fe_lpm_multi(lp.filter(pl.col("cluster") != "GroyperFinancialServices"), "is_ov", ["held_pre"], cells, wcb_B=1999),
        "disp_ind": exact_fe_lpm_multi(lp.filter(~pl.col("is_lf")), "is_disp", ["held_pre"], cells, wcb_B=1999),
        "ov_ind": exact_fe_lpm_multi(lp.filter(~pl.col("is_lf")), "is_ov", ["held_pre"], cells, wcb_B=999),
        "disp_lf": exact_fe_lpm_multi(lp.filter(pl.col("is_lf")), "is_disp", ["held_pre"], cells, wcb_B=999),
        "ov_lf": exact_fe_lpm_multi(lp.filter(pl.col("is_lf")), "is_ov", ["held_pre"], cells, wcb_B=999),
        "disp_qid_exact": exact_fe_lpm_multi(lp, "is_disp", ["held_pre_qid_exact"], cells, wcb_B=999),
        # NEW CLEAN PLACEBO: RivalHeldPre + Volume controls!
        "disp_joint_rival": exact_fe_lpm_multi(lp, "is_disp", ["held_pre", "rival_held_pre"], cells, wcb_B=1999),
        "ov_joint_rival": exact_fe_lpm_multi(lp, "is_ov", ["held_pre", "rival_held_pre"], cells, wcb_B=1999),
        "disp_joint_rival_volbin": exact_fe_lpm_multi(lp, "is_disp", ["held_pre", "rival_held_pre"], cells_vol, wcb_B=1999),
        "ov_joint_rival_volbin": exact_fe_lpm_multi(lp, "is_ov", ["held_pre", "rival_held_pre"], cells_vol, wcb_B=1999),
        "disp_gamma_only_rival_logvol": exact_fe_lpm_multi(lp.filter(pl.col("has_gamma") == 1), "is_disp", ["held_pre", "rival_held_pre", "log1p_vol"], cells, wcb_B=1999),
        "ov_gamma_only_rival_logvol": exact_fe_lpm_multi(lp.filter(pl.col("has_gamma") == 1), "is_ov", ["held_pre", "rival_held_pre", "log1p_vol"], cells, wcb_B=1999),
    }
    out["rq4_exact_specs"] = specs
    print("\n=== RQ4 EXACT 1-TO-1 REGRESSIONS + RIVAL PLACEBO + VOLUME CONTROL ===")
    for k, v in specs.items():
        print(f"  {k:30s}: {v}")

    # 4. Exact wider-horizon selective-winner test matching 03d's exact vol_bin quantiles/edges
    # Let's check 03d's exact vol_bin first: 0, 100, 1k, 10k, 100k, >100k
    pos = rec.filter((pl.col("resolved") == True) & (pl.col("buy_cost") > 0)).with_columns(
        roi_bps=(pl.col("gross_pnl") / pl.col("buy_cost")) * 1e4,
        disc_bps=(1.0 - pl.col("avg_buy_p")) * 1e4,
        loss_pp=(1.0 - pl.col("won").cast(pl.Float64)) * 100.0,
        own=pl.col("own_prop1").cast(pl.Float64),
        ym=pl.from_epoch(pl.col("prop1_ts"), time_unit="s").dt.strftime("%Y-%m"),
        vol_bin=pl.when(pl.col("vol") <= 0).then(pl.lit("0"))
         .when(pl.col("vol") < 100).then(pl.lit("1"))
         .when(pl.col("vol") < 1000).then(pl.lit("2"))
         .when(pl.col("vol") < 10000).then(pl.lit("3"))
         .when(pl.col("vol") < 100000).then(pl.lit("4"))
         .otherwise(pl.lit("5")),
    )
    def run_fe_wls_exact(df, y_col):
        sub = df.drop_nulls(subset=[y_col, "own", "buy_cost", "cluster", "vol_bin", "segment", "ym"])
        n = sub.height
        y = sub[y_col].to_numpy().astype(float)
        x = sub["own"].to_numpy().astype(float)
        w = np.clip(sub["buy_cost"].to_numpy().astype(float), 1e-12, None)
        sw = np.sqrt(w)
        mats = [sp.csc_matrix(x[:, None])]
        for fc in ["cluster", "vol_bin", "segment", "ym"]:
            vals = sub[fc].cast(pl.Utf8).to_list()
            uniq = sorted(set(vals))
            idx_map = {v: i for i, v in enumerate(uniq)}
            cols_i = np.array([idx_map[v] for v in vals])
            mask = cols_i > 0
            mats.append(sp.csc_matrix((np.ones(mask.sum()), (np.where(mask)[0], cols_i[mask] - 1)), shape=(n, len(uniq) - 1)))
        mats.append(sp.csc_matrix(np.ones((n, 1))))
        X = sp.hstack(mats, format="csc")
        Xw = X.multiply(sw[:, None])
        XtX = (Xw.T @ Xw).toarray()
        beta = np.linalg.lstsq(XtX, Xw.T @ (y * sw), rcond=None)[0]
        resid = y - (X @ beta)
        cl_vals = sub["cluster"].cast(pl.Utf8).to_list()
        cl_uniq = sorted(set(cl_vals))
        G = len(cl_uniq)
        cl_idx = np.array([{v: i for i, v in enumerate(cl_uniq)}[v] for v in cl_vals])
        C = sp.csc_matrix((np.ones(n), (cl_idx, np.arange(n))), shape=(G, n))
        S = (C @ X.multiply((w * resid)[:, None])).toarray()
        bread = np.linalg.pinv(XtX)
        K = XtX.shape[0]
        V = (G / (G - 1)) * ((n - 1) / max(n - K, 1)) * (bread @ (S.T @ S) @ bread)
        se = float(np.sqrt(max(V[0, 0], 0.0)))
        tv = float(beta[0] / se)
        pv = float(2 * stats.t.sf(abs(tv), df=G - 1))
        return {"b": round(float(beta[0]), 2), "se": round(se, 2), "p": round(pv, 4), "N": n, "G": G}

    wh = {}
    for lbl, cond in [
        ("pre_5m", (pl.col("dt_s") >= -300) & (pl.col("dt_s") <= 0)),
        ("pre_1h", (pl.col("dt_s") >= -3600) & (pl.col("dt_s") <= 0)),
        ("all_pre", pl.col("dt_s") <= 0),
    ]:
        sub = pos.filter(cond)
        wh[lbl] = {
            "roi_all": run_fe_wls_exact(sub, "roi_bps"),
            "loss_pp": run_fe_wls_exact(sub, "loss_pp"),
            "disc_bps": run_fe_wls_exact(sub, "disc_bps"),
            "roi_won_only": run_fe_wls_exact(sub.filter(pl.col("won") == True), "roi_bps"),
            "wr_own_pct": round(sub.filter(pl.col("own_prop1"))["won"].mean() * 100, 2),
            "wr_riv_pct": round(sub.filter(~pl.col("own_prop1"))["won"].mean() * 100, 2),
        }
    out["wider_horizon_winner_test"] = wh
    print("\n=== WIDER-HORIZON SELECTIVE-WINNER TEST (EXACT VOL_BIN) ===")
    print(json.dumps(wh, indent=2))

    (DATA / "review_audit_v2.json").write_text(json.dumps(out, indent=2))
    print("\nSaved data/review_audit_v2.json")

if __name__ == "__main__":
    main()
