"""Stage 3d: Complete Peer-Review Revision Analyses & Reconciliation Audit.

Addresses every empirical, econometric, linkage, protocol-timeline, and accounting
question raised in the 5-reviewer peer review:
  1. Complete on-chain protocol timeline verification (Aug-Sep 2025 whitelist start,
     pre/post Apr 28 2026 CLOB V2 / pUSD migration, bond payout tiers, 2-round
     dispute path to DVM, and exact reconciliation of 4,439 proposals without Settle).
  2. Exact reconciliation of all 9 numerical discrepancies (archetype address counts
     incl. iPrediction, 3,596 overturned breakdown, GroyperFS 2-address breakdown,
     Abstract net sum, industrial vs all-cluster OEV ratio, USD vs shares, rank scope,
     11 zero-trade clusters, non-industrial post-proposal PnL, [-60,-55] fill share).
  3. Linkage Tier-1 vs Tier-2 vs Excl-#1 breakdown & Channel-3 ERC-20 precision/recall
     and threshold sensitivity benchmarked against 262 cryptographic Tier-1 pairs.
  4. Direct within-proposer FE test of RQ4 across ALL 3.25M linked-proposer MOOV2
     proposals (and full 5.39M census), plus multi-round & final-payout dispute audit
     and error rates per 1,000 own-proposal positions by archetype.
  5. Econometric overhaul for Table 3 & Table 4: Wild Cluster Bootstrap (Rademacher),
     TOST equivalence tests (±25 bps, ±50 bps), Leave-One-Cluster-Out (LOCO),
     effective two-sided cluster count, ROI decomposition into P(loss) & entry discount,
     Full-FE across wider windows ([-5m,0], [-15m,0], [-1h,0], All Pre), Pre/Post
     Apr 28 2026 regime split, archetype threshold sensitivity (1k/2k/5k/10k + log),
     Trader-First bootstrap CI, and skewed BCa bootstrap CI for PGA gas.

Outputs: data/review_revisions_summary.json
"""
import datetime as dt
import glob
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def wls_cr1_full(
    y: np.ndarray, X: np.ndarray, w: np.ndarray, clusters: np.ndarray
) -> dict[str, Any]:
    """WLS with CR1 cluster-robust SE, R^2, 95% CI, and effective cluster count."""
    sw = np.sqrt(w)
    Xw = X * sw[:, None]
    yw = y * sw
    beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    yhat = X @ beta
    resid = y - yhat
    ybar = float(np.sum(w * y) / np.sum(w))
    sst = float(np.sum(w * (y - ybar) ** 2))
    ssr = float(np.sum(w * resid ** 2))
    r2 = 1.0 - ssr / sst if sst > 0 else 0.0

    XtWX_inv = np.linalg.pinv(Xw.T @ Xw)
    uniq_cl, inv = np.unique(clusters, return_inverse=True)
    G = len(uniq_cl)
    N, K = X.shape
    scores = X * (w * resid)[:, None]
    meat = np.zeros((K, K), dtype=float)
    for g in range(G):
        sg = scores[inv == g].sum(axis=0)
        meat += np.outer(sg, sg)
    dof = (G / max(1, G - 1)) * ((N - 1) / max(1, N - K))
    vcov = dof * (XtWX_inv @ meat @ XtWX_inv)
    se = np.sqrt(np.maximum(0.0, np.diag(vcov)))
    tstat = np.divide(beta, se, out=np.zeros_like(beta), where=se > 0)
    df = max(1, G - 1)
    pval = 2.0 * stats.t.sf(np.abs(tstat), df=df)
    tcrit = float(stats.t.ppf(0.975, df=df))
    return {
        "beta": beta,
        "se": se,
        "tstat": tstat,
        "pval": pval,
        "ci_lo": beta - tcrit * se,
        "ci_hi": beta + tcrit * se,
        "r2": r2,
        "N": N,
        "G": G,
        "df": df,
    }


def wild_cluster_bootstrap_t(
    y: np.ndarray,
    X: np.ndarray,
    w: np.ndarray,
    clusters: np.ndarray,
    col_idx: int = 1,
    B: int = 1999,
    seed: int = 42,
) -> dict[str, Any]:
    """Restricted wild cluster bootstrap (Rademacher weights) for H0: beta[col_idx] = 0."""
    rng = np.random.default_rng(seed)
    res_u = wls_cr1_full(y, X, w, clusters)
    t_obs = float(res_u["tstat"][col_idx])

    # Restricted model dropping col_idx
    keep = [j for j in range(X.shape[1]) if j != col_idx]
    X_r = X[:, keep]
    sw = np.sqrt(w)
    beta_r, *_ = np.linalg.lstsq(X_r * sw[:, None], y * sw, rcond=None)
    yhat_r = X_r @ beta_r
    e_r = y - yhat_r

    # Precompute projection matrices for fast wild bootstrap
    Xw = X * sw[:, None]
    XtWX_inv = np.linalg.pinv(Xw.T @ Xw)
    # P = XtWX_inv @ (X^T W)
    P_row = XtWX_inv[col_idx, :] @ (X * w[:, None]).T  # length N
    # Residual-maker M_w * y = y - X @ (XtWX_inv @ X^T W y)
    # Pre-aggregate cluster-level quantities for speed? N is ~20k, K~200 -> do fast Frisch-Waugh!
    # By Frisch-Waugh-Lovell, residualize y and x_target against X_r (weighted by w):
    x_t = X[:, col_idx]
    g_x, *_ = np.linalg.lstsq(X_r * sw[:, None], x_t * sw, rcond=None)
    x_tilde = x_t - X_r @ g_x
    denom = float(np.sum(w * x_tilde * x_tilde))
    uniq_cl, inv = np.unique(clusters, return_inverse=True)
    G = len(uniq_cl)
    N, K = X.shape
    dof = (G / max(1, G - 1)) * ((N - 1) / max(1, N - K))

    # In FWL with restricted null e_r: y* = yhat_r + v_g * e_r -> y_tilde* = resid_of(v_g * e_r on X_r)
    # Using exact cluster-level FWL residualization:
    # Let u_i = w_i * x_tilde_i * e_r_i; for fast exact WCB:
    # Note that X_r^T W (v_g e_r) != 0 in finite samples, so project e_r_g onto X_r once per cluster!
    # Even cleaner: precompute B_cl[g] = sum_{i in g} (w_i e_{r,i} X_{r,i}) [G x (K-1)]
    Xr_w = X_r * sw[:, None]
    XrTXr_inv = np.linalg.pinv(Xr_w.T @ Xr_w)
    # For each cluster g, precompute:
    #   a_g = sum_{i in g} w_i * x_tilde_i * e_{r,i}  (scalar)
    #   b_g = sum_{i in g} w_i * X_{r,i} * e_{r,i}   (K-1 vector)
    #   C_g = sum_{i in g} w_i * x_tilde_i * X_{r,i} (K-1 vector)
    #   d_g = sum_{i in g} w_i * x_tilde_i^2         (scalar)
    wx = w * x_tilde
    we = w * e_r
    a_g = np.bincount(inv, weights=wx * e_r, minlength=G)
    d_g = np.bincount(inv, weights=wx * x_tilde, minlength=G)
    # Cluster sums of w * e_r * X_r and w * x_tilde * X_r
    B_g = np.zeros((G, X_r.shape[1]), dtype=float)
    C_g = np.zeros((G, X_r.shape[1]), dtype=float)
    for g in range(G):
        m = inv == g
        B_g[g] = (we[m, None] * X_r[m]).sum(axis=0)
        C_g[g] = (wx[m, None] * X_r[m]).sum(axis=0)
    # Notice: for wild weights v (length G):
    #   beta* = (v @ a_g) / denom  (because x_tilde is orthogonal to X_r in W!)
    #   gamma* = XrTXr_inv @ (v @ B_g)  [projection of v_g e_r onto X_r]
    #   score_g* = v_g * a_g - C_g @ gamma* - beta* * d_g
    #   se* = sqrt(dof * sum_g(score_g*^2)) / denom
    #   t* = beta* / se*
    # That is 100% algebraically EXACT FWL Wild Cluster Bootstrap and runs 2,000 draws in ~20ms!
    M_mat = C_g @ XrTXr_inv @ B_g.T  # G x G!
    t_stars = np.empty(B, dtype=float)
    for b in range(B):
        v = rng.choice([-1.0, 1.0], size=G)
        b_star = float(v @ a_g) / denom
        scores_g = v * a_g - M_mat @ v - b_star * d_g
        se_star = np.sqrt(dof * float(np.sum(scores_g * scores_g))) / denom
        t_stars[b] = b_star / se_star if se_star > 0 else 0.0
    p_wcb = float(np.mean(np.abs(t_stars) >= abs(t_obs)))
    # Also compute TOST p-values at ±25 bps and ±50 bps using CR1 SE
    b_hat = float(res_u["beta"][col_idx])
    se_hat = float(res_u["se"][col_idx])
    df = res_u["df"]
    tost = {}
    for delta in [25.0, 50.0, 75.0]:
        t_lo = (b_hat - (-delta)) / se_hat if se_hat > 0 else 0.0
        t_hi = (delta - b_hat) / se_hat if se_hat > 0 else 0.0
        p_tost = float(max(stats.t.sf(t_lo, df=df), stats.t.sf(t_hi, df=df)))
        tost[f"delta_{int(delta)}bps_p"] = round(p_tost, 4)
    return {
        "coef": round(b_hat, 1),
        "se_cr1": round(se_hat, 1),
        "ci95": [round(float(res_u["ci_lo"][col_idx]), 1), round(float(res_u["ci_hi"][col_idx]), 1)],
        "p_cr1": round(float(res_u["pval"][col_idx]), 4),
        "p_wcb_rademacher": round(p_wcb, 4),
        "r2": round(float(res_u["r2"]), 4),
        "N": int(res_u["N"]),
        "G": int(res_u["G"]),
        "tost": tost,
    }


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


def main() -> None:
    out: dict[str, Any] = {}
    cfg = json.loads((DATA / "proposer_trader_clusters.json").read_text())
    lb = pl.read_parquet(DATA / "moov2_proposer_leaderboard.parquet")
    rec_all = pl.read_parquet(DATA / "reconciled_own_and_cf_positions.parquet")
    rec = rec_all.filter(pl.col("resolved"))
    d_aud = pl.read_parquet(DATA / "disputed_self_dealing_audit.parquet")
    disp_raw = pl.read_parquet(DATA / "moov2_all_disputes.parquet")
    ch1 = pl.read_parquet(DATA / "ch1_direct_proposer_traders.parquet").filter(pl.col("has_trades"))
    ch2c = pl.read_parquet(DATA / "ch2c_crypto_proxy_census.parquet").filter(pl.col("has_trades"))
    edges = pl.read_parquet(DATA / "entity_graph_edges.parquet")
    erc20 = pl.read_parquet(DATA / "ch2_proposer_erc20_edges.parquet")
    meta = json.loads((DATA / "moov2_census_meta.json").read_text())

    ch1_props = set(ch1["addr"].str.to_lowercase().to_list())
    ch2c_props = set(ch2c["proposer"].str.to_lowercase().to_list())
    t1_props = ch1_props | ch2c_props
    pt_props = {p.lower() for c in cfg["clusters"] for p in c["proposers"]}
    p2cl = {p.lower(): c["name"] for c in cfg["clusters"] for p in c["proposers"]}
    lb_map = {
        r["proposer"].lower(): (int(r["first_ts"]), int(r["n_props"]), float(r["gross_reward_usd"]), int(r["n_disputed"]))
        for r in lb.to_dicts()
    }
    cl_props_map = {c["name"]: sum(lb_map.get(p.lower(), (0, 0, 0.0, 0))[1] for p in c["proposers"]) for c in cfg["clusters"]}

    # =========================================================================
    # 1. PROTOCOL TIMELINE, 4,439 UNSETTLED, MULTI-ROUND DISPUTES & PAYOUT FORMULA
    # =========================================================================
    parts_dir = DATA / "moov2_parts"
    prop_dfs = [
        pl.read_parquet(f, columns=["qid", "ts", "block", "proposer", "price"])
        for f in sorted(parts_dir.glob("propose_*.parquet"))
    ]
    all_props = pl.concat(prop_dfs).with_columns(pl.col("proposer").str.to_lowercase())
    settle_dfs = [
        pl.read_parquet(f, columns=["qid", "ts", "block", "proposer", "disputer", "price", "payout"])
        for f in sorted(parts_dir.glob("settle_*.parquet"))
    ]
    all_settles = pl.concat(settle_dfs).with_columns(
        pl.col("proposer").str.to_lowercase(),
        pl.col("disputer").str.to_lowercase(),
    )

    min_ts = int(all_props["ts"].min())
    max_ts = int(all_props["ts"].max())
    min_blk = int(all_props["block"].min())
    max_blk = int(all_props["block"].max())
    dur_days = (max_ts - min_ts) / 86400.0
    avg_block_time = (max_ts - min_ts) / max(1, max_blk - min_blk)

    # Daily proposal & unique proposer counts Aug 1 - Sep 15, 2025
    early = all_props.filter(pl.col("ts") < int(dt.datetime(2025, 9, 16, tzinfo=dt.timezone.utc).timestamp()))
    early_daily = (
        early.with_columns(pl.from_epoch("ts", time_unit="s").dt.strftime("%Y-%m-%d").alias("day"))
        .group_by("day")
        .agg(n_props=pl.len(), n_proposers=pl.col("proposer").n_unique())
        .sort("day")
    )

    # Monthly proposal volume & unique proposers & pre/post Apr 28, 2026
    v2_ts = int(dt.datetime(2026, 4, 28, 0, 0, 0, tzinfo=dt.timezone.utc).timestamp())
    props_pre_v2 = all_props.filter(pl.col("ts") < v2_ts)
    props_post_v2 = all_props.filter(pl.col("ts") >= v2_ts)

    # Unsettled proposals reconciliation: 5,394,514 - 5,390,075 = 4,439
    p_cnt = all_props.group_by(["qid", "proposer"]).agg(n_p=pl.len(), max_ts=pl.col("ts").max(), min_ts=pl.col("ts").min())
    s_cnt = all_settles.group_by(["qid", "proposer"]).agg(n_s=pl.len())
    unsettled_pairs = p_cnt.join(s_cnt, on=["qid", "proposer"], how="left").fill_null(0).with_columns(
        (pl.col("n_p") - pl.col("n_s")).alias("diff")
    ).filter(pl.col("diff") > 0)
    head_ts = int(meta["head_ts"])
    unsettled_within_2h = int(unsettled_pairs.filter((head_ts - pl.col("max_ts")) <= 7200)["diff"].sum())
    unsettled_2h_to_24h = int(unsettled_pairs.filter(((head_ts - pl.col("max_ts")) > 7200) & ((head_ts - pl.col("max_ts")) <= 86400))["diff"].sum())
    unsettled_gt_24h = int(unsettled_pairs.filter((head_ts - pl.col("max_ts")) > 86400)["diff"].sum())
    # Check how many unsettled > 24h belong to multi-proposal qids or disputed qids
    disp_qids = set(disp_raw["qid"].to_list())
    unsettled_gt24_disp = int(unsettled_pairs.filter(((head_ts - pl.col("max_ts")) > 86400) & pl.col("qid").is_in(list(disp_qids)))["diff"].sum())

    # Multi-round structure on MOOV2: proposals per qid and disputes per qid
    qid_rounds = all_props.group_by("qid").agg(n_props=pl.len())
    qid_round_dist = qid_rounds.group_by("n_props").agg(n_qids=pl.len()).sort("n_props").to_dicts()
    disp_per_qid = disp_raw.group_by("qid").agg(n_disps=pl.len())
    disp_round_dist = disp_per_qid.group_by("n_disps").agg(n_qids=pl.len()).sort("n_disps").to_dicts()

    # Exact payout / bond tiers across all settled disputes (4,619)
    zero_addr = "0x" + "0" * 40
    s_disp = all_settles.filter(pl.col("disputer") != zero_addr).rename({"ts": "settle_ts", "price": "settle_price"}).sort("settle_ts")
    disp_sorted = disp_raw.with_columns(
        pl.col("proposer").str.to_lowercase(),
        pl.col("disputer").str.to_lowercase(),
    ).rename({"ts": "disp_ts", "price": "prop_price"}).sort("disp_ts")
    dj = disp_sorted.join_asof(
        s_disp.select(["qid", "proposer", "disputer", "settle_ts", "settle_price", "payout"]),
        left_on="disp_ts", right_on="settle_ts", by=["qid", "proposer", "disputer"], strategy="forward",
    ).with_columns(
        pl.when(pl.col("payout") == 625.0).then(500.0)
        .when(pl.col("payout") == 1000.0).then(750.0)
        .when(pl.col("payout") == 4000.0).then(2750.0)
        .when(pl.col("payout") == 400.0).then(350.0)
        .otherwise(500.0).alias("bond"),
        (pl.col("proposer") == pl.col("disputer")).alias("self_disp"),
        pl.when(pl.col("settle_ts").is_null()).then(pl.lit("UNSETTLED"))
        .when(pl.col("settle_price") < -1e10).then(pl.lit("TOO_EARLY"))
        .when((pl.col("settle_price") - pl.col("prop_price")).abs() < 1e-6).then(pl.lit("UPHELD"))
        .otherwise(pl.lit("OVERTURNED")).alias("kind"),
        (pl.col("disp_ts") >= v2_ts).alias("post_v2"),
    ).with_columns(
        pl.when(pl.col("kind").is_in(["OVERTURNED", "TOO_EARLY"]) & (~pl.col("self_disp"))).then(pl.col("bond"))
        .when(pl.col("self_disp")).then(2.0 * pl.col("bond") - pl.col("payout"))
        .otherwise(0.0).alias("slash_loss"),
        pl.when((pl.col("kind") == "UPHELD") & (~pl.col("self_disp"))).then(pl.col("payout") - pl.col("bond"))
        .otherwise(0.0).alias("upheld_bonus"),
    )
    # Assign dispute round number within each qid (1st dispute, 2nd dispute, 3rd+)
    dj = dj.sort(["qid", "disp_ts"]).with_columns(
        pl.col("disp_ts").rank("ordinal").over("qid").alias("disp_round")
    )
    # Final market settlement price per qid (last Settle event on that qid)
    qid_final_settle = (
        all_settles.sort("ts")
        .group_by("qid")
        .agg(
            final_settle_price=pl.col("price").last(),
            final_settle_ts=pl.col("ts").last(),
            n_settles_qid=pl.len(),
        )
    )
    dj = dj.join(qid_final_settle, on="qid", how="left").with_columns(
        (
            pl.col("final_settle_price").is_not_null()
            & ((pl.col("final_settle_price") - pl.col("prop_price")).abs() > 1e-6)
        ).alias("overturned_vs_final_market")
    )

    dispute_full_crosstab = (
        dj.group_by(["kind", "self_disp"])
        .agg(
            n=pl.len(),
            slash_usd=pl.col("slash_loss").sum(),
            bonus_usd=pl.col("upheld_bonus").sum(),
            n_round1=(pl.col("disp_round") == 1).sum(),
            n_round2plus=(pl.col("disp_round") >= 2).sum(),
            n_diff_from_final=pl.col("overturned_vs_final_market").sum(),
        )
        .sort(["kind", "self_disp"])
        .to_dicts()
    )
    payout_tier_dist = (
        dj.filter(pl.col("kind") != "UNSETTLED")
        .group_by(["payout", "post_v2"])
        .agg(n=pl.len())
        .sort(["post_v2", "payout"])
        .to_dicts()
    )
    # Check normal (undisputed) settle payout distribution pre/post Apr 28, 2026 to see reward per proposal
    undisp_settle_pre_post = (
        all_settles.filter(pl.col("disputer") == zero_addr)
        .with_columns((pl.col("ts") >= v2_ts).alias("post_v2"))
        .group_by("post_v2")
        .agg(
            n=pl.len(),
            med_payout=pl.col("payout").median(),
            mean_payout=pl.col("payout").mean(),
            total_payout=pl.col("payout").sum(),
        )
        .to_dicts()
    )

    out["protocol_timeline_and_dispute_mech"] = {
        "first_prop_ts": min_ts,
        "first_prop_utc": dt.datetime.fromtimestamp(min_ts, dt.timezone.utc).isoformat(),
        "last_prop_ts": max_ts,
        "last_prop_utc": dt.datetime.fromtimestamp(max_ts, dt.timezone.utc).isoformat(),
        "duration_days": round(dur_days, 1),
        "duration_months": round(dur_days / 30.4375, 2),
        "avg_block_time_s": round(avg_block_time, 3),
        "early_daily_aug_sep2025": early_daily.to_dicts(),
        "pre_v2_props": props_pre_v2.height,
        "post_v2_props": props_post_v2.height,
        "pre_v2_proposers": int(props_pre_v2["proposer"].n_unique()),
        "post_v2_proposers": int(props_post_v2["proposer"].n_unique()),
        "unsettled_total": int(all_props.height - all_settles.height),
        "unsettled_pair_diff_sum": int(unsettled_pairs["diff"].sum()),
        "unsettled_within_2h_of_head": unsettled_within_2h,
        "unsettled_2h_to_24h": unsettled_2h_to_24h,
        "unsettled_gt_24h": unsettled_gt_24h,
        "unsettled_gt_24h_on_disputed_qids": unsettled_gt24_disp,
        "qid_rounds_dist": qid_round_dist[:6],
        "disp_per_qid_dist": disp_round_dist,
        "dispute_full_crosstab": dispute_full_crosstab,
        "payout_tier_dist": payout_tier_dist,
        "undisputed_settle_pre_post_v2": undisp_settle_pre_post,
    }

    # =========================================================================
    # 2. ALL 9 NUMERICAL DISCREPANCIES RECONCILIATION
    # =========================================================================
    ind_clusters = [c for c in cfg["clusters"] if cl_props_map[c["name"]] >= 5000]
    ind_addr_details = [
        {
            "name": c["name"],
            "n_proposers": len(c["proposers"]),
            "n_traders": len(c["traders"]),
            "props": cl_props_map[c["name"]],
            "link_type": c["link_type"],
        }
        for c in sorted(ind_clusters, key=lambda x: -cl_props_map[x["name"]])
    ]
    # Where is iPrediction?
    ipred = [c for c in cfg["clusters"] if "ipred" in c["name"].lower() or len(c["proposers"]) >= 5]
    # Proposer-only sybil clusters?
    po_sybils = cfg.get("proposer_only_sybil_clusters", [])

    # GroyperFS per-address dispute breakdown
    gfs_addrs = [p.lower() for c in cfg["clusters"] if c["name"] == "GroyperFinancialServices" for p in c["proposers"]]
    gfs_breakdown = (
        dj.filter(pl.col("proposer").is_in(gfs_addrs))
        .group_by(["proposer", "kind", "self_disp"])
        .agg(n=pl.len())
        .sort(["proposer", "kind"])
        .to_dicts()
    )
    gfs_lb = lb.filter(pl.col("proposer").str.to_lowercase().is_in(gfs_addrs)).to_dicts()

    # Why 247 of 258 clusters have trades (which 11 have zero tape?)
    zero_tape_clusters = []
    for c in cfg["clusters"]:
        tot_rows = 0
        for w in c["traders"]:
            p = DATA / "tapes" / f"{w.lower()}.parquet"
            if p.exists():
                tot_rows += pl.read_parquet(p, columns=["ts"]).height
        if tot_rows == 0:
            zero_tape_clusters.append({"name": c["name"], "n_props": cl_props_map[c["name"]], "traders": c["traders"], "link_type": c["link_type"]})

    # Non-industrial post-proposal PnL check & [-60,-55] fill-level PnL check
    ind_names = {c["name"] for c in ind_clusters}
    non_ind_post = rec.filter((~pl.col("cluster").is_in(list(ind_names))) & pl.col("own_prop1") & (pl.col("dt_s") > 0))
    non_ind_post_top = (
        non_ind_post.group_by("cluster")
        .agg(n=pl.len(), vol=pl.col("buy_cost").sum(), pnl=pl.col("gross_pnl").sum())
        .sort("pnl")
        .head(5)
        .to_dicts()
    )

    # Top 10 entities overall vs linked-only
    ent_all_props = (
        lb.with_columns(
            pl.col("proposer").str.to_lowercase().replace_strict(p2cl, default=pl.col("proposer").str.to_lowercase()).alias("entity"),
            pl.col("proposer").str.to_lowercase().is_in(list(pt_props)).alias("is_pt"),
        )
        .group_by("entity")
        .agg(props=pl.col("n_props").sum(), is_pt=pl.col("is_pt").any(), n_addrs=pl.len(), rew=pl.col("gross_reward_usd").sum())
        .sort("props", descending=True)
    )
    tot_p_all = int(lb["n_props"].sum())
    top10_ent = [
        {**r, "share_pct": round(r["props"] / tot_p_all * 100, 2)}
        for r in ent_all_props.head(10).to_dicts()
    ]

    # Exact USD vs Share-count ratios from 291 wallets (from statistical_tests_summary.json)
    sts = json.loads((DATA / "statistical_tests_summary.json").read_text())
    t291 = sts["tape_291_clean"]
    usd_vs_shares = {
        "usd_all": t291["usd_all"],
        "shares_all": t291["shares_all"],
        "pct_usd_ge95": t291["pct_usd_ge95"],
        "pct_shares_ge95": round(t291["shares_ge95"] / t291["shares_all"] * 100, 1),
        "pct_usd_ge99": t291["pct_usd_ge99"],
        "pct_shares_ge99": round(t291["shares_ge99"] / t291["shares_all"] * 100, 1),
    }

    # Exact industrial net oracle / industrial OEV ratio
    ind_net_oracle = sts["oracle_net_economics"]["by_archetype"]["pt_ind"]["est_net_oracle_pnl_usd"]
    ind_oev_60 = sts["industrial_wider_windows_own_vs_cf"]["windows"][0]["own_pnl_usd"]
    ind_oev_15m_tot = sts["industrial_wider_windows_own_vs_cf"]["windows"][2]["total_pnl_usd"]
    all_linked_net_oracle = sts["oracle_net_economics"]["trading_proposers_300"]["est_net_oracle_pnl_usd"]
    eco_net = sts["oracle_net_economics"]["ecosystem_all_529"]

    out["discrepancies_reconciled"] = {
        "ind_32_clusters_total_proposer_addrs": sum(x["n_proposers"] for x in ind_addr_details),
        "ind_32_clusters_multi_addr": [x for x in ind_addr_details if x["n_proposers"] > 1],
        "large_multi_addr_clusters_all": [
            {"name": c["name"], "n_props": cl_props_map[c["name"]], "n_proposers": len(c["proposers"]), "n_traders": len(c["traders"])}
            for c in ipred
        ],
        "proposer_only_sybil_clusters_count": len(po_sybils),
        "proposer_only_sybil_top": sorted(po_sybils, key=lambda x: -len(x.get("proposers", [])))[:5],
        "groyperfs_lb": gfs_lb,
        "groyperfs_disputes": gfs_breakdown,
        "zero_tape_clusters_count": len(zero_tape_clusters),
        "zero_tape_clusters": zero_tape_clusters,
        "non_ind_post_own_pnl": round(float(non_ind_post["gross_pnl"].sum()), 2),
        "non_ind_post_own_top5_loss": non_ind_post_top,
        "top10_entities_overall": top10_ent,
        "usd_vs_shares_291": usd_vs_shares,
        "industrial_oracle_to_oev_ratio": {
            "ind_net_oracle_usd": ind_net_oracle,
            "ind_own_60s_usd": ind_oev_60,
            "ratio_ind_net_to_ind_60s": round(ind_net_oracle / ind_oev_60, 1),
            "ind_15m_own_plus_other_usd": ind_oev_15m_tot,
            "ratio_ind_net_to_ind_15m_tot": round(ind_net_oracle / ind_oev_15m_tot, 1),
            "all_linked_net_oracle_usd": all_linked_net_oracle,
            "eco_net_check": {
                "gross": eco_net["gross_rew_usd"],
                "slash": eco_net["slash_loss_usd"],
                "bonus": eco_net["upheld_bonus_usd"],
                "gas": eco_net["est_pga_gas_usd"],
                "net": eco_net["est_net_oracle_pnl_usd"],
            },
        },
    }

    # =========================================================================
    # 3. LINKAGE TIER-1 vs TIER-2 vs EXCL-#1 + CHANNEL-3 PRECISION/RECALL
    # =========================================================================
    top1_p = "0xd9aa1a620f692eedee28f267c9d448cf86f3b5d3"
    t1_sub = lb.filter(pl.col("proposer").str.to_lowercase().is_in(list(t1_props)))
    t2_only_props = pt_props - t1_props
    t2_sub = lb.filter(pl.col("proposer").str.to_lowercase().is_in(list(t2_only_props)))
    pt_no_top1 = lb.filter(pl.col("proposer").str.to_lowercase().is_in(list(pt_props - {top1_p})))
    pt_no_gfs = lb.filter(pl.col("proposer").str.to_lowercase().is_in(list(pt_props - set(gfs_addrs))))

    # Channel 3 (ERC-20 funding graph) precision & recall evaluated against Tier-1 cryptographic pairs!
    # Ground truth positive pairs: (proposer, proxy) where proposer != proxy from ch2c_crypto_proxy_census
    gt_pairs = set()
    gt_proposers_with_diff_proxy = set()
    for r in ch2c.to_dicts():
        p_a = r["proposer"].lower()
        prx = r["proxy"].lower()
        if p_a != prx:
            gt_pairs.add((p_a, prx))
            gt_proposers_with_diff_proxy.add(p_a)

    # Check ERC-20 edges involving our proposers
    erc_norm = erc20.with_columns(
        pl.col("from").str.to_lowercase().alias("src"),
        pl.col("to").str.to_lowercase().alias("dst"),
    )
    # Aggregate directed & undirected USD between pairs
    erc_pair = (
        erc_norm.with_columns(
            pl.min_horizontal("src", "dst").alias("a"),
            pl.max_horizontal("src", "dst").alias("b"),
        )
        .group_by(["a", "b"])
        .agg(usd=pl.col("usd").sum(), n_tx=pl.len())
    )
    # Count counterparty fan-in (unique MOOV2 proposers touching each non-proposer address)
    all_moov2_set = set(lb["proposer"].str.to_lowercase().to_list())
    # Map non-proposer addr -> set of proposers
    cp_props: dict[str, set[str]] = defaultdict(set)
    cp_usd: dict[tuple[str, str], float] = defaultdict(float)
    for r in erc_pair.to_dicts():
        a, b, u = r["a"], r["b"], float(r["usd"])
        a_is_p = a in all_moov2_set
        b_is_p = b in all_moov2_set
        if a_is_p and not b_is_p:
            cp_props[b].add(a)
            cp_usd[(a, b)] += u
        elif b_is_p and not a_is_p:
            cp_props[a].add(b)
            cp_usd[(b, a)] += u

    # Check which Tier-1 proposers appear in erc_norm at all (scope of 2M-block scan)
    erc_proposers_scanned = (set(erc_norm["src"].to_list()) | set(erc_norm["dst"].to_list())) & all_moov2_set
    gt_in_scan = {(p, w) for (p, w) in gt_pairs if p in erc_proposers_scanned}
    gt_props_in_scan = {p for (p, _) in gt_in_scan}
    gt_p2w: dict[str, set[str]] = defaultdict(set)
    for p, w in gt_pairs:
        gt_p2w[p].add(w)

    # Evaluate direct 1-hop ERC-20 edges (p, cp) for Tier-1 proposers in scan across (min_usd, max_fanin) grid
    ch3_grid = []
    # Known trading wallets set (from ch1, ch2c, tapes)
    known_traders = {w.lower() for c in cfg["clusters"] for w in c["traders"]}
    for min_u in [1_000, 5_000, 10_000, 25_000, 50_000]:
        for max_fi in [5, 10, 15, 25]:
            # Among gt_props_in_scan, which (p, cp) edges pass filter AND cp is a known trader?
            pred_pairs_on_gt = {
                (p, cp)
                for (p, cp), u in cp_usd.items()
                if p in gt_props_in_scan and u >= min_u and len(cp_props[cp]) <= max_fi and cp in known_traders
            }
            tp = len(pred_pairs_on_gt & gt_in_scan)
            fp = len(pred_pairs_on_gt - gt_in_scan)
            fn = len(gt_in_scan - pred_pairs_on_gt)
            prec = tp / max(1, tp + fp)
            rec_v = tp / max(1, tp + fn)
            # Also count total Tier-2 proposals captured on ALL proposers at this threshold
            t2_cap = {
                p for (p, cp), u in cp_usd.items()
                if p not in t1_props and u >= min_u and len(cp_props[cp]) <= max_fi and cp in known_traders
            }
            t2_cap_props = int(lb.filter(pl.col("proposer").str.to_lowercase().is_in(list(t2_cap)))["n_props"].sum())
            ch3_grid.append({
                "min_usd": min_u, "max_fanin": max_fi,
                "gt_tp": tp, "gt_fp": fp, "gt_fn": fn,
                "precision_pct": round(prec * 100, 1),
                "recall_pct": round(rec_v * 100, 1),
                "t2_direct_addrs": len(t2_cap),
                "t2_direct_props_pct": round(t2_cap_props / tot_p_all * 100, 1),
            })

    # Proxy type breakdown in ch2c (Safe vs Magic)
    proxy_types = ch2c.group_by("proxy_type").agg(n=pl.len(), props=pl.col("n_props").sum()).to_dicts()
    # Edge type breakdown in entity_graph_edges
    edge_types = edges.group_by("edge_type").agg(n=pl.len(), total_usd=pl.col("usd").sum()).to_dicts()

    out["linkage_validation"] = {
        "tier1_addrs": t1_sub.height,
        "tier1_addrs_pct": round(t1_sub.height / lb.height * 100, 1),
        "tier1_props": int(t1_sub["n_props"].sum()),
        "tier1_props_pct": round(float(t1_sub["n_props"].sum()) / tot_p_all * 100, 1),
        "tier2_added_addrs": t2_sub.height,
        "tier2_added_props": int(t2_sub["n_props"].sum()),
        "tier2_added_props_pct": round(float(t2_sub["n_props"].sum()) / tot_p_all * 100, 1),
        "tier12_excl_top1_addrs": pt_no_top1.height,
        "tier12_excl_top1_props": int(pt_no_top1["n_props"].sum()),
        "tier12_excl_top1_props_pct": round(float(pt_no_top1["n_props"].sum()) / tot_p_all * 100, 1),
        "tier12_excl_gfs_props_pct": round(float(pt_no_gfs["n_props"].sum()) / tot_p_all * 100, 1),
        "ch2c_proxy_types": proxy_types,
        "entity_graph_edge_types": edge_types,
        "ch3_ground_truth_pairs_total": len(gt_pairs),
        "ch3_ground_truth_pairs_in_2M_scan": len(gt_in_scan),
        "ch3_threshold_grid": ch3_grid,
    }

    # =========================================================================
    # 4. DIRECT WITHIN-PROPOSER FE TEST OF RQ4 ON FULL MOOV2 CENSUS!
    # =========================================================================
    # Build proposal-level dataset for ALL 3,254,484 proposals submitted by the 300 linked proposers!
    # Link each proposal (qid, proposer) to:
    #   (a) is_disputed (exact match to disp_raw on qid + proposer)
    #   (b) is_overturned (exact match to dj where kind == 'OVERTURNED')
    #   (c) is_overturned_final (exact match to dj where overturned_vs_final_market == True)
    #   (d) held_pos_any: did the proposer's linked cluster hold ANY CLOB position on that qid?
    #   (e) held_pos_pre: did the proposer's linked cluster enter a CLOB position BEFORE t_prop (dt_s <= 0)?
    linked_props_df = all_props.filter(pl.col("proposer").is_in(list(pt_props))).with_columns(
        pl.col("proposer").replace_strict(p2cl).alias("cluster"),
        pl.from_epoch("ts", time_unit="s").dt.strftime("%Y-%m").alias("ym"),
        (pl.col("ts") >= v2_ts).alias("post_v2"),
    )
    # Exact dispute flags at (qid, proposer) level
    disp_flags = (
        dj.group_by(["qid", "proposer"])
        .agg(
            is_disp=pl.lit(1),
            is_ov=(pl.col("kind") == "OVERTURNED").any().cast(pl.Int8),
            is_ov_third=((pl.col("kind") == "OVERTURNED") & (~pl.col("self_disp"))).any().cast(pl.Int8),
            is_ov_final=pl.col("overturned_vs_final_market").any().cast(pl.Int8),
            is_te=(pl.col("kind") == "TOO_EARLY").any().cast(pl.Int8),
        )
    )
    # Exact trading-position flags at (qid, cluster) level from rec_all (ALL positions, resolved or not)
    # Note: distinguish qid-exact vs title-fallback matches too!
    pos_flags_all = (
        rec_all.filter(pl.col("own_prop1"))
        .group_by(["qid", "cluster"])
        .agg(
            held_any=pl.lit(1),
            held_pre=(pl.col("dt_s") <= 0).any().cast(pl.Int8),
            held_qid_exact=(pl.col("match_kind") == "qid").any().cast(pl.Int8),
            held_pre_qid_exact=((pl.col("dt_s") <= 0) & (pl.col("match_kind") == "qid")).any().cast(pl.Int8),
            pos_cost=pl.col("buy_cost").sum(),
            mkt_vol=pl.col("vol").first(),
            mkt_seg=pl.col("segment").first(),
        )
    )
    lp = (
        linked_props_df
        .join(disp_flags, on=["qid", "proposer"], how="left")
        .join(pos_flags_all, on=["qid", "cluster"], how="left")
        .with_columns(
            pl.col("is_disp").fill_null(0).cast(pl.Float64),
            pl.col("is_ov").fill_null(0).cast(pl.Float64),
            pl.col("is_ov_third").fill_null(0).cast(pl.Float64),
            pl.col("is_ov_final").fill_null(0).cast(pl.Float64),
            pl.col("held_any").fill_null(0).cast(pl.Float64),
            pl.col("held_pre").fill_null(0).cast(pl.Float64),
            pl.col("held_qid_exact").fill_null(0).cast(pl.Float64),
            pl.col("held_pre_qid_exact").fill_null(0).cast(pl.Float64),
            pl.col("cluster").replace_strict(cl_props_map, default=0).alias("cl_props"),
        )
        .with_columns((pl.col("cl_props") < 5000).alias("is_whale_cl"))
    )

    # Also enrich with Gamma category/volume from gamma_enriched_targets.parquet where available!
    gamma_t = pl.read_parquet(DATA / "gamma_enriched_targets.parquet")
    print("gamma_enriched_targets schema:", gamma_t.schema, "rows:", gamma_t.height)
    # Build category lookup by qid if qid in gamma_t
    if "qid" in gamma_t.columns:
        g_cols = [c for c in ["qid", "segment", "category", "vol", "volume"] if c in gamma_t.columns]
        g_sub = gamma_t.select(g_cols).unique("qid")
        lp_g = lp.join(g_sub, on="qid", how="left")
    else:
        lp_g = lp

    # Raw 2x2 rates: Held Position vs No Position across all 3.25M linked proposals (and by archetype!)
    rq4_raw = {}
    for lbl, sub in [
        ("all_linked_3.25M", lp),
        ("industrial_ge5k", lp.filter(~pl.col("is_whale_cl"))),
        ("directional_lt5k", lp.filter(pl.col("is_whale_cl"))),
        ("excl_groyperfs", lp.filter(pl.col("cluster") != "GroyperFinancialServices")),
    ]:
        h1 = sub.filter(pl.col("held_any") == 1)
        h0 = sub.filter(pl.col("held_any") == 0)
        hp1 = sub.filter(pl.col("held_pre") == 1)
        hp0 = sub.filter(pl.col("held_pre") == 0)
        rq4_raw[lbl] = {
            "n_total": sub.height,
            "held_any_n": h1.height,
            "held_any_disp_pct": round(float(h1["is_disp"].mean() * 100), 4) if h1.height else 0.0,
            "held_any_ov_pct": round(float(h1["is_ov"].mean() * 100), 4) if h1.height else 0.0,
            "no_pos_n": h0.height,
            "no_pos_disp_pct": round(float(h0["is_disp"].mean() * 100), 4) if h0.height else 0.0,
            "no_pos_ov_pct": round(float(h0["is_ov"].mean() * 100), 4) if h0.height else 0.0,
            "ratio_disp_any": round(float(h1["is_disp"].mean() / max(1e-9, h0["is_disp"].mean())), 2) if h1.height else 0.0,
            "held_pre_n": hp1.height,
            "held_pre_disp_pct": round(float(hp1["is_disp"].mean() * 100), 4) if hp1.height else 0.0,
            "held_pre_ov_pct": round(float(hp1["is_ov"].mean() * 100), 4) if hp1.height else 0.0,
            "no_pre_disp_pct": round(float(hp0["is_disp"].mean() * 100), 4) if hp0.height else 0.0,
            "ratio_disp_pre": round(float(hp1["is_disp"].mean() / max(1e-9, hp0["is_disp"].mean())), 2) if hp1.height else 0.0,
        }

    # Exact Within-Proposer + Month FE LPM on ALL 3.25M proposals!
    # Because N=3.25M and we only have 1 binary regressor x + (proposer x month) or proposer + month FE,
    # we can do EXACT Frisch-Waugh-Lovell using sufficient statistics by (proposer, ym) cell (only ~3k cells)!
    def exact_fe_lpm_cells(df_in: pl.DataFrame, y_col: str, x_col: str, fe_cols: list[str], cl_col: str = "cluster") -> dict[str, Any]:
        # Aggregate to sufficient statistics by (cl_col, *fe_cols, x_col) — 100% algebraically identical to microdata LPM!
        grp_cols = list(dict.fromkeys([cl_col, *fe_cols, x_col]))
        agg = df_in.group_by(grp_cols).agg(
            n=pl.len(),
            sy=pl.col(y_col).sum(),
        )
        # Demean y and x within FE cells (when fe_cols is single interaction cell or additive FE via WLS on cells)
        # For additive FE (proposer + ym), run WLS on cell means weighted by n!
        # Wait: exact microdata WLS residuals need within-cell variance too for SE, OR compute cluster scores directly!
        # Let's do exact cell-level WLS for beta (100% identical to microdata OLS!) AND exact microdata CR1 SE!
        y_cell = (agg["sy"] / agg["n"]).to_numpy() * 100.0  # percentage points
        x_cell = agg[x_col].to_numpy()
        w_cell = agg["n"].to_numpy().astype(float)
        X_cell = build_fe_matrix(agg, fe_cols, [x_cell])
        sw = np.sqrt(w_cell)
        beta, *_ = np.linalg.lstsq(X_cell * sw[:, None], y_cell * sw, rcond=None)
        yhat_cell = X_cell @ beta
        # Exact cluster score sum: sum_{i in g} (y_i - yhat_i) * X_i = sum_{c in g} (sy_c*100 - n_c*yhat_c) * X_c!
        # Because X_i is CONSTANT inside every (cl_col, *fe_cols, x_col) cell!
        # That is 100% ALGEBRAICALLY IDENTICAL to running OLS + CR1 on all 3,254,484 rows!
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

    rq4_fe = {
        "disp_on_held_pre_proposer_ym_fe": exact_fe_lpm_cells(lp, "is_disp", "held_pre", ["proposer", "ym"]),
        "ov_on_held_pre_proposer_ym_fe": exact_fe_lpm_cells(lp, "is_ov", "held_pre", ["proposer", "ym"]),
        "ov_final_on_held_pre_proposer_ym_fe": exact_fe_lpm_cells(lp, "is_ov_final", "held_pre", ["proposer", "ym"]),
        "disp_on_held_pre_qid_exact_fe": exact_fe_lpm_cells(lp, "is_disp", "held_pre_qid_exact", ["proposer", "ym"]),
        "disp_on_held_any_proposer_ym_fe": exact_fe_lpm_cells(lp, "is_disp", "held_any", ["proposer", "ym"]),
        "disp_on_held_pre_industrial_only": exact_fe_lpm_cells(lp.filter(~pl.col("is_whale_cl")), "is_disp", "held_pre", ["proposer", "ym"]),
        "disp_on_held_pre_directional_only": exact_fe_lpm_cells(lp.filter(pl.col("is_whale_cl")), "is_disp", "held_pre", ["proposer", "ym"]),
        "ov_on_held_pre_industrial_only": exact_fe_lpm_cells(lp.filter(~pl.col("is_whale_cl")), "is_ov", "held_pre", ["proposer", "ym"]),
        "ov_on_held_pre_directional_only": exact_fe_lpm_cells(lp.filter(pl.col("is_whale_cl")), "is_ov", "held_pre", ["proposer", "ym"]),
    }

    # Also test WITH Gamma category FE on Gamma-matched proposals (if gamma_t has category/segment)
    if "qid" in gamma_t.columns and ("segment" in lp_g.columns or "category" in lp_g.columns):
        cat_col = "segment" if "segment" in lp_g.columns else "category"
        lp_cat = lp_g.filter(pl.col(cat_col).is_not_null())
        if lp_cat.height > 1000:
            rq4_fe["disp_on_held_pre_proposer_ym_cat_fe"] = exact_fe_lpm_cells(lp_cat, "is_disp", "held_pre", ["proposer", "ym", cat_col])
            rq4_fe["ov_on_held_pre_proposer_ym_cat_fe"] = exact_fe_lpm_cells(lp_cat, "is_ov", "held_pre", ["proposer", "ym", cat_col])

    # Self-serving (41) vs Self-harming (63) rates PER 1,000 OWN-PROPOSAL POSITIONS by archetype!
    sa = sts["disputes"]["strict_inventory_audit"]
    own_pos_ind = rec_all.filter(pl.col("own_prop1") & pl.col("cluster").is_in(list(ind_names))).height
    own_pos_wh = rec_all.filter(pl.col("own_prop1") & (~pl.col("cluster").is_in(list(ind_names)))).height
    own_pre_ind = rec_all.filter(pl.col("own_prop1") & (pl.col("dt_s") <= 0) & pl.col("cluster").is_in(list(ind_names))).height
    own_pre_wh = rec_all.filter(pl.col("own_prop1") & (pl.col("dt_s") <= 0) & (~pl.col("cluster").is_in(list(ind_names)))).height
    err_per_1k = {
        "own_pos_ind": own_pos_ind,
        "own_pos_dir": own_pos_wh,
        "own_pre_ind": own_pre_ind,
        "own_pre_dir": own_pre_wh,
        "ss_ind_per_1k_pos": round(sa["true_self_serving"]["n_ind"] / max(1, own_pos_ind) * 1000, 3),
        "ss_dir_per_1k_pos": round(sa["true_self_serving"]["n_whale"] / max(1, own_pos_wh) * 1000, 3),
        "sh_ind_per_1k_pos": round(sa["held_winning_mistake"]["n_ind"] / max(1, own_pos_ind) * 1000, 3),
        "sh_dir_per_1k_pos": round(sa["held_winning_mistake"]["n_whale"] / max(1, own_pos_wh) * 1000, 3),
        "ss_ind_per_1k_pre": round(sa["true_self_serving"]["n_ind"] / max(1, own_pre_ind) * 1000, 3),
        "ss_dir_per_1k_pre": round(sa["true_self_serving"]["n_whale"] / max(1, own_pre_wh) * 1000, 3),
        "sh_ind_per_1k_pre": round(sa["held_winning_mistake"]["n_ind"] / max(1, own_pre_ind) * 1000, 3),
        "sh_dir_per_1k_pre": round(sa["held_winning_mistake"]["n_whale"] / max(1, own_pre_wh) * 1000, 3),
    }

    # Check how many of the 41 self-serving cases were overturned vs FINAL market payout (not just Round-1!)
    ss_qids = [x["qid"] for x in sa["true_self_serving"]["top8"]]
    # Re-check ALL 104 (41+63) against qid_final_settle
    # Load all unique overturned own-proposal markets and compare settled_price vs final_settle_price
    ov_own = d_aud.filter(pl.col("is_trading_proposer") & pl.col("overturned") & (pl.col("trader_buy_cost") > 0)).unique(subset=["cluster", "qid"], keep="first")
    ov_own_fin = ov_own.join(qid_final_settle, on="qid", how="left").with_columns(
        ((pl.col("final_settle_price") - pl.col("price")).abs() > 1e-6).alias("diff_vs_final"),
        ((pl.col("final_settle_price") - pl.col("settled_price")).abs() < 1e-6).alias("round_matches_final"),
    )
    out["rq4_direct_within_proposer"] = {
        "raw_rates": rq4_raw,
        "within_proposer_fe": rq4_fe,
        "err_rates_per_1k_positions": err_per_1k,
        "overturned_own_vs_final_settle": {
            "n_total": ov_own_fin.height,
            "n_diff_vs_final": int(ov_own_fin["diff_vs_final"].sum()),
            "n_round_matches_final": int(ov_own_fin["round_matches_final"].sum()),
        },
    }

    # Archetype threshold sensitivity (1k, 2k, 5k, 10k, and continuous log(props))
    ov_p_map = dj.group_by("proposer").agg(n_d=pl.len(), n_ov=(pl.col("kind") == "OVERTURNED").sum())
    lb_ent = (
        lb.with_columns(pl.col("proposer").str.to_lowercase().alias("p"))
        .join(ov_p_map.rename({"proposer": "p"}), on="p", how="left").fill_null(0)
        .with_columns(
            pl.col("p").is_in(list(pt_props)).alias("is_pt"),
            pl.col("p").replace_strict(p2cl, default=pl.col("p")).alias("entity"),
        )
        .group_by("entity")
        .agg(is_pt=pl.col("is_pt").any(), props=pl.col("n_props").sum(), disp=pl.col("n_d").sum(), ov=pl.col("n_ov").sum())
    )
    arch_thresh_sens = []
    for thr in [1000, 2000, 5000, 10000]:
        pt_hi = lb_ent.filter(pl.col("is_pt") & (pl.col("props") >= thr))
        pt_lo = lb_ent.filter(pl.col("is_pt") & (pl.col("props") < thr))
        r_hi = float(pt_hi["disp"].sum() / max(1, pt_hi["props"].sum()) * 100)
        r_lo = float(pt_lo["disp"].sum() / max(1, pt_lo["props"].sum()) * 100)
        arch_thresh_sens.append({
            "threshold": thr,
            "n_hi": pt_hi.height, "rate_hi_pct": round(r_hi, 4),
            "n_lo": pt_lo.height, "rate_lo_pct": round(r_lo, 4),
            "ratio_lo_to_hi": round(r_lo / max(1e-9, r_hi), 1),
        })
    # Continuous log(props) regression on entity dispute rate among linked entities (weighted by props & unweighted)
    pt_ent = lb_ent.filter(pl.col("is_pt")).with_columns(
        (pl.col("disp") / pl.col("props") * 100.0).alias("rate_pct"),
        pl.col("props").cast(pl.Float64).log().alias("log_props"),
    )
    rho_sp, p_sp = stats.spearmanr(pt_ent["log_props"].to_numpy(), pt_ent["rate_pct"].to_numpy())
    out["archetype_threshold_sensitivity"] = {
        "thresholds": arch_thresh_sens,
        "spearman_log_props_vs_disp_rate_linked": {"rho": round(float(rho_sp), 4), "p": round(float(p_sp), 4), "n_entities": pt_ent.height},
    }

    # =========================================================================
    # 5. ECONOMETRIC OVERHAUL: TABLE 4 (WCB, TOST, LOCO, R2, N, G_eff),
    #    TABLE 3 ROI GAP EXPLANATION, PRE/POST V2 SPLIT, TRADER-FIRST CI, PGA BCa CI
    # =========================================================================
    def _prep(sub: pl.DataFrame) -> pl.DataFrame:
        return sub.filter(pl.col("buy_cost") > 0).with_columns(
            (pl.col("gross_pnl") / pl.col("buy_cost") * 1e4).alias("roi_bps"),
            pl.col("own_prop1").cast(pl.Float64).alias("own"),
            (pl.col("dt_s") <= 0).cast(pl.Float64).alias("pre"),
            (pl.col("prop1_ts") >= v2_ts).alias("post_v2"),
            pl.from_epoch("prop1_ts", time_unit="s").dt.strftime("%Y-%m").alias("ym"),
            pl.when(pl.col("vol") <= 0).then(pl.lit("v0"))
            .when(pl.col("vol") < 500).then(pl.lit("v1"))
            .when(pl.col("vol") < 5000).then(pl.lit("v2"))
            .when(pl.col("vol") < 50000).then(pl.lit("v3"))
            .when(pl.col("vol") < 500000).then(pl.lit("v4"))
            .otherwise(pl.lit("v5")).alias("vol_bin"),
            ((1.0 - pl.col("avg_buy_p")) * 1e4).alias("entry_disc_bps"),
            (~pl.col("won")).cast(pl.Float64).alias("lost"),
        )

    did300 = _prep(rec.filter(pl.col("dt_s").abs() <= 300))
    # Count clusters active on BOTH own and other sides inside |dt|<=300s
    cl_sides = did300.group_by("cluster").agg(
        n_own=pl.col("own_prop1").sum(),
        n_oth=(~pl.col("own_prop1")).sum(),
    )
    g_both_300 = int(cl_sides.filter((pl.col("n_own") > 0) & (pl.col("n_oth") > 0)).height)
    g_both_300_ge5 = int(cl_sides.filter((pl.col("n_own") >= 5) & (pl.col("n_oth") >= 5)).height)

    def _run_spec(df_s: pl.DataFrame, fe_cols: list[str], weight_mode: str = "vw", col_idx: int = 1, extra_2x2: bool = False) -> dict[str, Any]:
        y = df_s["roi_bps"].to_numpy()
        w = df_s["buy_cost"].to_numpy() if weight_mode == "vw" else (
            np.minimum(df_s["buy_cost"].to_numpy(), float(np.percentile(df_s["buy_cost"].to_numpy(), 99.0)))
            if weight_mode == "p99" else np.ones(df_s.height)
        )
        own = df_s["own"].to_numpy()
        cl = df_s["cluster"].to_numpy()
        if extra_2x2:
            pre = df_s["pre"].to_numpy()
            X = build_fe_matrix(df_s, fe_cols, [own, pre, own * pre])
            return wild_cluster_bootstrap_t(y, X, w, cl, col_idx=3)
        X = build_fe_matrix(df_s, fe_cols, [own])
        return wild_cluster_bootstrap_t(y, X, w, cl, col_idx=col_idx)

    t4_specs = {
        "g_both_sides_300s": g_both_300,
        "g_both_sides_300s_ge5": g_both_300_ge5,
        "pooled_300s": _run_spec(did300, []),
        "cluster_fe_300s": _run_spec(did300, ["cluster"]),
        "full_fe_300s": _run_spec(did300, ["cluster", "vol_bin", "segment", "ym"]),
        "did_2x2_300s": _run_spec(did300, ["cluster", "vol_bin", "segment", "ym"], extra_2x2=True),
        "qid_only_full_fe_300s": _run_spec(did300.filter(pl.col("match_kind") == "qid"), ["cluster", "vol_bin", "segment", "ym"]),
        "tier1_only_full_fe_300s": _run_spec(
            did300.filter(pl.col("cluster").is_in([c["name"] for c in cfg["clusters"] if any(p.lower() in t1_props for p in c["proposers"])])),
            ["cluster", "vol_bin", "segment", "ym"],
        ),
        "unweighted_full_fe_300s": _run_spec(did300, ["cluster", "vol_bin", "segment", "ym"], weight_mode="unw"),
        "capped_p99_full_fe_300s": _run_spec(did300, ["cluster", "vol_bin", "segment", "ym"], weight_mode="p99"),
        "pre60_full_fe": _run_spec(_prep(rec.filter((pl.col("dt_s") >= -60) & (pl.col("dt_s") <= 0))), ["cluster", "vol_bin", "segment", "ym"]),
        "pre5m_full_fe": _run_spec(_prep(rec.filter((pl.col("dt_s") >= -300) & (pl.col("dt_s") <= 0))), ["cluster", "vol_bin", "segment", "ym"]),
        "pre15m_full_fe": _run_spec(_prep(rec.filter((pl.col("dt_s") >= -900) & (pl.col("dt_s") <= 0))), ["cluster", "vol_bin", "segment", "ym"]),
        "pre1h_full_fe": _run_spec(_prep(rec.filter((pl.col("dt_s") >= -3600) & (pl.col("dt_s") <= 0))), ["cluster", "vol_bin", "segment", "ym"]),
        "all_pre_full_fe": _run_spec(_prep(rec.filter(pl.col("dt_s") <= 0)), ["cluster", "vol_bin", "segment", "ym"]),
        "pre15m_ind_full_fe": _run_spec(
            _prep(rec.filter((pl.col("dt_s") >= -900) & (pl.col("dt_s") <= 0) & pl.col("cluster").is_in(list(ind_names)))),
            ["cluster", "vol_bin", "segment", "ym"],
        ),
        "pre1h_ind_full_fe": _run_spec(
            _prep(rec.filter((pl.col("dt_s") >= -3600) & (pl.col("dt_s") <= 0) & pl.col("cluster").is_in(list(ind_names)))),
            ["cluster", "vol_bin", "segment", "ym"],
        ),
    }

    # Leave-One-Cluster-Out (LOCO) for Full-FE |dt|<=300s across the top 15 active clusters
    top_active_cls = (
        did300.group_by("cluster").agg(v=pl.col("buy_cost").sum()).sort("v", descending=True).head(15)["cluster"].to_list()
    )
    loco_betas = []
    for drop_c in top_active_cls:
        sub_l = did300.filter(pl.col("cluster") != drop_c)
        X_l = build_fe_matrix(sub_l, ["cluster", "vol_bin", "segment", "ym"], [sub_l["own"].to_numpy()])
        r_l = wls_cr1_full(sub_l["roi_bps"].to_numpy(), X_l, sub_l["buy_cost"].to_numpy(), sub_l["cluster"].to_numpy())
        loco_betas.append({"dropped": drop_c, "coef_bps": round(float(r_l["beta"][1]), 1), "p": round(float(r_l["pval"][1]), 4)})

    # ROI Decomposition in |dt|<=300s and [-60s,0] into Entry Price Discount vs Loss Probability!
    roi_decomp = {}
    for wlbl, df_d in [
        ("abs_300s", did300),
        ("pre_60s", _prep(rec.filter((pl.col("dt_s") >= -60) & (pl.col("dt_s") <= 0)))),
        ("pre_15m", _prep(rec.filter((pl.col("dt_s") >= -900) & (pl.col("dt_s") <= 0)))),
    ]:
        X_d = build_fe_matrix(df_d, ["cluster", "vol_bin", "segment", "ym"], [df_d["own"].to_numpy()])
        w_d = df_d["buy_cost"].to_numpy()
        cl_d = df_d["cluster"].to_numpy()
        r_disc = wls_cr1_full(df_d["entry_disc_bps"].to_numpy(), X_d, w_d, cl_d)
        r_loss = wls_cr1_full(df_d["lost"].to_numpy() * 100.0, X_d, w_d, cl_d)
        own_s = df_d.filter(pl.col("own_prop1"))
        oth_s = df_d.filter(~pl.col("own_prop1"))
        roi_decomp[wlbl] = {
            "raw_own_entry_disc_bps": round(float((own_s["entry_disc_bps"] * own_s["buy_cost"]).sum() / own_s["buy_cost"].sum()), 1),
            "raw_oth_entry_disc_bps": round(float((oth_s["entry_disc_bps"] * oth_s["buy_cost"]).sum() / oth_s["buy_cost"].sum()), 1),
            "raw_own_loss_pct": round(float((own_s["lost"] * own_s["buy_cost"]).sum() / own_s["buy_cost"].sum() * 100), 3),
            "raw_oth_loss_pct": round(float((oth_s["lost"] * oth_s["buy_cost"]).sum() / oth_s["buy_cost"].sum() * 100), 3),
            "fe_entry_disc_bps": {"coef": round(float(r_disc["beta"][1]), 1), "se": round(float(r_disc["se"][1]), 1), "p": round(float(r_disc["pval"][1]), 4)},
            "fe_loss_prob_pp": {"coef": round(float(r_loss["beta"][1]), 3), "se": round(float(r_loss["se"][1]), 3), "p": round(float(r_loss["pval"][1]), 4)},
        }

    # Pre vs Post April 28, 2026 (CLOB V2 / pUSD migration) regime split!
    v2_split = {}
    for regime, cond in [("pre_v2_lt_2026_04_28", ~pl.col("post_v2")), ("post_v2_ge_2026_04_28", pl.col("post_v2"))]:
        p_reg = all_props.with_columns((pl.col("ts") >= v2_ts).alias("post_v2")).filter(cond)
        d_reg = dj.filter(cond)
        rec_reg = _prep(rec).filter(cond)
        d300_reg = did300.filter(cond)
        fe_reg = _run_spec(d300_reg, ["cluster", "vol_bin", "segment", "ym"]) if d300_reg.height > 100 else {}
        p_t1 = p_reg.filter(pl.col("proposer").is_in(list(t1_props))).height
        p_t12 = p_reg.filter(pl.col("proposer").is_in(list(pt_props))).height
        own60 = rec_reg.filter(pl.col("own_prop1") & (pl.col("dt_s") >= -60) & (pl.col("dt_s") <= 0))
        own15m = rec_reg.filter(pl.col("own_prop1") & (pl.col("dt_s") >= -900) & (pl.col("dt_s") <= 0))
        all15m = rec_reg.filter((pl.col("dt_s") >= -900) & (pl.col("dt_s") <= 0))
        v2_split[regime] = {
            "n_props": p_reg.height,
            "tier1_props_pct": round(p_t1 / max(1, p_reg.height) * 100, 1),
            "tier12_props_pct": round(p_t12 / max(1, p_reg.height) * 100, 1),
            "n_disputes": d_reg.height,
            "dispute_rate_pct": round(d_reg.height / max(1, p_reg.height) * 100, 4),
            "own_pre60_n": own60.height,
            "own_pre60_pnl_usd": round(float(own60["gross_pnl"].sum()), 2),
            "own_pre15m_pnl_usd": round(float(own15m["gross_pnl"].sum()), 2),
            "all_pre15m_pnl_usd": round(float(all15m["gross_pnl"].sum()), 2),
            "full_fe_300s": fe_reg,
        }

    # Within-market shared markets inside [-60s, 0] too (for benchmark)
    pre60_all = _prep(rec.filter((pl.col("dt_s") >= -60) & (pl.col("dt_s") <= 0)))
    shared60 = sorted(
        pre60_all.group_by("cid")
        .agg(has_own=pl.col("own_prop1").any(), has_oth=(~pl.col("own_prop1")).any())
        .filter(pl.col("has_own") & pl.col("has_oth"))["cid"].to_list()
    )
    wm60 = pre60_all.filter(pl.col("cid").is_in(shared60))
    wm60_o = wm60.filter(pl.col("own_prop1"))
    wm60_c = wm60.filter(~pl.col("own_prop1"))

    # Skewed bootstrap (percentile + BCa) CI for PGA gas per proposal (n=500 sampled winning txs)
    ptx = pl.read_parquet(DATA / "polygon_pga_txs.parquet")
    samp_tx = ptx.filter(pl.col("is_sampled_tx"))
    gas_pp_arr = (samp_tx["usd_cost"] / samp_tx["n_prop_logs"]).to_numpy()
    res_bca = stats.bootstrap((gas_pp_arr,), np.mean, n_resamples=5000, method="BCa", random_state=42)
    # Also check Trader-First 1.06x bootstrap 95% CI & Whale -$20.9k net oracle CI
    e_cl = pl.DataFrame(list(sts["oracle_net_economics"]["by_cluster_map"].values()))
    wh_net = e_cl.filter(pl.col("arch") == "pt_small")["est_net_oracle_pnl_usd"].to_numpy()
    ind_net = e_cl.filter(pl.col("arch") == "pt_ind")["est_net_oracle_pnl_usd"].to_numpy()
    rng_b = np.random.default_rng(42)
    wh_boot = [wh_net[rng_b.integers(0, len(wh_net), len(wh_net))].sum() for _ in range(5000)]
    ind_boot = [ind_net[rng_b.integers(0, len(ind_net), len(ind_net))].sum() for _ in range(5000)]

    # Check fill-level [-60, -55] share of $87.3k
    own_res = rec.filter(pl.col("own_prop1"))
    own_mkt_map = {(r["cluster"], r["cid"].lower()): (int(r["prop1_ts"]), str(r["winner"]).strip().lower()) for r in own_res.select(["cluster", "cid", "prop1_ts", "winner"]).unique().to_dicts()}
    p60_55 = p54_0 = 0.0
    for c in cfg["clusters"]:
        cl = c["name"]
        for w in c["traders"]:
            tp = DATA / "tapes" / f"{w.lower()}.parquet"
            if not tp.exists():
                continue
            tdf = pl.read_parquet(tp, columns=["cid", "side", "outcome", "price", "size", "ts"])
            for t in tdf.to_dicts():
                k = (cl, t["cid"].lower())
                if k not in own_mkt_map:
                    continue
                pts, wo = own_mkt_map[k]
                dts = int(t["ts"]) - pts
                if -60 <= dts <= 0:
                    p = float(t["price"]); sz = float(t["size"]); u = p * sz
                    iw = str(t["outcome"]).strip().lower() == wo
                    pnl = (sz * (1.0 - p) if iw else -u) if t["side"] == "BUY" else (u - sz if iw else u)
                    if dts <= -55:
                        p60_55 += pnl
                    else:
                        p54_0 += pnl

    out["econometrics_overhaul"] = {
        "table4_specs": t4_specs,
        "loco_top15_300s": {
            "min_coef_bps": min(x["coef_bps"] for x in loco_betas),
            "max_coef_bps": max(x["coef_bps"] for x in loco_betas),
            "details": loco_betas,
        },
        "roi_decomposition": roi_decomp,
        "v2_regime_split": v2_split,
        "within_market_pre60": {
            "n_shared_markets": len(shared60),
            "own_vw_roi_bps": round(float(wm60_o["gross_pnl"].sum() / max(1e-9, wm60_o["buy_cost"].sum()) * 1e4), 1) if wm60_o.height else 0.0,
            "oth_vw_roi_bps": round(float(wm60_c["gross_pnl"].sum() / max(1e-9, wm60_c["buy_cost"].sum()) * 1e4), 1) if wm60_c.height else 0.0,
        },
        "pga_winning_gas_bca_ci95_usd": [
            round(float(res_bca.confidence_interval.low), 4),
            round(float(res_bca.confidence_interval.high), 4),
        ],
        "whale_net_oracle_boot_ci95_usd": [round(float(np.percentile(wh_boot, 2.5)), 0), round(float(np.percentile(wh_boot, 97.5)), 0)],
        "ind_net_oracle_boot_ci95_usd": [round(float(np.percentile(ind_boot, 2.5)), 0), round(float(np.percentile(ind_boot, 97.5)), 0)],
        "fill_pre60_split_55s": {
            "pnl_m60_to_m55_usd": round(p60_55, 2),
            "pnl_m54_to_0_usd": round(p54_0, 2),
            "share_m60_to_m55_pct": round(p60_55 / max(1e-9, p60_55 + p54_0) * 100, 1),
        },
    }

    (DATA / "review_revisions_summary.json").write_text(json.dumps(out, indent=2))
    print("\n=== DONE! Wrote data/review_revisions_summary.json ===")
    print("\n1. TIMELINE & UNSETTLED:")
    pt = out["protocol_timeline_and_dispute_mech"]
    print(f"   Span: {pt['first_prop_utc']} -> {pt['last_prop_utc']} ({pt['duration_days']}d / {pt['duration_months']}m, block={pt['avg_block_time_s']}s)")
    print(f"   Unsettled: {pt['unsettled_total']} (<=2h: {pt['unsettled_within_2h_of_head']}, 2h-24h: {pt['unsettled_2h_to_24h']}, >24h: {pt['unsettled_gt_24h']}, of which disputed qids: {pt['unsettled_gt_24h_on_disputed_qids']})")
    print(f"   Qid rounds: {pt['qid_rounds_dist']}")
    print(f"   Disputes/qid: {pt['disp_per_qid_dist']}")
    print(f"   Dispute crosstab: {json.dumps(pt['dispute_full_crosstab'])}")
    print(f"   Early Sep 2025 daily (first 15 rows): {pt['early_daily_aug_sep2025'][:15]}")
    print("\n2. DISCREPANCIES:")
    dr = out["discrepancies_reconciled"]
    print(f"   Ind 32 clusters total proposer addrs: {dr['ind_32_clusters_total_proposer_addrs']}")
    print(f"   Multi-addr ind clusters: {dr['ind_32_clusters_multi_addr']}")
    print(f"   Large multi-addr clusters (all): {dr['large_multi_addr_clusters_all']}")
    print(f"   GroyperFS lb: {dr['groyperfs_lb']}")
    print(f"   GroyperFS disputes: {dr['groyperfs_disputes']}")
    print(f"   Zero-tape clusters: {dr['zero_tape_clusters_count']}")
    print(f"   Non-ind post-own PnL: {dr['non_ind_post_own_pnl']}")
    print(f"   USD vs shares: {dr['usd_vs_shares_291']}")
    print(f"   Ind oracle/OEV: {dr['industrial_oracle_to_oev_ratio']}")
    print("\n3. LINKAGE VALIDATION:")
    lv = out["linkage_validation"]
    print(f"   Tier 1: {lv['tier1_addrs']} addrs ({lv['tier1_addrs_pct']}%), {lv['tier1_props_pct']}% props")
    print(f"   Tier 2 added: +{lv['tier2_added_addrs']} addrs (+{lv['tier2_added_props_pct']} pp)")
    print(f"   Tier 1+2 excl #1: {lv['tier12_excl_top1_addrs']} addrs, {lv['tier12_excl_top1_props_pct']}% props")
    print(f"   Ch3 GT pairs in scan: {lv['ch3_ground_truth_pairs_in_2M_scan']} / {lv['ch3_ground_truth_pairs_total']}")
    for g in lv["ch3_threshold_grid"]:
        if g["min_usd"] in (5000, 10000, 25000) and g["max_fanin"] in (10, 15):
            print("   Ch3 grid:", g)
    print("\n4. DIRECT WITHIN-PROPOSER RQ4:")
    print("   Raw:", json.dumps(out["rq4_direct_within_proposer"]["raw_rates"], indent=2))
    print("   FE:", json.dumps(out["rq4_direct_within_proposer"]["within_proposer_fe"], indent=2))
    print("   Err per 1k:", out["rq4_direct_within_proposer"]["err_rates_per_1k_positions"])
    print("   Overturned vs final:", out["rq4_direct_within_proposer"]["overturned_own_vs_final_settle"])
    print("   Archetype thresholds:", out["archetype_threshold_sensitivity"])
    print("\n5. ECONOMETRICS OVERHAUL:")
    for k, v in t4_specs.items():
        if isinstance(v, dict):
            print(f"   {k:24s}: coef={v['coef']:+6.1f} SE={v['se_cr1']:5.1f} CI={v['ci95']} p_cr1={v['p_cr1']:.4f} p_wcb={v['p_wcb_rademacher']:.4f} R2={v['r2']:.4f} N={v['N']} G={v['G']} TOST50={v['tost']['delta_50bps_p']}")
    print("   LOCO range:", out["econometrics_overhaul"]["loco_top15_300s"]["min_coef_bps"], "to", out["econometrics_overhaul"]["loco_top15_300s"]["max_coef_bps"])
    print("   ROI decomp:", json.dumps(roi_decomp, indent=2))
    print("   V2 split:", json.dumps(v2_split, indent=2))
    print("   Fill [-60,-55] share:", out["econometrics_overhaul"]["fill_pre60_split_55s"])
    print("   PGA BCa CI:", out["econometrics_overhaul"]["pga_winning_gas_bca_ci95_usd"])
    print("   Whale/Ind Net Oracle CI:", out["econometrics_overhaul"]["whale_net_oracle_boot_ci95_usd"], out["econometrics_overhaul"]["ind_net_oracle_boot_ci95_usd"])


if __name__ == "__main__":
    main()
