"""Stage 3c: Master Econometric Robustness, Fixed-Effects Panel, Whitelist Event Study,
Cluster-Robust Inference & Strict Pre-Proposal Dispute Inventory Audit.

Reproduces EVERY econometric test, robustness check, and verification number in the manuscript
and saves a single canonical JSON artifact: data/statistical_tests_summary.json.
"""
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def wls_cr1(y: np.ndarray, X: np.ndarray, w: np.ndarray, clusters: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weighted Least Squares with Liang-Zeger CR1 cluster-robust standard errors."""
    sw = np.sqrt(w)
    Xw = X * sw[:, None]
    yw = y * sw
    # Ridge-free pseudoinverse via lstsq for numerical stability with high-dim FE
    beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    resid = y - X @ beta
    XtWX = Xw.T @ Xw
    XtWX_inv = np.linalg.pinv(XtWX)

    # Cluster meat matrix
    uniq_cl, inv = np.unique(clusters, return_inverse=True)
    G = len(uniq_cl)
    N, K = X.shape
    meat = np.zeros((K, K), dtype=float)
    # Vectorized cluster score sum: S_g = sum_{i in g} w_i * resid_i * X_i
    wr = w * resid
    scores = X * wr[:, None]
    for g in range(G):
        sg = scores[inv == g].sum(axis=0)
        meat += np.outer(sg, sg)
    dof = (G / max(1, G - 1)) * ((N - 1) / max(1, N - K))
    vcov = dof * (XtWX_inv @ meat @ XtWX_inv)
    se = np.sqrt(np.maximum(0.0, np.diag(vcov)))
    tstat = np.divide(beta, se, out=np.zeros_like(beta), where=se > 0)
    pval = 2.0 * stats.t.sf(np.abs(tstat), df=max(1, G - 1))
    return beta, se, pval


def build_fe_matrix(df: pl.DataFrame, fe_cols: list[str], extra_cols: list[np.ndarray]) -> np.ndarray:
    """Build dense design matrix with intercept + extra regressors + dummy-encoded FE (dropping 1st level each)."""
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
    rec_all = pl.read_parquet(DATA / "reconciled_own_and_cf_positions.parquet")
    rec = rec_all.filter(pl.col("resolved"))
    d = pl.read_parquet(DATA / "disputed_self_dealing_audit.parquet")
    cfg = json.loads((DATA / "proposer_trader_clusters.json").read_text())
    lb = pl.read_parquet(DATA / "moov2_proposer_leaderboard.parquet")
    cl_wallets = {c["name"]: [w.lower() for w in c["traders"]] for c in cfg["clusters"]}
    linked_wallets = sorted({w.lower() for c in cfg["clusters"] for w in c["traders"]})
    lb_map = {r["proposer"].lower(): (int(r["first_ts"]), int(r["n_props"]), float(r["gross_reward_usd"])) for r in lb.to_dicts()}

    # ------------------------------------------------------------------
    # 0. Exact Table 1 Tier 1a / 1b / HHI audit (incl. proposer-only clusters)
    # ------------------------------------------------------------------
    ch1 = pl.read_parquet(DATA / "ch1_direct_proposer_traders.parquet").filter(pl.col("has_trades"))
    ch2c = pl.read_parquet(DATA / "ch2c_crypto_proxy_census.parquet").filter(pl.col("has_trades"))
    ch1_props = set(ch1["addr"].str.to_lowercase().to_list())
    ch2c_props = set(ch2c["proposer"].str.to_lowercase().to_list())
    pt_props = {p.lower() for c in cfg["clusters"] for p in c["proposers"]}

    def _lb_sum(pset: set[str]) -> dict[str, Any]:
        sub = lb.filter(pl.col("proposer").str.to_lowercase().is_in(list(pset)))
        return {
            "addrs": sub.height,
            "props": int(sub["n_props"].sum()),
            "rew": round(float(sub["gross_reward_usd"].sum()), 2),
            "disp": int(sub["n_disputed"].sum()),
        }

    tot_props = int(lb["n_props"].sum())
    hhi_addr = float(((lb["n_props"] / tot_props * 100) ** 2).sum())
    p2cl = {p.lower(): c["name"] for c in cfg["clusters"] for p in c["proposers"]}
    lb_ent_pt = lb.with_columns(pl.col("proposer").str.to_lowercase().replace(p2cl).alias("e")).group_by("e").agg(n=pl.col("n_props").sum())
    hhi_ent_pt = float(((lb_ent_pt["n"] / tot_props * 100) ** 2).sum())
    p2cl_all = dict(p2cl)
    for i, sc in enumerate(cfg.get("proposer_only_sybil_clusters", [])):
        for p in sc.get("proposers", []):
            p2cl_all[p.lower()] = f"prop_only_{i}"
    lb_ent_all = lb.with_columns(pl.col("proposer").str.to_lowercase().replace(p2cl_all).alias("e")).group_by("e").agg(n=pl.col("n_props").sum())
    hhi_ent_all = float(((lb_ent_all["n"] / tot_props * 100) ** 2).sum())

    table1_exact = {
        "tier1a_direct": _lb_sum(ch1_props),
        "tier1b_create2": _lb_sum(ch2c_props),
        "tier1_overlap": _lb_sum(ch1_props & ch2c_props),
        "tier1_union": _lb_sum(ch1_props | ch2c_props),
        "tier12_union": _lb_sum(pt_props),
        "hhi_addr": round(hhi_addr, 1),
        "hhi_ent_pt_only": round(hhi_ent_pt, 1),
        "n_ent_pt_only": lb_ent_pt.height,
        "hhi_ent_all_clusters": round(hhi_ent_all, 1),
        "n_ent_all_clusters": lb_ent_all.height,
    }

    # ------------------------------------------------------------------
    # 1. Fixed-Effects Panel Regressions (|dt| <= 300s & [-60, 0s]) + Within-Market FE
    # ------------------------------------------------------------------
    def _prep_panel(sub: pl.DataFrame) -> pl.DataFrame:
        return sub.filter(pl.col("buy_cost") > 0).with_columns(
            (pl.col("gross_pnl") / pl.col("buy_cost") * 1e4).alias("roi_bps"),
            pl.col("own_prop1").cast(pl.Float64).alias("own"),
            (pl.col("dt_s") <= 0).cast(pl.Float64).alias("pre"),
            pl.from_epoch("prop1_ts", time_unit="s").dt.strftime("%Y-%m").alias("ym"),
            pl.when(pl.col("vol") <= 0).then(pl.lit("v0"))
            .when(pl.col("vol") < 500).then(pl.lit("v1"))
            .when(pl.col("vol") < 5000).then(pl.lit("v2"))
            .when(pl.col("vol") < 50000).then(pl.lit("v3"))
            .when(pl.col("vol") < 500000).then(pl.lit("v4"))
            .otherwise(pl.lit("v5")).alias("vol_bin"),
        )

    did300 = _prep_panel(rec.filter(pl.col("dt_s").abs() <= 300))
    y3 = did300["roi_bps"].to_numpy()
    w3 = did300["buy_cost"].to_numpy()
    own3 = did300["own"].to_numpy()
    pre3 = did300["pre"].to_numpy()
    cl3 = did300["cluster"].to_numpy()

    b_pool, se_pool, p_pool = wls_cr1(y3, np.column_stack([np.ones(len(y3)), own3]), w3, cl3)
    X_cfe = build_fe_matrix(did300, ["cluster"], [own3])
    b_cfe, se_cfe, p_cfe = wls_cr1(y3, X_cfe, w3, cl3)
    X_full = build_fe_matrix(did300, ["cluster", "vol_bin", "segment", "ym"], [own3])
    b_full, se_full, p_full = wls_cr1(y3, X_full, w3, cl3)
    X_2x2 = build_fe_matrix(did300, ["cluster", "vol_bin", "segment", "ym"], [own3, pre3, own3 * pre3])
    b_2x2, se_2x2, p_2x2 = wls_cr1(y3, X_2x2, w3, cl3)

    # Pre-proposal timing probability shift P(dt <= 0) under full FE!
    b_tim, se_tim, p_tim = wls_cr1(pre3 * 100.0, X_full, np.ones(len(y3)), cl3)

    # Within-Market (cid) FE: markets traded by BOTH own-proposer cluster and another linked cluster inside |dt|<=300s
    shared_cids = sorted(
        did300.group_by("cid")
        .agg(has_own=pl.col("own_prop1").any(), has_oth=(~pl.col("own_prop1")).any())
        .filter(pl.col("has_own") & pl.col("has_oth"))["cid"].to_list()
    )
    wm = did300.filter(pl.col("cid").is_in(shared_cids))
    wm_own = wm.filter(pl.col("own_prop1"))
    wm_oth = wm.filter(~pl.col("own_prop1"))
    wm_own_roi = float(wm_own["gross_pnl"].sum() / wm_own["buy_cost"].sum() * 1e4)
    wm_oth_roi = float(wm_oth["gross_pnl"].sum() / wm_oth["buy_cost"].sum() * 1e4)
    # Market-clustered 5,000-draw bootstrap p-value for Within-Market VW ROI difference (-8.8 bps)
    rng_wm = np.random.default_rng(42)
    wm_mkt = wm.group_by(["cid", "own_prop1"]).agg(pnl=pl.col("gross_pnl").sum(), cost=pl.col("buy_cost").sum())
    wm_o_m = {r["cid"]: (r["pnl"], r["cost"]) for r in wm_mkt.filter(pl.col("own_prop1")).to_dicts()}
    wm_c_m = {r["cid"]: (r["pnl"], r["cost"]) for r in wm_mkt.filter(~pl.col("own_prop1")).to_dicts()}
    wm_o_arr = np.array([wm_o_m[c] for c in shared_cids])
    wm_c_arr = np.array([wm_c_m[c] for c in shared_cids])
    wm_boot_diffs = []
    for _ in range(5000):
        idx = rng_wm.integers(0, len(shared_cids), size=len(shared_cids))
        op, oc = wm_o_arr[idx].sum(axis=0); cp, cc = wm_c_arr[idx].sum(axis=0)
        if oc > 0 and cc > 0:
            wm_boot_diffs.append((op / oc - cp / cc) * 1e4)
    wm_vw_boot_p = float(2.0 * min(np.mean(np.array(wm_boot_diffs) <= 0), np.mean(np.array(wm_boot_diffs) >= 0)))
    # Within-market paired timing & ROI per shared market
    wm_pair = (
        wm.group_by(["cid", "own_prop1"])
        .agg(
            dt_med=pl.col("dt_s").median(),
            pre_pct=(pl.col("dt_s") <= 0).mean() * 100,
            roi=pl.col("gross_pnl").sum() / pl.col("buy_cost").sum() * 1e4,
        )
    )
    wm_p_own = wm_pair.filter(pl.col("own_prop1")).rename({"dt_med": "dt_o", "pre_pct": "pre_o", "roi": "roi_o"}).drop("own_prop1")
    wm_p_oth = wm_pair.filter(~pl.col("own_prop1")).rename({"dt_med": "dt_c", "pre_pct": "pre_c", "roi": "roi_c"}).drop("own_prop1")
    wm_j = wm_p_own.join(wm_p_oth, on="cid")
    w_dt_stat, w_dt_p = stats.wilcoxon((wm_j["dt_o"] - wm_j["dt_c"]).to_numpy(), alternative="two-sided")
    w_roi_stat, w_roi_p = stats.wilcoxon((wm_j["roi_o"] - wm_j["roi_c"]).to_numpy(), alternative="two-sided")

    # [-60s, 0s] FE check
    did60 = _prep_panel(rec.filter((pl.col("dt_s") >= -60) & (pl.col("dt_s") <= 0)))
    y6 = did60["roi_bps"].to_numpy(); w6 = did60["buy_cost"].to_numpy(); own6 = did60["own"].to_numpy(); cl6 = did60["cluster"].to_numpy()
    b6_pool, se6_pool, p6_pool = wls_cr1(y6, np.column_stack([np.ones(len(y6)), own6]), w6, cl6)
    X6_full = build_fe_matrix(did60, ["cluster", "vol_bin", "segment", "ym"], [own6])
    b6_full, se6_full, p6_full = wls_cr1(y6, X6_full, w6, cl6)

    # qid-only exact match & Tier-1-only & unweighted / capped-weight WLS robustness
    did300_qid = did300.filter(pl.col("match_kind") == "qid")
    q_own = did300_qid.filter(pl.col("own_prop1")); q_oth = did300_qid.filter(~pl.col("own_prop1"))
    qid_share_pct = round(float((rec["match_kind"] == "qid").mean() * 100), 1)
    X_qid = build_fe_matrix(did300_qid, ["cluster", "vol_bin", "segment", "ym"], [did300_qid["own"].to_numpy()])
    b_qid, se_qid, p_qid = wls_cr1(did300_qid["roi_bps"].to_numpy(), X_qid, did300_qid["buy_cost"].to_numpy(), did300_qid["cluster"].to_numpy())

    b_unw, se_unw, p_unw = wls_cr1(y3, X_full, np.ones(len(y3)), cl3)
    w3_cap = np.minimum(w3, float(np.percentile(w3, 99.0)))
    b_cap, se_cap, p_cap = wls_cr1(y3, X_full, w3_cap, cl3)

    t1_cl_names = sorted({c["name"] for c in cfg["clusters"] if any(p.lower() in (ch1_props | ch2c_props) for p in c["proposers"])})
    did300_t1 = did300.filter(pl.col("cluster").is_in(t1_cl_names))
    X_t1 = build_fe_matrix(did300_t1, ["cluster", "vol_bin", "segment", "ym"], [did300_t1["own"].to_numpy()])
    b_t1, se_t1, p_t1 = wls_cr1(did300_t1["roi_bps"].to_numpy(), X_t1, did300_t1["buy_cost"].to_numpy(), did300_t1["cluster"].to_numpy())

    # Exact Market-FE WLS with two-way (Cluster x Market) CGM clustered SEs on N=941 shared markets
    wm_y = wm["roi_bps"].to_numpy()
    wm_x = wm["own"].to_numpy()
    wm_w = wm["buy_cost"].to_numpy()
    wm_cids = wm["cid"].to_numpy()
    wm_cls = wm["cluster"].to_numpy()
    _, m_inv = np.unique(wm_cids, return_inverse=True)
    n_m = int(m_inv.max()) + 1
    w_m = np.bincount(m_inv, weights=wm_w, minlength=n_m)
    y_bar_m = np.bincount(m_inv, weights=wm_w * wm_y, minlength=n_m) / w_m
    x_bar_m = np.bincount(m_inv, weights=wm_w * wm_x, minlength=n_m) / w_m
    y_dm = wm_y - y_bar_m[m_inv]
    x_dm = wm_x - x_bar_m[m_inv]
    denom_mfe = float(np.sum(wm_w * x_dm * x_dm))
    beta_mfe = float(np.sum(wm_w * x_dm * y_dm) / denom_mfe)
    u_mfe = wm_w * x_dm * (y_dm - beta_mfe * x_dm)

    def _var1d(scores: np.ndarray, grp: np.ndarray) -> float:
        _, g_inv = np.unique(grp, return_inverse=True)
        G_g = int(g_inv.max()) + 1
        sg = np.bincount(g_inv, weights=scores, minlength=G_g)
        return float((G_g / max(1, G_g - 1)) * np.sum(sg * sg) / (denom_mfe ** 2))

    v_cl = _var1d(u_mfe, wm_cls)
    v_mk = _var1d(u_mfe, wm_cids)
    v_cm = _var1d(u_mfe, np.array([f"{a}|{b}" for a, b in zip(wm_cls, wm_cids)]))
    se_mfe_tw = float(np.sqrt(max(v_cl, v_mk, v_cl + v_mk - v_cm)))
    df_tw = max(1, min(len(set(wm_cls)), n_m) - 1)
    p_mfe_tw = float(2.0 * stats.t.sf(abs(beta_mfe / se_mfe_tw), df=df_tw)) if se_mfe_tw > 0 else 1.0

    # ------------------------------------------------------------------
    # 2. Cluster-Bootstrapped Inference for +/-300s & Proposal-Boundary Cliff [-60,0] vs [+1,+15]
    # ------------------------------------------------------------------
    rng = np.random.default_rng(42)
    own_all = rec.filter(pl.col("own_prop1"))
    pre60 = own_all.filter((pl.col("dt_s") >= -60) & (pl.col("dt_s") <= 0))
    post15 = own_all.filter((pl.col("dt_s") >= 1) & (pl.col("dt_s") <= 15))

    def _cluster_boot_diff(df1: pl.DataFrame, df2: pl.DataFrame, B: int = 5000) -> dict[str, Any]:
        c1 = df1.group_by("cluster").agg(pnl=pl.col("gross_pnl").sum(), cost=pl.col("buy_cost").sum(), w=pl.col("won").sum(), n=pl.len())
        c2 = df2.group_by("cluster").agg(pnl=pl.col("gross_pnl").sum(), cost=pl.col("buy_cost").sum(), w=pl.col("won").sum(), n=pl.len())
        cls = sorted(set(c1["cluster"].to_list()) | set(c2["cluster"].to_list()))
        m1 = {r["cluster"]: (r["pnl"], r["cost"], r["w"], r["n"]) for r in c1.to_dicts()}
        m2 = {r["cluster"]: (r["pnl"], r["cost"], r["w"], r["n"]) for r in c2.to_dicts()}
        a1 = np.array([m1.get(c, (0.0, 0.0, 0.0, 0.0)) for c in cls])
        a2 = np.array([m2.get(c, (0.0, 0.0, 0.0, 0.0)) for c in cls])
        roi_diffs, wr_diffs = [], []
        for _ in range(B):
            idx = rng.integers(0, len(cls), size=len(cls))
            s1 = a1[idx].sum(axis=0); s2 = a2[idx].sum(axis=0)
            if s1[1] > 0 and s2[1] > 0:
                roi_diffs.append((s1[0] / s1[1] - s2[0] / s2[1]) * 1e4)
            if s1[3] > 0 and s2[3] > 0:
                wr_diffs.append((s1[2] / s1[3] - s2[2] / s2[3]) * 100.0)
        obs_roi = (a1[:, 0].sum() / a1[:, 1].sum() - a2[:, 0].sum() / a2[:, 1].sum()) * 1e4
        obs_wr = (a1[:, 2].sum() / a1[:, 3].sum() - a2[:, 2].sum() / a2[:, 3].sum()) * 100.0
        lo_r, hi_r = np.percentile(roi_diffs, [2.5, 97.5])
        lo_w, hi_w = np.percentile(wr_diffs, [2.5, 97.5])
        p_r = float(2.0 * min(np.mean(np.array(roi_diffs) <= 0), np.mean(np.array(roi_diffs) >= 0)))
        return {
            "n_clusters": len(cls),
            "obs_roi_diff_bps": round(float(obs_roi), 1),
            "roi_ci95_bps": [round(float(lo_r), 1), round(float(hi_r), 1)],
            "roi_boot_p": round(p_r, 4),
            "obs_wr_diff_pp": round(float(obs_wr), 2),
            "wr_ci95_pp": [round(float(lo_w), 2), round(float(hi_w), 2)],
        }

    did300_boot = _cluster_boot_diff(did300.filter(pl.col("own_prop1")), did300.filter(~pl.col("own_prop1")))
    cliff_boot = _cluster_boot_diff(pre60, post15)
    # Within-cluster paired Wilcoxon for cliff
    cl_pre = pre60.group_by("cluster").agg(r1=pl.col("gross_pnl").sum() / pl.col("buy_cost").sum() * 1e4, n1=pl.len())
    cl_pst = post15.group_by("cluster").agg(r2=pl.col("gross_pnl").sum() / pl.col("buy_cost").sum() * 1e4, n2=pl.len())
    cl_both = cl_pre.join(cl_pst, on="cluster").filter((pl.col("n1") >= 5) & (pl.col("n2") >= 5))
    _, cliff_wilcox_p = stats.wilcoxon((cl_both["r1"] - cl_both["r2"]).to_numpy(), alternative="two-sided")

    # ------------------------------------------------------------------
    # 3. Unconditional Marquee Cluster Timing (two-sided MWU + Holm-Bonferroni)
    # ------------------------------------------------------------------
    marquee = [
        "GroyperFinancialServices", "pelik", "123412341234", "McLov1n", "kkkkkkkkkkk",
        "oidocrop", "FlyingPlaty", "shineforever", "Cointrick", "HouseOfPol", "GondorCallsForAid",
    ]
    cl_timing = {}
    for cl in marquee:
        o = rec.filter((pl.col("cluster") == cl) & pl.col("own_prop1"))
        c = rec.filter((pl.col("cluster") == cl) & (~pl.col("own_prop1")))
        o_dt, c_dt = o["dt_s"].to_numpy(), c["dt_s"].to_numpy()
        p_u = float(stats.mannwhitneyu(o_dt, c_dt, alternative="two-sided").pvalue) if len(o_dt) and len(c_dt) else 1.0
        cl_timing[cl] = {
            "own_n": int(len(o_dt)),
            "cf_n": int(len(c_dt)),
            "own_med_dt_all": round(float(np.median(o_dt)), 1),
            "cf_med_dt_all": round(float(np.median(c_dt)), 1),
            "own_pct_pre": round(float((o_dt <= 0).mean() * 100), 1),
            "cf_pct_pre": round(float((c_dt <= 0).mean() * 100), 1),
            "mwu_p_twosided": p_u,
            "own_pre_n": int(o.filter(pl.col("dt_s") <= 0).height),
            "own_pre_vol": round(float(o.filter(pl.col("dt_s") <= 0)["buy_cost"].sum()), 2),
            "own_pre_pnl": round(float(o.filter(pl.col("dt_s") <= 0)["gross_pnl"].sum()), 2),
        }

    # ------------------------------------------------------------------
    # 4. Clean 291-Wallet Tape Totals, Near-$1 Volume Share, Capital Velocity & Trader-First Event Study
    # ------------------------------------------------------------------
    tot_fills_291 = 0
    usd_all_291 = sh_all_291 = usd_95_291 = sh_95_291 = usd_99_291 = sh_99_291 = 0.0
    tapes_cache: dict[str, pl.DataFrame] = {}
    for w in linked_wallets:
        p = DATA / "tapes" / f"{w}.parquet"
        if not p.exists():
            continue
        tdf = pl.read_parquet(p, columns=["cid", "side", "outcome", "price", "size", "ts"])
        tapes_cache[w] = tdf
        if tdf.height == 0:
            continue
        tot_fills_291 += tdf.height
        u = tdf["price"] * tdf["size"]
        usd_all_291 += float(u.sum())
        sh_all_291 += float(tdf["size"].sum())
        m95 = tdf["price"] >= 0.95
        m99 = tdf["price"] >= 0.99
        usd_95_291 += float(u.filter(m95).sum())
        sh_95_291 += float(tdf["size"].filter(m95).sum())
        usd_99_291 += float(u.filter(m99).sum())
        sh_99_291 += float(tdf["size"].filter(m99).sum())

    # Trader-First vs Proposer-First Event Study
    tf_rows = []
    for c in cfg["clusters"]:
        cl = c["name"]
        pinfo = [lb_map[p.lower()] for p in c["proposers"] if p.lower() in lb_map]
        if not pinfo:
            continue
        fp = min(x[0] for x in pinfo)
        tprops = sum(x[1] for x in pinfo)
        wdfs = [tapes_cache[w.lower()] for w in c["traders"] if w.lower() in tapes_cache and tapes_cache[w.lower()].height > 0]
        if not wdfs:
            continue
        tdf = pl.concat(wdfs)
        ft = int(tdf["ts"].min())
        lag_d = (fp - ft) / 86400.0
        pre_u = float((tdf.filter(pl.col("ts") < fp)["price"] * tdf.filter(pl.col("ts") < fp)["size"]).sum())
        # Symmetric +/-30d daily run rate
        w30 = 30 * 86400
        pr30 = tdf.filter((pl.col("ts") >= fp - w30) & (pl.col("ts") < fp))
        po30 = tdf.filter((pl.col("ts") >= fp) & (pl.col("ts") < fp + w30))
        pr_rate = float((pr30["price"] * pr30["size"]).sum()) / max(1.0, min(30.0, (fp - int(pr30["ts"].min())) / 86400.0)) if pr30.height else 0.0
        po_rate = float((po30["price"] * po30["size"]).sum()) / max(1.0, min(30.0, (int(po30["ts"].max()) - fp) / 86400.0)) if po30.height else 0.0
        tf_rows.append({
            "cluster": cl, "is_ind": tprops >= 5000, "lag_days": lag_d, "pre_usd": pre_u,
            "pre30_rate": pr_rate, "post30_rate": po_rate,
        })
    tf_df = pl.DataFrame(tf_rows)
    tf_ind = tf_df.filter(pl.col("is_ind"))
    tf_wh = tf_df.filter(~pl.col("is_ind"))
    # Median post/pre 30d multiplier among clusters active in pre-30d window
    act_pre30 = tf_df.filter(pl.col("pre30_rate") >= 100)
    med_mult_30d = float((act_pre30["post30_rate"] / act_pre30["pre30_rate"]).median()) if act_pre30.height else 0.0

    # Long-tail volume skew & exact hold-to-redemption (sell_proc == 0)
    own_res = rec.filter(pl.col("own_prop1"))
    cf_res = rec.filter(~pl.col("own_prop1"))
    own_vpos = own_res.filter(pl.col("vol") > 0)
    cf_vpos = cf_res.filter(pl.col("vol") > 0)
    own_uniq_v = own_vpos.unique("cid")["vol"].median()
    cf_uniq_v = cf_vpos.unique("cid")["vol"].median()

    # Exact fill-level own-proposal extraction (158,832 fills across resolved own-proposal markets)
    own_mkt_map: dict[tuple[str, str], tuple[int, str]] = {}
    for r in own_res.select(["cluster", "cid", "prop1_ts", "winner"]).unique().to_dicts():
        own_mkt_map[(r["cluster"], r["cid"].lower())] = (int(r["prop1_ts"]), str(r["winner"]).strip().lower())
    fill_bk: dict[str, list[float]] = defaultdict(lambda: [0, 0.0, 0.0, 0])  # n, vol, pnl, wins
    fill_ym_pre60: dict[str, float] = defaultdict(float)
    fill_rows: list[tuple[str, int, float, float]] = []
    import datetime as dt
    for c in cfg["clusters"]:
        cl = c["name"]
        for w in c["traders"]:
            tdf = tapes_cache.get(w.lower())
            if tdf is None or tdf.height == 0:
                continue
            for t in tdf.to_dicts():
                key = (cl, t["cid"].lower())
                if key not in own_mkt_map:
                    continue
                pts, win_out = own_mkt_map[key]
                dts = int(t["ts"]) - pts
                p = float(t["price"]); sz = float(t["size"]); usd = p * sz
                is_win = str(t["outcome"]).strip().lower() == win_out
                pnl = (sz * (1.0 - p) if is_win else -usd) if t["side"] == "BUY" else (usd - sz if is_win else usd)
                fill_rows.append((cl, dts, usd, pnl))
                if dts < -3600: bk = "EARLY_LT_-1H"
                elif dts < -60: bk = "PRE_-1H_-1M"
                elif dts < -5: bk = "PRE_-60_-6S"
                elif dts <= 0: bk = "PRE_-5_0S"
                elif dts <= 15: bk = "POST_1_15S"
                else: bk = "POST_GT_15S"
                fill_bk[bk][0] += 1; fill_bk[bk][1] += usd; fill_bk[bk][2] += pnl
                if pnl > 0: fill_bk[bk][3] += 1
                if -60 <= dts <= 0:
                    ym = dt.datetime.fromtimestamp(pts, dt.timezone.utc).strftime("%Y-%m")
                    fill_ym_pre60[ym] += pnl

    # 4b. CLOB Match-to-Block Settlement Lag Sensitivity (B in {0, 2, 3, 4, 5}s) + 5,000-draw Cluster-Bootstrap 95% CIs
    fdf_all = pl.DataFrame(fill_rows, schema=["cluster", "dt_s", "usd", "pnl"], orient="row")
    rng_lag = np.random.default_rng(42)
    pos_clusters = sorted(own_all["cluster"].unique().to_list())
    pos_cl_idx = {c: i for i, c in enumerate(pos_clusters)}
    fill_clusters = sorted(fdf_all["cluster"].unique().to_list())
    fill_cl_idx = {c: i for i, c in enumerate(fill_clusters)}

    def _boot_sum_ci(df: pl.DataFrame, pnl_col: str, vol_col: str, cl_map: dict[str, int], n_draws: int = 5000) -> dict[str, Any]:
        n_c = len(cl_map)
        pa = np.zeros(n_c); va = np.zeros(n_c)
        if df.height > 0:
            for r in df.group_by("cluster").agg(p=pl.col(pnl_col).sum(), v=pl.col(vol_col).sum()).to_dicts():
                if r["cluster"] in cl_map:
                    i = cl_map[r["cluster"]]; pa[i] = float(r["p"]); va[i] = float(r["v"])
        idx = rng_lag.integers(0, n_c, size=(n_draws, n_c))
        bp = pa[idx].sum(axis=1); bv = va[idx].sum(axis=1)
        broi = 1e4 * bp / np.maximum(bv, 1.0)
        tot_p = float(pa.sum()); tot_v = float(va.sum())
        p_lo, p_hi = np.percentile(bp, [2.5, 97.5])
        r_lo, r_hi = np.percentile(broi, [2.5, 97.5])
        return {
            "n": df.height,
            "vol_usd": round(tot_v, 2),
            "pnl_usd": round(tot_p, 2),
            "pnl_ci95_usd": [round(float(p_lo), 2), round(float(p_hi), 2)],
            "roi_bps": round(1e4 * tot_p / tot_v, 1) if tot_v > 0 else 0.0,
            "roi_ci95_bps": [round(float(r_lo), 1), round(float(r_hi), 1)],
        }

    lag_sensitivity: dict[str, Any] = {}
    for B_lag in [0, 2, 3, 4, 5]:
        pos_sh = own_all.filter((pl.col("dt_s") >= -60 + B_lag) & (pl.col("dt_s") <= B_lag))
        pos_ex = own_all.filter((pl.col("dt_s") >= -60) & (pl.col("dt_s") <= B_lag))
        pos_bd = own_all.filter((pl.col("dt_s") > 0) & (pl.col("dt_s") <= B_lag))
        fil_sh = fdf_all.filter((pl.col("dt_s") >= -60 + B_lag) & (pl.col("dt_s") <= B_lag))
        fil_ex = fdf_all.filter((pl.col("dt_s") >= -60) & (pl.col("dt_s") <= B_lag))
        fil_bd = fdf_all.filter((pl.col("dt_s") > 0) & (pl.col("dt_s") <= B_lag))
        # Controlled FE regressions under lag-adjusted boundary dt_s <= B_lag
        pre_b = (did300["dt_s"] <= B_lag).cast(pl.Float64).to_numpy()
        X_2x2_b = build_fe_matrix(did300, ["cluster", "vol_bin", "segment", "ym"], [own3, pre_b, own3 * pre_b])
        b2_b, se2_b, p2_b = wls_cr1(y3, X_2x2_b, w3, cl3)
        d_sh_b = _prep_panel(rec.filter((pl.col("dt_s") >= -60 + B_lag) & (pl.col("dt_s") <= B_lag)))
        X_sh_b = build_fe_matrix(d_sh_b, ["cluster", "vol_bin", "segment", "ym"], [d_sh_b["own"].to_numpy()])
        bsh_b, sesh_b, psh_b = wls_cr1(d_sh_b["roi_bps"].to_numpy(), X_sh_b, d_sh_b["buy_cost"].to_numpy(), d_sh_b["cluster"].to_numpy())
        d_ex_b = _prep_panel(rec.filter((pl.col("dt_s") >= -60) & (pl.col("dt_s") <= B_lag)))
        X_ex_b = build_fe_matrix(d_ex_b, ["cluster", "vol_bin", "segment", "ym"], [d_ex_b["own"].to_numpy()])
        bex_b, seex_b, pex_b = wls_cr1(d_ex_b["roi_bps"].to_numpy(), X_ex_b, d_ex_b["buy_cost"].to_numpy(), d_ex_b["cluster"].to_numpy())
        lag_sensitivity[f"B_{B_lag}s"] = {
            "pos_shifted_60": _boot_sum_ci(pos_sh, "gross_pnl", "buy_cost", pos_cl_idx),
            "pos_expanded_60": _boot_sum_ci(pos_ex, "gross_pnl", "buy_cost", pos_cl_idx),
            "pos_boundary_0_B": _boot_sum_ci(pos_bd, "gross_pnl", "buy_cost", pos_cl_idx),
            "fill_shifted_60": _boot_sum_ci(fil_sh, "pnl", "usd", fill_cl_idx),
            "fill_expanded_60": _boot_sum_ci(fil_ex, "pnl", "usd", fill_cl_idx),
            "fill_boundary_0_B": _boot_sum_ci(fil_bd, "pnl", "usd", fill_cl_idx),
            "fe_2x2_own_x_pre": {"coef_bps": round(float(b2_b[3]), 1), "se": round(float(se2_b[3]), 1), "p": round(float(p2_b[3]), 4)},
            "fe_full_shifted_60": {"coef_bps": round(float(bsh_b[1]), 1), "se": round(float(sesh_b[1]), 1), "p": round(float(psh_b[1]), 4)},
            "fe_full_expanded_60": {"coef_bps": round(float(bex_b[1]), 1), "se": round(float(seex_b[1]), 1), "p": round(float(pex_b[1]), 4)},
        }

    # ------------------------------------------------------------------
    # 5. Exact Same-Block Priority Fees (strictly on 122 same-block pairs) & On-Chain Gas Audit
    # ------------------------------------------------------------------
    sbf = pl.read_parquet(DATA / "same_block_forensics.parquet")
    sb_only = sbf.filter(pl.col("block_diff") == 0)
    sb_by_cl = {}
    for cl in ["pelik", "shineforever", "ENORMOUZ", "123412341234", "HarpoonSignals", "oidocrop"]:
        sub = sb_only.filter(pl.col("cluster") == cl)
        if sub.height:
            sb_by_cl[cl] = {
                "n_same_block": sub.height,
                "fill_first": int(sub["fill_before_prop_same_block"].sum()),
                "prop_prio_med_gwei": round(float(sub["prop_prio_gwei"].median()), 1),
                "fill_prio_med_gwei": round(float(sub["fill_prio_gwei"].median()), 1),
            }
    tx_cache = json.loads((DATA / "tx_forensics_cache.json").read_text())
    prop_txs = set(sbf["prop_to"].to_list())
    # Measure actual gas_used * eff_gwei on ProposePrice txs from tx_forensics_cache
    prop_hashes = set()
    for r in rec_all.filter(pl.col("own_prop1") & (pl.col("dt_s").abs() <= 5)).select(["prop1_tx"]).to_dicts():
        if r["prop1_tx"]:
            prop_hashes.add(r["prop1_tx"])
    gas_pol_list = [tx_cache[h]["gas_used"] * tx_cache[h]["eff_gwei"] * 1e-9 for h in prop_hashes if h in tx_cache]
    gas_audit = {
        "n_prop_txs_measured": len(gas_pol_list),
        "med_pol_per_prop": round(float(np.median(gas_pol_list)), 4) if gas_pol_list else 0.0,
        "p25_pol": round(float(np.percentile(gas_pol_list, 25)), 4) if gas_pol_list else 0.0,
        "p75_pol": round(float(np.percentile(gas_pol_list, 75)), 4) if gas_pol_list else 0.0,
        "mean_pol_per_prop": round(float(np.mean(gas_pol_list)), 4) if gas_pol_list else 0.0,
    }

    # ------------------------------------------------------------------
    # 6. Exact Dispute Audit (Fixed Settle join + Cluster/Address/Tier-1/LTO + Category Logit + 41 vs 63 Symmetry!)
    # ------------------------------------------------------------------
    ov_p = d.group_by("proposer").agg(n_d=pl.len(), n_ov=pl.col("overturned").sum()).with_columns(
        pl.col("proposer").str.to_lowercase().alias("p")
    )
    t1_props = ch1_props | ch2c_props
    lb2 = (
        lb.with_columns(pl.col("proposer").str.to_lowercase().alias("p"))
        .join(ov_p.select(["p", "n_d", "n_ov"]), on="p", how="left")
        .fill_null(0)
        .with_columns(
            pl.col("p").is_in(list(pt_props)).alias("is_pt"),
            pl.col("p").is_in(list(t1_props)).alias("is_t1"),
            (pl.col("n_props") >= 5000).alias("is_ind"),
            (pl.col("n_d") / pl.col("n_props") * 100.0).alias("disp_rate_pct"),
            pl.col("p").replace(p2cl).alias("entity"),
        )
    )
    # Cluster-level archetype table (standardized at entity level!)
    ent_df = lb2.group_by("entity").agg(
        is_pt=pl.col("is_pt").any(),
        n_addrs=pl.len(),
        props=pl.col("n_props").sum(),
        disp=pl.col("n_d").sum(),
        ov=pl.col("n_ov").sum(),
    ).with_columns(
        (pl.col("props") >= 5000).alias("is_ind_ent"),
        (pl.col("disp") / pl.col("props") * 100.0).alias("disp_pct"),
    )

    def _arch_stats(df: pl.DataFrame, ind_col: str) -> dict[str, Any]:
        out = {}
        for r in df.group_by(["is_pt", ind_col]).agg(
            n=pl.len(), props=pl.col("props" if "props" in df.columns else "n_props").sum(),
            disp=pl.col("disp" if "disp" in df.columns else "n_d").sum(),
            ov=pl.col("ov" if "ov" in df.columns else "n_ov").sum(),
            med_rate=pl.col("disp_pct" if "disp_pct" in df.columns else "disp_rate_pct").median(),
            p90_rate=pl.col("disp_pct" if "disp_pct" in df.columns else "disp_rate_pct").quantile(0.9),
            mean_rate=pl.col("disp_pct" if "disp_pct" in df.columns else "disp_rate_pct").mean(),
        ).to_dicts():
            k = f"{'pt' if r['is_pt'] else 'nt'}_{'ind' if r[ind_col] else 'small'}"
            r["pooled_disp_pct"] = round(r["disp"] / r["props"] * 100, 4)
            r["pooled_ov_pct"] = round(r["ov"] / r["props"] * 100, 4)
            r["med_rate"] = round(float(r["med_rate"]), 4)
            r["p90_rate"] = round(float(r["p90_rate"]), 4)
            r["mean_rate"] = round(float(r["mean_rate"]), 4)
            out[k] = r
        return out

    arch_addr = _arch_stats(lb2, "is_ind")
    arch_ent = _arch_stats(ent_df, "is_ind_ent")

    # Cluster-bootstrapped 95% CIs on entity-level pooled dispute rates (B=5000)
    ent_boot_ci = {}
    for k, cond in [
        ("pt_ind", (pl.col("is_pt") == True) & (pl.col("is_ind_ent") == True)),
        ("nt_ind", (pl.col("is_pt") == False) & (pl.col("is_ind_ent") == True)),
        ("pt_small", (pl.col("is_pt") == True) & (pl.col("is_ind_ent") == False)),
        ("nt_small", (pl.col("is_pt") == False) & (pl.col("is_ind_ent") == False)),
    ]:
        sub = ent_df.filter(cond)
        dp = sub["disp"].to_numpy(); pr = sub["props"].to_numpy()
        rates = [dp[idx].sum() / pr[idx].sum() * 100.0 for idx in (rng.integers(0, len(dp), size=len(dp)) for _ in range(5000))]
        ent_boot_ci[k] = [round(float(np.percentile(rates, 2.5)), 4), round(float(np.percentile(rates, 97.5)), 4)]

    # Leave-top-1-out (excluding 0xd9aa1a) & Tier-1-only sensitivity
    top1_addr = lb2.sort("n_props", descending=True)["p"][0]
    lto_pt_ind = lb2.filter(pl.col("is_pt") & pl.col("is_ind") & (pl.col("p") != top1_addr))
    t1_ind = lb2.filter(pl.col("is_t1") & pl.col("is_ind"))
    nont1_ind = lb2.filter((~pl.col("is_t1")) & pl.col("is_ind"))
    t1_sm = lb2.filter(pl.col("is_t1") & (~pl.col("is_ind")))
    nont1_sm = lb2.filter((~pl.col("is_t1")) & (~pl.col("is_ind")))
    dispute_sens = {
        "lto_pt_ind_disp_pct": round(float(lto_pt_ind["n_d"].sum() / lto_pt_ind["n_props"].sum() * 100), 4),
        "t1_ind_disp_pct": round(float(t1_ind["n_d"].sum() / t1_ind["n_props"].sum() * 100), 4),
        "nont1_ind_disp_pct": round(float(nont1_ind["n_d"].sum() / nont1_ind["n_props"].sum() * 100), 4),
        "t1_small_disp_pct": round(float(t1_sm["n_d"].sum() / t1_sm["n_props"].sum() * 100), 4),
        "nont1_small_disp_pct": round(float(nont1_sm["n_d"].sum() / nont1_sm["n_props"].sum() * 100), 4),
        "ent_mwu_whale_vs_ind_p": round(float(stats.mannwhitneyu(
            ent_df.filter(pl.col("is_pt") & (~pl.col("is_ind_ent")))["disp_pct"].to_numpy(),
            ent_df.filter(pl.col("is_pt") & pl.col("is_ind_ent"))["disp_pct"].to_numpy(),
            alternative="two-sided",
        ).pvalue), 4),
    }

    # Category- and volume-controlled linear-probability & logit regression of is_disputed on whale archetype across all 67,358 own-proposal positions (plus resolved-only N=66,809 & dropping tiny-N clusters)
    own_all_pos = rec_all.filter(pl.col("own_prop1")).with_columns(
        pl.col("cluster").replace_strict({c["name"]: sum(lb_map.get(p.lower(), (0, 0, 0))[1] for p in c["proposers"]) for c in cfg["clusters"]}, default=0).alias("cl_props"),
        pl.col("is_disputed").cast(pl.Float64).alias("y_disp"),
        (pl.col("vol").fill_null(0.0) + 1.0).log().alias("log_vol"),
    ).with_columns((pl.col("cl_props") < 5000).cast(pl.Float64).alias("is_whale"))

    def _fit_disp_models(df_d: pl.DataFrame) -> dict[str, Any]:
        Xd = build_fe_matrix(df_d, ["segment"], [df_d["is_whale"].to_numpy(), df_d["log_vol"].to_numpy()])
        yd = df_d["y_disp"].to_numpy()
        cld = df_d["cluster"].to_numpy()
        bl, sel, pl_ = wls_cr1(yd * 100.0, Xd, np.ones(df_d.height), cld)
        def _nll(th: np.ndarray) -> float:
            z = np.clip(Xd @ th, -30, 30)
            return float(np.sum(np.logaddexp(0, z) - yd * z))
        def _gr(th: np.ndarray) -> np.ndarray:
            z = np.clip(Xd @ th, -30, 30)
            return Xd.T @ (1.0 / (1.0 + np.exp(-z)) - yd)
        rlog = optimize.minimize(_nll, np.zeros(Xd.shape[1]), jac=_gr, method="BFGS")
        th = rlog.x
        pr = 1.0 / (1.0 + np.exp(-np.clip(Xd @ th, -30, 30)))
        H_inv = np.linalg.pinv((Xd * (pr * (1.0 - pr))[:, None]).T @ Xd)
        sc = Xd * (yd - pr)[:, None]
        _, gi = np.unique(cld, return_inverse=True)
        Gg = int(gi.max()) + 1
        meat_l = np.zeros((Xd.shape[1], Xd.shape[1]))
        for g in range(Gg):
            sg = sc[gi == g].sum(axis=0)
            meat_l += np.outer(sg, sg)
        vc_l = (Gg / max(1, Gg - 1)) * (H_inv @ meat_l @ H_inv)
        se_log = np.sqrt(np.maximum(0.0, np.diag(vc_l)))
        p_log_w = float(2.0 * stats.norm.sf(abs(th[1] / se_log[1]))) if se_log[1] > 0 else 1.0
        p_log_v = float(2.0 * stats.norm.sf(abs(th[2] / se_log[2]))) if se_log[2] > 0 else 1.0
        return {
            "n_obs": df_d.height,
            "n_clusters": Gg,
            "n_disputed": int(yd.sum()),
            "lpm_whale_pp": {"coef_pp": round(float(bl[1]), 2), "se": round(float(sel[1]), 2), "p": round(float(pl_[1]), 4)},
            "lpm_logvol_pp": {"coef_pp": round(float(bl[2]), 3), "se": round(float(sel[2]), 3), "p": round(float(pl_[2]), 4)},
            "logit_whale_beta": round(float(th[1]), 3),
            "logit_whale_se": round(float(se_log[1]), 3),
            "logit_whale_or": round(float(np.exp(th[1])), 2),
            "logit_whale_p": round(p_log_w, 4),
            "logit_logvol_beta": round(float(th[2]), 3),
            "logit_logvol_se": round(float(se_log[2]), 3),
            "logit_logvol_p": round(p_log_v, 4),
        }

    disp_reg_all = _fit_disp_models(own_all_pos)
    disp_reg_resolved = _fit_disp_models(own_all_pos.filter(pl.col("resolved")))
    disp_reg_no_tiny = _fit_disp_models(own_all_pos.filter(pl.col("resolved") & (pl.col("cl_props") >= 10)))
    b_dlpm = [0.0, disp_reg_all["lpm_whale_pp"]["coef_pp"]]
    se_dlpm = [0.0, disp_reg_all["lpm_whale_pp"]["se"]]
    p_dlpm = [0.0, disp_reg_all["lpm_whale_pp"]["p"]]
    whale_or = disp_reg_all["logit_whale_or"]

    # Strict Pre-Proposal Inventory Audit on ALL unique overturned own-proposal markets (unfiltered rec_all, exact Settle join, average-cost basis!)
    ov = (
        d.filter(pl.col("is_trading_proposer") & pl.col("overturned") & (pl.col("trader_buy_cost") > 0))
        .unique(subset=["cluster", "qid"], keep="first")
    )
    qid_info: dict[tuple[str, str], list[tuple[str, str, str]]] = {}
    for r in rec_all.select(["cluster", "qid", "cid", "winner", "segment"]).unique().to_dicts():
        qid_info.setdefault((r["cluster"], r["qid"]), []).append(
            (r["cid"].lower(), str(r["winner"] or "").strip().lower(), r["segment"])
        )
    cl_total_props = {c["name"]: sum(lb_map.get(p.lower(), (0, 0, 0))[1] for p in c["proposers"]) for c in cfg["clusters"]}

    buckets: dict[str, list[dict[str, Any]]] = {
        "too_early": [], "true_self_serving": [], "held_winning_mistake": [], "post_only": [], "tie_or_other": []
    }
    for r in ov.to_dicts():
        cl, qid, pts, pp, sp = r["cluster"], r["qid"], int(r["ts"]), r["price"], r["settled_price"]
        cinfo = qid_info.get((cl, qid), [])
        if not cinfo:
            continue
        cids = {x[0] for x in cinfo}
        winner = cinfo[0][1]
        seg = cinfo[0][2]
        # Exact average-cost basis pre-proposal inventory (ts <= pts)
        win_b_sh = win_b_usd = win_s_sh = 0.0
        lose_b_sh = lose_b_usd = lose_s_sh = 0.0
        post_win_usd = 0.0
        for w in cl_wallets.get(cl, []):
            tdf = tapes_cache.get(w)
            if tdf is None or tdf.height == 0:
                continue
            for t in tdf.filter(pl.col("cid").str.to_lowercase().is_in(list(cids))).to_dicts():
                is_win = str(t["outcome"]).strip().lower() == winner
                sh = float(t["size"]); usd = sh * float(t["price"])
                if int(t["ts"]) <= pts:
                    if t["side"] == "BUY":
                        if is_win: win_b_sh += sh; win_b_usd += usd
                        else: lose_b_sh += sh; lose_b_usd += usd
                    else:
                        if is_win: win_s_sh += sh
                        else: lose_s_sh += sh
                elif t["side"] == "BUY" and is_win:
                    post_win_usd += usd

        win_net_sh = max(0.0, win_b_sh - win_s_sh)
        lose_net_sh = max(0.0, lose_b_sh - lose_s_sh)
        win_avg_p = win_b_usd / win_b_sh if win_b_sh > 0 else 0.0
        lose_avg_p = lose_b_usd / lose_b_sh if lose_b_sh > 0 else 0.0
        win_cost_basis = win_net_sh * win_avg_p
        lose_cost_basis = lose_net_sh * lose_avg_p

        item = {
            "cluster": cl, "is_whale": cl_total_props.get(cl, 0) < 5000, "segment": seg,
            "qid": qid, "title": r["title"], "pp": pp, "sp": sp,
            "win_sh": round(win_net_sh, 2), "lose_sh": round(lose_net_sh, 2),
            "win_cost": round(win_cost_basis, 2), "lose_cost": round(lose_cost_basis, 2),
            "total_cost": round(win_cost_basis + lose_cost_basis, 2),
            "post_win_cost": round(post_win_usd, 2),
        }
        if sp is not None and sp < -1e10:
            buckets["too_early"].append(item)
        elif sp is not None and abs(sp - 0.5) < 0.01:
            buckets["tie_or_other"].append(item)
        elif pp in (0.0, 1.0) and sp in (0.0, 1.0) and pp != sp:
            if lose_net_sh > win_net_sh and lose_cost_basis > 1.0:
                buckets["true_self_serving"].append(item)
            elif win_net_sh > lose_net_sh and win_cost_basis > 1.0:
                buckets["held_winning_mistake"].append(item)
            else:
                buckets["post_only"].append(item)
        else:
            buckets["tie_or_other"].append(item)

    def _err_profile(items: list[dict[str, Any]], cost_key: str) -> dict[str, Any]:
        wh = [x for x in items if x["is_whale"]]
        ind = [x for x in items if not x["is_whale"]]
        seg_counts: dict[str, int] = defaultdict(int)
        for x in items:
            seg_counts[x["segment"]] += 1
        costs = [x[cost_key] for x in items]
        return {
            "n_total": len(items),
            "n_whale": len(wh), "pct_whale": round(len(wh) / max(1, len(items)) * 100, 1),
            "n_ind": len(ind), "pct_ind": round(len(ind) / max(1, len(items)) * 100, 1),
            "total_cost_usd": round(sum(costs), 2),
            "med_cost_usd": round(float(np.median(costs)), 2) if costs else 0.0,
            "total_shares": round(sum(x["lose_sh"] if cost_key == "lose_cost" else x["win_sh"] for x in items), 2),
            "by_segment": dict(sorted(seg_counts.items(), key=lambda kv: -kv[1])),
            "top8": sorted(items, key=lambda x: -x[cost_key])[:8],
        }

    # Fisher exact test: Whale share in Self-Serving vs Self-Harming!
    ss_wh = sum(1 for x in buckets["true_self_serving"] if x["is_whale"])
    ss_in = len(buckets["true_self_serving"]) - ss_wh
    sh_wh = sum(1 for x in buckets["held_winning_mistake"] if x["is_whale"])
    sh_in = len(buckets["held_winning_mistake"]) - sh_wh
    _, fisher_ss_vs_sh_p = stats.fisher_exact([[ss_wh, ss_in], [sh_wh, sh_in]])

    # Exact Table 2 summary p50 values
    t2_all_pre_p50 = round(float(own_res.filter(pl.col("dt_s") <= 0)["avg_buy_p"].median()), 4)
    t2_all_own_p50 = round(float(own_res["avg_buy_p"].median()), 4)

    # Wider pre-proposal windows & Own vs. Other (CF) decomposition for the 32 Industrial Trading Clusters (>=5k props)
    ind_cluster_names = sorted({
        c["name"] for c in cfg["clusters"]
        if sum(lb_map.get(p.lower(), (0, 0, 0))[1] for p in c["proposers"]) >= 5000
    })
    rec_ind = rec.filter(pl.col("cluster").is_in(ind_cluster_names))
    def _wider_windows(df_w: pl.DataFrame) -> list[dict[str, Any]]:
        rows_w: list[dict[str, Any]] = []
        for wlbl, lo_s, hi_s in [
            ("[-60s, 0s]", -60, 0),
            ("[-5m, 0s]", -300, 0),
            ("[-15m, 0s]", -900, 0),
            ("[-1h, 0s]", -3600, 0),
            ("All Pre (<=0s)", -10**9, 0),
            ("All Resolved MOOV2", -10**9, 10**9),
        ]:
            o_sub = df_w.filter(pl.col("own_prop1") & (pl.col("dt_s") >= lo_s) & (pl.col("dt_s") <= hi_s))
            c_sub = df_w.filter((~pl.col("own_prop1")) & (pl.col("dt_s") >= lo_s) & (pl.col("dt_s") <= hi_s))
            own_v_w = float(o_sub["buy_cost"].sum()); own_p_w = float(o_sub["gross_pnl"].sum())
            cf_v_w = float(c_sub["buy_cost"].sum()); cf_p_w = float(c_sub["gross_pnl"].sum())
            rows_w.append({
                "window": wlbl,
                "own_n": o_sub.height, "own_vol_usd": round(own_v_w, 2), "own_pnl_usd": round(own_p_w, 2),
                "own_roi_bps": round(own_p_w / own_v_w * 1e4, 1) if own_v_w > 0 else 0.0,
                "cf_n": c_sub.height, "cf_vol_usd": round(cf_v_w, 2), "cf_pnl_usd": round(cf_p_w, 2),
                "cf_roi_bps": round(cf_p_w / cf_v_w * 1e4, 1) if cf_v_w > 0 else 0.0,
                "total_pnl_usd": round(own_p_w + cf_p_w, 2),
            })
        return rows_w

    wider_windows_ind = _wider_windows(rec_ind)
    wider_windows_all = _wider_windows(rec)

    # Exact GroyperFS overturned count from fixed disp_audit
    groyper_ov = int(d.filter((pl.col("cluster") == "GroyperFinancialServices") & pl.col("overturned")).height)
    n_zero_own_clusters = len(cfg["clusters"]) - int(own_res["cluster"].n_unique())

    # ------------------------------------------------------------------
    # 7. Exact Net Oracle Economics: Bond Slashes, Upheld Bonuses, Proposal Win Rates & Polygon PGA Gas Wars
    # ------------------------------------------------------------------
    zero_addr = "0x" + "0" * 40
    parts_dir = DATA / "moov2_parts"
    s_disp_all = pl.concat([
        pl.read_parquet(f, columns=["qid", "ts", "proposer", "disputer", "price", "payout"]).filter(pl.col("disputer") != zero_addr)
        for f in sorted(parts_dir.glob("settle_*.parquet"))
    ]).rename({"ts": "settle_ts", "price": "settle_price"}).sort("settle_ts")
    disp_all = pl.read_parquet(DATA / "moov2_all_disputes.parquet").rename({"ts": "disp_ts", "price": "prop_price"}).sort("disp_ts")
    dj = disp_all.join_asof(
        s_disp_all.select(["qid", "proposer", "disputer", "settle_ts", "settle_price", "payout"]),
        left_on="disp_ts", right_on="settle_ts", by=["qid", "proposer", "disputer"], strategy="forward",
    ).with_columns(
        pl.when(pl.col("payout") == 625.0).then(500.0)
        .when(pl.col("payout") == 1000.0).then(750.0)
        .when(pl.col("payout") == 4000.0).then(2750.0)
        .when(pl.col("payout") == 400.0).then(350.0)
        .otherwise(500.0).alias("bond"),
        (pl.col("proposer").str.to_lowercase() == pl.col("disputer").str.to_lowercase()).alias("self_disp"),
        pl.when(pl.col("settle_ts").is_null()).then(pl.lit("UNSETTLED"))
        .when(pl.col("settle_price") < -1e10).then(pl.lit("TOO_EARLY"))
        .when((pl.col("settle_price") - pl.col("prop_price")).abs() < 1e-6).then(pl.lit("UPHELD"))
        .otherwise(pl.lit("OVERTURNED")).alias("kind"),
        pl.col("proposer").str.to_lowercase().replace_strict(p2cl, default=pl.col("proposer").str.to_lowercase()).alias("entity"),
    ).with_columns(
        pl.when(pl.col("kind").is_in(["OVERTURNED", "TOO_EARLY"]) & (~pl.col("self_disp"))).then(pl.col("bond"))
        .when(pl.col("self_disp")).then(2.0 * pl.col("bond") - pl.col("payout"))
        .otherwise(0.0).alias("slash_loss"),
        pl.when((pl.col("kind") == "UPHELD") & (~pl.col("self_disp"))).then(pl.col("payout") - pl.col("bond"))
        .otherwise(0.0).alias("upheld_bonus"),
    )
    e_bond = dj.group_by("entity").agg(
        n_disp=pl.len(),
        n_ov=(pl.col("kind") == "OVERTURNED").sum(),
        n_te=(pl.col("kind") == "TOO_EARLY").sum(),
        n_upheld=((pl.col("kind") == "UPHELD") & (~pl.col("self_disp"))).sum(),
        n_self=pl.col("self_disp").sum(),
        slash_usd=pl.col("slash_loss").sum(),
        bonus_usd=pl.col("upheld_bonus").sum(),
    )

    pga_p = DATA / "polygon_pga_summary.json"
    pga_tx_p = DATA / "polygon_pga_txs.parquet"
    pga_sum = json.loads(pga_p.read_text()) if pga_p.exists() else {}
    mean_gas_usd_pp = float(pga_sum.get("per_proposal_gas_burn", {}).get("total_incl_reverts_usd_mean", 0.0))
    cl_gas_rate: dict[str, float] = {}
    cl_pga_wr: dict[str, float] = {}
    if pga_tx_p.exists():
        ptx = pl.read_parquet(pga_tx_p).filter(pl.col("tx_kind").is_in(["WIN_PROPOSE", "REV_PROPOSE"]))
        for r in ptx.group_by("cluster").agg(
            wtx=(pl.col("tx_kind") == "WIN_PROPOSE").sum(),
            rtx=(pl.col("tx_kind") == "REV_PROPOSE").sum(),
            wprops=pl.col("n_prop_logs").sum(),
            tusd=pl.col("usd_cost").sum(),
        ).to_dicts():
            if r["wprops"] >= 8:
                cl_gas_rate[r["cluster"]] = float(r["tusd"] / r["wprops"])
            if r["wtx"] + r["rtx"] >= 5:
                cl_pga_wr[r["cluster"]] = round(float(100.0 * r["wtx"] / (r["wtx"] + r["rtx"])), 1)

    e_econ = (
        lb.with_columns(
            pl.col("proposer").str.to_lowercase().replace_strict(p2cl, default=pl.col("proposer").str.to_lowercase()).alias("entity"),
            pl.col("proposer").str.to_lowercase().is_in(list(pt_props)).alias("is_pt"),
        )
        .group_by("entity")
        .agg(n_props=pl.col("n_props").sum(), gross_rew=pl.col("gross_reward_usd").sum(), is_pt=pl.col("is_pt").any())
        .join(e_bond, on="entity", how="left")
        .fill_null(0)
        .with_columns(
            pl.when(pl.col("is_pt") & (pl.col("n_props") >= 5000)).then(pl.lit("pt_ind"))
            .when((~pl.col("is_pt")) & (pl.col("n_props") >= 5000)).then(pl.lit("nt_ind"))
            .when(pl.col("is_pt")).then(pl.lit("pt_small"))
            .otherwise(pl.lit("nt_small")).alias("arch"),
            ((pl.col("n_props") - pl.col("n_ov") - pl.col("n_te")) / pl.col("n_props") * 100.0).alias("prop_wr_pct"),
            (pl.col("gross_rew") - pl.col("slash_usd") + pl.col("bonus_usd")).alias("net_pre_gas_usd"),
        )
    )
    # Assign per-entity gas burn using measured cluster rate when available (>=8 sampled props), else ecosystem mean
    e_econ_rows = []
    for r in e_econ.to_dicts():
        g_rate = cl_gas_rate.get(r["entity"], mean_gas_usd_pp)
        est_gas = r["n_props"] * g_rate
        r["gas_usd_per_prop"] = round(g_rate, 4)
        r["est_gas_usd"] = round(est_gas, 2)
        r["est_net_oracle_pnl_usd"] = round(r["net_pre_gas_usd"] - est_gas, 2)
        r["pga_tx_wr_pct"] = cl_pga_wr.get(r["entity"])
        r["prop_wr_pct"] = round(float(r["prop_wr_pct"]), 3)
        e_econ_rows.append(r)
    e_econ_df = pl.DataFrame(e_econ_rows)

    arch_econ = {}
    for a in ["pt_ind", "nt_ind", "nt_small", "pt_small"]:
        sub = e_econ_df.filter(pl.col("arch") == a)
        props_s = int(sub["n_props"].sum())
        gross_s = float(sub["gross_rew"].sum())
        slash_s = float(sub["slash_usd"].sum())
        bonus_s = float(sub["bonus_usd"].sum())
        ov_s = int(sub["n_ov"].sum()); te_s = int(sub["n_te"].sum())
        gas_s = props_s * mean_gas_usd_pp
        arch_econ[a] = {
            "n_entities": sub.height,
            "n_props": props_s,
            "prop_wr_pct": round((props_s - ov_s - te_s) / props_s * 100.0, 3) if props_s else 0.0,
            "gross_rew_usd": round(gross_s, 2),
            "slash_loss_usd": round(slash_s, 2),
            "slash_pct_of_gross": round(100.0 * slash_s / gross_s, 1) if gross_s else 0.0,
            "upheld_bonus_usd": round(bonus_s, 2),
            "net_pre_gas_usd": round(gross_s - slash_s + bonus_s, 2),
            "est_gas_usd_at_eco_mean": round(gas_s, 2),
            "est_net_oracle_pnl_usd": round(gross_s - slash_s + bonus_s - gas_s, 2),
        }

    tot_gross_all = float(e_econ_df["gross_rew"].sum())
    tot_slash_all = float(e_econ_df["slash_usd"].sum())
    tot_bonus_all = float(e_econ_df["bonus_usd"].sum())
    tot_props_all_e = int(e_econ_df["n_props"].sum())
    tot_gas_all = tot_props_all_e * mean_gas_usd_pp
    pt_sub = e_econ_df.filter(pl.col("is_pt"))
    pt_gas_all = int(pt_sub["n_props"].sum()) * mean_gas_usd_pp

    oracle_net_economics = {
        "ecosystem_all_529": {
            "n_props": tot_props_all_e,
            "prop_wr_pct": round((tot_props_all_e - int(e_econ_df["n_ov"].sum()) - int(e_econ_df["n_te"].sum())) / tot_props_all_e * 100.0, 3),
            "gross_rew_usd": round(tot_gross_all, 2),
            "slash_loss_usd": round(tot_slash_all, 2),
            "upheld_bonus_usd": round(tot_bonus_all, 2),
            "net_pre_gas_usd": round(tot_gross_all - tot_slash_all + tot_bonus_all, 2),
            "est_pga_gas_usd": round(tot_gas_all, 2),
            "est_net_oracle_pnl_usd": round(tot_gross_all - tot_slash_all + tot_bonus_all - tot_gas_all, 2),
        },
        "trading_proposers_300": {
            "n_props": int(pt_sub["n_props"].sum()),
            "prop_wr_pct": round((int(pt_sub["n_props"].sum()) - int(pt_sub["n_ov"].sum()) - int(pt_sub["n_te"].sum())) / int(pt_sub["n_props"].sum()) * 100.0, 3),
            "gross_rew_usd": round(float(pt_sub["gross_rew"].sum()), 2),
            "slash_loss_usd": round(float(pt_sub["slash_usd"].sum()), 2),
            "upheld_bonus_usd": round(float(pt_sub["bonus_usd"].sum()), 2),
            "net_pre_gas_usd": round(float(pt_sub["net_pre_gas_usd"].sum()), 2),
            "est_pga_gas_usd": round(pt_gas_all, 2),
            "est_net_oracle_pnl_usd": round(float(pt_sub["net_pre_gas_usd"].sum()) - pt_gas_all, 2),
        },
        "by_archetype": arch_econ,
        "by_entity_top30": sorted(e_econ_rows, key=lambda x: x["gross_rew"], reverse=True)[:30],
        "by_cluster_map": {r["entity"]: r for r in e_econ_rows if r["is_pt"]},
    }

    out = {
        "table1_exact": table1_exact,
        "table2_p50_exact": {"all_pre_p50": t2_all_pre_p50, "all_own_p50": t2_all_own_p50},
        "industrial_wider_windows_own_vs_cf": {
            "n_industrial_clusters": len(ind_cluster_names),
            "windows": wider_windows_ind,
        },
        "all_linked_wider_windows_own_vs_cf": {
            "n_clusters_total": len(cfg["clusters"]),
            "windows": wider_windows_all,
        },
        "groyper_overturned_exact": groyper_ov,
        "n_unresolved_own_positions": int(rec_all.filter(pl.col("own_prop1") & (~pl.col("resolved"))).height),
        "n_zero_own_clusters": n_zero_own_clusters,
        "qid_exact_match_share_pct": qid_share_pct,
        "fe_regressions_300s": {
            "n_obs": did300.height, "n_clusters": int(did300["cluster"].n_unique()),
            "pooled_vw": {"coef_bps": round(float(b_pool[1]), 1), "se": round(float(se_pool[1]), 1), "p": round(float(p_pool[1]), 4)},
            "cluster_fe": {"coef_bps": round(float(b_cfe[1]), 1), "se": round(float(se_cfe[1]), 1), "p": round(float(p_cfe[1]), 4)},
            "full_fe": {"coef_bps": round(float(b_full[1]), 1), "se": round(float(se_full[1]), 1), "p": round(float(p_full[1]), 4)},
            "did_2x2_own_x_pre": {"coef_bps": round(float(b_2x2[3]), 1), "se": round(float(se_2x2[3]), 1), "p": round(float(p_2x2[3]), 4)},
            "timing_pre_pp_full_fe": {"coef_pp": round(float(b_tim[1]), 1), "se": round(float(se_tim[1]), 1), "p": round(float(p_tim[1]), 4)},
            "pre60_pooled_vw": {"coef_bps": round(float(b6_pool[1]), 1), "se": round(float(se6_pool[1]), 1), "p": round(float(p6_pool[1]), 4)},
            "pre60_full_fe": {"coef_bps": round(float(b6_full[1]), 1), "se": round(float(se6_full[1]), 1), "p": round(float(p6_full[1]), 4)},
            "qid_only_own_roi": round(float(q_own["gross_pnl"].sum() / q_own["buy_cost"].sum() * 1e4), 1),
            "qid_only_oth_roi": round(float(q_oth["gross_pnl"].sum() / q_oth["buy_cost"].sum() * 1e4), 1),
            "qid_only_full_fe": {"n_obs": did300_qid.height, "coef_bps": round(float(b_qid[1]), 1), "se": round(float(se_qid[1]), 1), "p": round(float(p_qid[1]), 4)},
            "unweighted_full_fe": {"coef_bps": round(float(b_unw[1]), 1), "se": round(float(se_unw[1]), 1), "p": round(float(p_unw[1]), 4)},
            "capped_p99_full_fe": {"coef_bps": round(float(b_cap[1]), 1), "se": round(float(se_cap[1]), 1), "p": round(float(p_cap[1]), 4)},
            "tier1_only_full_fe": {"n_obs": did300_t1.height, "n_clusters": int(did300_t1["cluster"].n_unique()), "coef_bps": round(float(b_t1[1]), 1), "se": round(float(se_t1[1]), 1), "p": round(float(p_t1[1]), 4)},
        },
        "within_market_fe_300s": {
            "n_shared_markets": len(shared_cids),
            "n_obs": wm.height,
            "n_clusters": int(wm["cluster"].n_unique()),
            "market_fe_twoway_wls": {"coef_bps": round(beta_mfe, 1), "se_twoway": round(se_mfe_tw, 1), "p_twoway": round(p_mfe_tw, 4)},
            "own_med_dt_s": round(float(wm_own["dt_s"].median()), 1),
            "oth_med_dt_s": round(float(wm_oth["dt_s"].median()), 1),
            "own_pre_pct": round(float((wm_own["dt_s"] <= 0).mean() * 100), 1),
            "oth_pre_pct": round(float((wm_oth["dt_s"] <= 0).mean() * 100), 1),
            "paired_dt_wilcoxon_p": float(w_dt_p),
            "own_vw_roi_bps": round(wm_own_roi, 1),
            "oth_vw_roi_bps": round(wm_oth_roi, 1),
            "roi_diff_bps": round(wm_own_roi - wm_oth_roi, 1),
            "vw_roi_market_boot_p": round(wm_vw_boot_p, 4),
            "paired_roi_wilcoxon_p": round(float(w_roi_p), 4),
        },
        "cluster_bootstrap": {
            "did_300s": did300_boot,
            "cliff_pre60_vs_post15": cliff_boot,
            "cliff_within_cluster_wilcoxon_n": cl_both.height,
            "cliff_within_cluster_wilcoxon_p": round(float(cliff_wilcox_p), 4),
        },
        "cluster_unconditional_timing": cl_timing,
        "tape_291_clean": {
            "n_wallets": len(linked_wallets),
            "total_fills": tot_fills_291,
            "usd_all": round(usd_all_291, 2),
            "shares_all": round(sh_all_291, 2),
            "usd_ge95": round(usd_95_291, 2),
            "pct_usd_ge95": round(usd_95_291 / usd_all_291 * 100, 1),
            "shares_ge95": round(sh_95_291, 2),
            "usd_ge99": round(usd_99_291, 2),
            "pct_usd_ge99": round(usd_99_291 / usd_all_291 * 100, 1),
            "shares_ge99": round(sh_99_291, 2),
        },
        "fill_level_own_resolved": {
            "total_fills": int(sum(v[0] for v in fill_bk.values())),
            "buckets": {
                k: {"n": int(v[0]), "vol": round(v[1], 2), "pnl": round(v[2], 2), "roi_bps": round(v[2] / v[1] * 1e4, 1) if v[1] else 0.0}
                for k, v in fill_bk.items()
            },
            "pre60_total_fills": int(fill_bk["PRE_-60_-6S"][0] + fill_bk["PRE_-5_0S"][0]),
            "pre60_total_vol": round(fill_bk["PRE_-60_-6S"][1] + fill_bk["PRE_-5_0S"][1], 2),
            "pre60_total_pnl": round(fill_bk["PRE_-60_-6S"][2] + fill_bk["PRE_-5_0S"][2], 2),
            "months_below_5300": sum(1 for v in fill_ym_pre60.values() if v < 5300),
            "n_months": len(fill_ym_pre60),
        },
        "settlement_lag_sensitivity": lag_sensitivity,
        "trader_first_event_study": {
            "n_clusters_with_trades": tf_df.height,
            "trader_first_n": int(tf_df.filter(pl.col("lag_days") > 7).height),
            "trader_first_pct": round(float((tf_df["lag_days"] > 7).mean() * 100), 1),
            "simultaneous_n": int(tf_df.filter(pl.col("lag_days").abs() <= 7).height),
            "proposer_first_n": int(tf_df.filter(pl.col("lag_days") < -7).height),
            "med_lag_days": round(float(tf_df["lag_days"].median()), 1),
            "pre_ge10k_n": int(tf_df.filter(pl.col("pre_usd") >= 10000).height),
            "pre_ge10k_pct": round(float((tf_df["pre_usd"] >= 10000).mean() * 100), 1),
            "ind_trader_first_n": int(tf_ind.filter(pl.col("lag_days") > 7).height),
            "ind_n": tf_ind.height,
            "ind_trader_first_pct": round(float((tf_ind["lag_days"] > 7).mean() * 100), 1),
            "ind_med_lag_days": round(float(tf_ind["lag_days"].median()), 1),
            "med_post_pre_30d_mult": round(med_mult_30d, 2),
        },
        "capital_velocity": {
            "own_med_vol_all": round(float(own_res["vol"].median()), 1),
            "cf_med_vol_all": round(float(cf_res["vol"].median()), 1),
            "own_med_vol_pos": round(float(own_vpos["vol"].median()), 1),
            "cf_med_vol_pos": round(float(cf_vpos["vol"].median()), 1),
            "own_uniq_cid_med_vol": round(float(own_uniq_v), 1),
            "cf_uniq_cid_med_vol": round(float(cf_uniq_v), 1),
            "own_hold_to_redemption_pct": round(float((own_res["sell_proc"] == 0).mean() * 100), 1),
            "cf_hold_to_redemption_pct": round(float((cf_res["sell_proc"] == 0).mean() * 100), 1),
        },
        "same_block_exact": sb_by_cl,
        "gas_audit": gas_audit,
        "oracle_net_economics": oracle_net_economics,
        "disputes": {
            "by_address_archetype": arch_addr,
            "by_entity_archetype": arch_ent,
            "entity_boot_95ci": ent_boot_ci,
            "sensitivity": dispute_sens,
            "controlled_lpm_whale_pp": {"coef_pp": round(float(b_dlpm[1]), 2), "se": round(float(se_dlpm[1]), 2), "p": round(float(p_dlpm[1]), 4)},
            "controlled_logit_whale_or": round(whale_or, 2),
            "controlled_reg_full": disp_reg_all,
            "controlled_reg_resolved_only": disp_reg_resolved,
            "controlled_reg_resolved_excl_tiny": disp_reg_no_tiny,
            "n_unique_overturned_own": ov.height,
            "strict_inventory_audit": {
                "too_early": {
                    **_err_profile(buckets["too_early"], "total_cost"),
                    "win_cost_usd": round(sum(x["win_cost"] for x in buckets["too_early"]), 2),
                    "lose_cost_usd": round(sum(x["lose_cost"] for x in buckets["too_early"]), 2),
                    "n_with_lose_cost": sum(1 for x in buckets["too_early"] if x["lose_cost"] > 1.0),
                },
                "true_self_serving": _err_profile(buckets["true_self_serving"], "lose_cost"),
                "held_winning_mistake": _err_profile(buckets["held_winning_mistake"], "win_cost"),
                "post_only": {"n_total": len(buckets["post_only"])},
                "tie_or_other": {"n_total": len(buckets["tie_or_other"])},
                "fisher_whale_share_ss_vs_sh_p": float(fisher_ss_vs_sh_p),
            },
        },
    }
    (DATA / "statistical_tests_summary.json").write_text(json.dumps(out, indent=2))
    print("Wrote canonical data/statistical_tests_summary.json!")
    print("FE Regressions (300s):", json.dumps(out["fe_regressions_300s"], indent=2))
    print("Within-Market FE:", json.dumps(out["within_market_fe_300s"], indent=2))
    print("Dispute Strict Audit (SS vs SH vs TOO_EARLY):")
    sa = out["disputes"]["strict_inventory_audit"]
    for k in ["true_self_serving", "held_winning_mistake", "too_early"]:
        v = sa[k]
        print(f"  {k:22s}: N={v['n_total']:3d} | Whale={v['n_whale']} ({v['pct_whale']}%) vs Ind={v['n_ind']} ({v['pct_ind']}%) | cost=${v['total_cost_usd']:,.0f} (med=${v['med_cost_usd']:,.0f}) | segs={v['by_segment']}")
    print(f"  Fisher exact p (Whale share Self-Serving vs Self-Harming): {sa['fisher_whale_share_ss_vs_sh_p']:.3e}")
    print("Controlled Dispute LPM & Logit:", out["disputes"]["controlled_lpm_whale_pp"], "OR=", out["disputes"]["controlled_logit_whale_or"])
    print("Gas Audit:", gas_audit)


if __name__ == "__main__":
    main()
