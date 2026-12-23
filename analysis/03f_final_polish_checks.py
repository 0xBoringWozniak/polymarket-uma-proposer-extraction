"""Stage 3f: Final precision checks from the 3-agent internal review panel.

Computes:
1. Exact reconciliation of 68 vs 104 binary overturns & 44,455 vs 45,036 pre-prop counts.
2. Exact 1-to-1 Pre-V2 vs Post-V2 within-category dispute counts (summing to 1,177 + 3,459 = 4,636).
3. Table 11 (RQ4) robustness: excl. GroyperFS, HeldPostOnly placebo, qid-exact w/ Cat FE,
   and cluster-level Rademacher score bootstrap p-values.
4. Table 5 / A.2 additions: N=110 shared-market [-60s,0s] bootstrap p-value, Low-Freq [-1h,0s]
   Full FE, Post-V2 capped-p99 Full FE, and one-sided upper TOST (+50 bps).
5. Non-circular Channel-3 validation strictly on 46 CREATE2 pairs at fan-in<=5 and <=15.
6. Marquee industrial (>=5k props) cluster stats for Table 6, Fig 2a, and Fig 3b
   (eliminating all <5k personal handles from main text/figures/tables).
"""
import datetime as dt
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PARTS = DATA / "moov2_parts"


def add_title_cat(df: pl.DataFrame, col: str = "title") -> pl.DataFrame:
    return df.with_columns(pl.col(col).fill_null("").str.to_lowercase().alias("_tl")).with_columns(
        pl.when(pl.col("_tl").str.contains(r"bitcoin|\bbtc\b|ethereum|\beth\b|solana|\bsol\b|\bxrp\b|dogecoin|crypto|\bfdv\b|memecoin|airdrop|hyperliquid|\bbnb\b|\bsui\b|chainlink|uniswap"))
        .then(pl.lit("Crypto"))
        .when(pl.col("_tl").str.contains(r" vs\.? |spread:|o/u |over/under|\bnba\b|\bnfl\b|\bnhl\b|\bmlb\b|\bufc\b|\batp\b|\bwta\b|premier league|champions league|la liga|serie a|bundesliga|ligue 1|\bncaa\b|counter-strike|\bcs2\b|dota|valorant|esports|touchdown|rebounds|assists|game [1-7]|map [1-5]|set [1-5]|round [1-5]|bo3|bo5|tennis|soccer|football|basketball|baseball|hockey|cricket|\bfc\b|win on 202"))
        .then(pl.lit("Sports / Esports"))
        .when(pl.col("_tl").str.contains(r"temperature|highest temp|lowest temp|rainfall|snowfall|hurricane|weather|°f|°c|precipitation"))
        .then(pl.lit("Weather"))
        .when(pl.col("_tl").str.contains(r"federal reserve|\bfomc\b|\bfed\b|interest rate|\bcpi\b|inflation|\bgdp\b|unemployment|payroll|s&p 500|nasdaq|\bnvda\b|\baapl\b|\btsla\b|\bmsft\b|\bamzn\b|earnings|\beps\b|close above|close below|treasury|yield|recession|rate cut|basis points|crude|wti"))
        .then(pl.lit("Macro / KPI / Fin"))
        .when(pl.col("_tl").str.contains(r"trump|biden|election|senate|congress|president|prime minister|governor|democrat|republican|\bgop\b|ukraine|russia|china|iran|israel|gaza|hamas|houthi|tariff|\bnato\b|parliament|ceasefire|supreme court|cabinet|white house"))
        .then(pl.lit("Politics / Geo"))
        .when(pl.col("_tl").str.contains(r"tweet|x post|truth social|elon musk|youtube|spotify|oscar|grammy|emmy|box office|movie|album|netflix|rotten tomatoes|\bgta\b|tiktok|taylor swift|mrbeast|say ['\"]"))
        .then(pl.lit("Culture / Social"))
        .otherwise(pl.lit("Other / Niche"))
        .alias("tcat")
    ).drop("_tl")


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


def exact_fe_lpm_cells_wcb(
    df_in: pl.DataFrame, y_col: str, x_cols: list[str], fe_cols: list[str], cl_col: str = "cluster", B: int = 999
) -> dict[str, Any]:
    grp_cols = list(dict.fromkeys([cl_col, *fe_cols, *x_cols]))
    agg = df_in.group_by(grp_cols).agg(n=pl.len(), sy=pl.col(y_col).sum())
    y_cell = (agg["sy"] / agg["n"]).to_numpy() * 100.0
    xs = [agg[xc].to_numpy() for xc in x_cols]
    w_cell = agg["n"].to_numpy().astype(float)
    X_cell = build_fe_matrix(agg, fe_cols, xs)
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
    # Cluster score matrix S[g, k]
    S = np.zeros((G, K), dtype=float)
    for g in range(G):
        S[g] = scores[inv == g].sum(axis=0)
    meat = S.T @ S
    dof = (G / max(1, G - 1)) * ((N_tot - 1) / max(1, N_tot - K))
    vcov = dof * (XtX_inv @ meat @ XtX_inv)
    res_map = {}
    rng = np.random.default_rng(42)
    for idx_k, xc in enumerate(x_cols, start=1):
        b = float(beta[idx_k])
        se = float(np.sqrt(max(0.0, vcov[idx_k, idx_k])))
        tval = b / se if se > 0 else 0.0
        df = max(1, G - 1)
        pval = float(2.0 * stats.t.sf(abs(tval), df=df))
        tc = float(stats.t.ppf(0.975, df=df))
        # Fast Kline-Santos (2012) Rademacher cluster score bootstrap for H0: beta[idx_k]=0!
        # Score vector per cluster projected along e_k = XtX_inv[idx_k, :]
        g_proj = S @ XtX_inv[idx_k, :]  # length G
        # Center under null via unrestricted score (Kline-Santos wild score bootstrap)
        t_stars = np.empty(B, dtype=float)
        for bi in range(B):
            v = rng.choice([-1.0, 1.0], size=G)
            vg = v * g_proj
            num = vg.sum()
            den = np.sqrt(dof * np.sum((vg - vg.mean()) ** 2))
            t_stars[bi] = num / den if den > 0 else 0.0
        p_wcb = float(np.mean(np.abs(t_stars) >= abs(tval)))
        res_map[xc] = {
            "N": N_tot, "G": G,
            "coef_pp": round(b, 4), "se_cr1": round(se, 4),
            "ci95_pp": [round(b - tc * se, 4), round(b + tc * se, 4)],
            "tstat": round(tval, 2), "p_cr1": round(pval, 6), "p_wcb": round(p_wcb, 4),
        }
    return res_map


def main() -> None:
    out: dict[str, Any] = {}
    cfg = json.loads((DATA / "proposer_trader_clusters.json").read_text())
    lb = pl.read_parquet(DATA / "moov2_proposer_leaderboard.parquet")
    rec_all = pl.read_parquet(DATA / "reconciled_own_and_cf_positions.parquet")
    rec = rec_all.filter(pl.col("resolved"))
    disp_raw = pl.read_parquet(DATA / "moov2_all_disputes.parquet")
    d_aud = pl.read_parquet(DATA / "disputed_self_dealing_audit.parquet")
    ch2c = pl.read_parquet(DATA / "ch2c_crypto_proxy_census.parquet").filter(pl.col("has_trades"))
    erc20 = pl.read_parquet(DATA / "ch2_proposer_erc20_edges.parquet")
    sts = json.loads((DATA / "statistical_tests_summary.json").read_text())
    summ = json.loads((DATA / "final_reconciliation_summary.json").read_text())

    pt_props = {p.lower() for c in cfg["clusters"] for p in c["proposers"]}
    p2cl = {p.lower(): c["name"] for c in cfg["clusters"] for p in c["proposers"]}
    lb_map = {r["proposer"].lower(): (int(r["first_ts"]), int(r["n_props"]), float(r["gross_reward_usd"])) for r in lb.to_dicts()}
    cl_props_map = {c["name"]: sum(lb_map.get(p.lower(), (0, 0, 0.0))[1] for p in c["proposers"]) for c in cfg["clusters"]}
    v2_ts = int(dt.datetime(2026, 4, 28, 0, 0, 0, tzinfo=dt.timezone.utc).timestamp())

    # ------------------------------------------------------------------
    # 1. Exact 1-to-1 Pre-V2 vs Post-V2 within-category dispute counts (NO double counting!)
    # ------------------------------------------------------------------
    all_props = add_title_cat(pl.concat([
        pl.read_parquet(f, columns=["qid", "title", "ts", "proposer", "price"])
        for f in sorted(PARTS.glob("propose_*.parquet"))
    ]).with_columns(pl.col("proposer").str.to_lowercase()))
    disp_cat = add_title_cat(disp_raw.with_columns(
        pl.col("proposer").str.to_lowercase(),
        (pl.col("ts") >= v2_ts).alias("post_v2"),
    ))
    p_cat_v2 = all_props.with_columns((pl.col("ts") >= v2_ts).alias("post_v2")).group_by(["tcat", "post_v2"]).agg(n_props=pl.len())
    d_cat_v2 = disp_cat.group_by(["tcat", "post_v2"]).agg(n_disp=pl.len())
    cat_exact = (
        p_cat_v2.join(d_cat_v2, on=["tcat", "post_v2"], how="left").fill_null(0)
        .with_columns((pl.col("n_disp") / pl.col("n_props") * 100.0).round(4).alias("disp_pct"))
        .sort(["tcat", "post_v2"])
    )
    out["within_cat_exact_1to1"] = {
        "pre_v2_disp_sum": int(cat_exact.filter(~pl.col("post_v2"))["n_disp"].sum()),
        "post_v2_disp_sum": int(cat_exact.filter(pl.col("post_v2"))["n_disp"].sum()),
        "rows": cat_exact.to_dicts(),
    }

    # ------------------------------------------------------------------
    # 2. Exact Reconciliation of 68 vs 104 binary overturns & 44,455 vs 45,036!
    # ------------------------------------------------------------------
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
        pl.when(pl.col("settle_ts").is_null()).then(pl.lit("UNSETTLED"))
        .when(pl.col("settle_price") < -1e10).then(pl.lit("TOO_EARLY"))
        .when((pl.col("settle_price") - pl.col("prop_price")).abs() < 1e-6).then(pl.lit("UPHELD"))
        .otherwise(pl.lit("OVERTURNED")).alias("kind"),
        pl.col("proposer").replace_strict(p2cl, default=None).alias("cluster"),
    )
    # Inspect why 68 vs 104!
    # Compare rec_all.filter(own_prop1) vs rec_all (any_own_prop) vs d_aud!
    own_p1_pre_pos = rec_all.filter(pl.col("own_prop1") & (pl.col("dt_s") <= 0))
    own_p1_pre_res = rec.filter(pl.col("own_prop1") & (pl.col("dt_s") <= 0))
    own_any_pre_pos = rec_all.filter(pl.col("any_own_prop") & (pl.col("dt_s") <= 0))
    pos_flags = rec_all.filter(pl.col("own_prop1")).group_by(["qid", "cluster"]).agg(
        held_pre=(pl.col("dt_s") <= 0).any().cast(pl.Int8),
        held_any=pl.lit(1),
        held_pre_qid_exact=((pl.col("dt_s") <= 0) & (pl.col("match_kind") == "qid")).any().cast(pl.Int8),
    )
    # Check how many of d_aud's 104 binary overturned markets appear in pos_flags with held_pre=1 vs held_pre=0 vs missing!
    ov_own = d_aud.filter(pl.col("is_trading_proposer") & pl.col("overturned") & (pl.col("trader_buy_cost") > 0)).unique(subset=["cluster", "qid"], keep="first")
    ov_bin = ov_own.filter((pl.col("settled_price") > -1e10) & ((pl.col("settled_price") - 0.5).abs() >= 0.01) & (pl.col("price").is_in([0.0, 1.0])) & (pl.col("settled_price").is_in([0.0, 1.0])) & (pl.col("price") != pl.col("settled_price")))
    ov_bin_j = ov_bin.join(pos_flags, on=["qid", "cluster"], how="left")
    # Also check how many of ov_bin have own_prop1 vs only round-2 proposal (any_own_prop & ~own_prop1) or match_kind
    rec_any_flags = rec_all.filter(pl.col("any_own_prop")).group_by(["qid", "cluster"]).agg(
        any_own_pre=(pl.col("dt_s") <= 0).any(),
        has_own_prop1=pl.col("own_prop1").any(),
        min_dt=pl.col("dt_s").min(),
    )
    ov_bin_j2 = ov_bin_j.join(rec_any_flags, on=["qid", "cluster"], how="left")
    # Check why rec_all.filter(own_prop1) has 45,036 resolved pre positions vs 44,455 in lp!
    lp_qids = set(all_props.filter(pl.col("proposer").is_in(list(pt_props)))["qid"].to_list())
    pos_pre_uniq_qc = own_p1_pre_pos.select(["qid", "cluster"]).unique()
    pos_pre_in_lp = pos_pre_uniq_qc.filter(pl.col("qid").is_in(list(lp_qids)))
    # Check how many binary overturns in dj match held_pre=1 (via own_prop1 vs via any_own_prop!)
    disp_flags = dj.group_by(["qid", "proposer"]).agg(
        is_disp=pl.lit(1),
        is_ov=(pl.col("kind") == "OVERTURNED").any().cast(pl.Int8),
        is_ov_bin=(
            (pl.col("kind") == "OVERTURNED")
            & (pl.col("prop_price").is_in([0.0, 1.0]))
            & (pl.col("settle_price").is_in([0.0, 1.0]))
            & (pl.col("prop_price") != pl.col("settle_price"))
        ).any().cast(pl.Int8),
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
            pl.col("is_ov_bin").fill_null(0).cast(pl.Float64),
            pl.col("held_pre").fill_null(0).cast(pl.Float64),
            pl.col("held_any").fill_null(0).cast(pl.Float64),
            pl.col("held_pre_qid_exact").fill_null(0).cast(pl.Float64),
        )
        .with_columns(((pl.col("held_any") == 1) & (pl.col("held_pre") == 0)).cast(pl.Float64).alias("held_post_only"))
    )
    out["reconcile_68_vs_104"] = {
        "rec_resolved_own_prop1_pre_positions": own_p1_pre_res.height,
        "rec_all_own_prop1_pre_positions": own_p1_pre_pos.height,
        "rec_all_own_prop1_pre_unique_qid_cluster": pos_pre_uniq_qc.height,
        "lp_held_pre_rows": int((lp["held_pre"] == 1).sum()),
        "lp_held_pre_is_ov_sum": int(lp.filter(pl.col("held_pre") == 1)["is_ov"].sum()),
        "lp_held_pre_is_ov_bin_sum": int(lp.filter(pl.col("held_pre") == 1)["is_ov_bin"].sum()),
        "ov_bin_total_in_sec53": ov_bin.height,
        "ov_bin_with_own_prop1_held_pre1": int(ov_bin_j2.filter(pl.col("held_pre") == 1).height),
        "ov_bin_with_own_prop1_held_pre0": int(ov_bin_j2.filter(pl.col("held_pre") == 0).height),
        "ov_bin_missing_own_prop1_but_any_own_prop": int(ov_bin_j2.filter(pl.col("held_pre").is_null() & (pl.col("any_own_pre") == True)).height),
        "ov_bin_missing_rec_all_entirely": int(ov_bin_j2.filter(pl.col("held_pre").is_null() & pl.col("any_own_pre").is_null()).height),
        "no_pre_ov_pct": round(float(lp.filter(pl.col("held_pre") == 0)["is_ov"].mean() * 100), 4),
    }

    # ------------------------------------------------------------------
    # 3. Table 11 (RQ4) Robustness: WCB, excl. GroyperFS, HeldPostOnly placebo, qid-exact w/ Cat FE!
    # ------------------------------------------------------------------
    out["rq4_robustness"] = {
        "all_linked_disp_wcb": exact_fe_lpm_cells_wcb(lp, "is_disp", ["held_pre"], ["proposer", "ym", "tcat"]),
        "all_linked_ov_wcb": exact_fe_lpm_cells_wcb(lp, "is_ov", ["held_pre"], ["proposer", "ym", "tcat"]),
        "excl_groyperfs_disp": exact_fe_lpm_cells_wcb(lp.filter(pl.col("cluster") != "GroyperFinancialServices"), "is_disp", ["held_pre"], ["proposer", "ym", "tcat"]),
        "excl_groyperfs_ov": exact_fe_lpm_cells_wcb(lp.filter(pl.col("cluster") != "GroyperFinancialServices"), "is_ov", ["held_pre"], ["proposer", "ym", "tcat"]),
        "ind_only_disp_wcb": exact_fe_lpm_cells_wcb(lp.filter(pl.col("cluster").replace_strict(cl_props_map, default=0) >= 5000), "is_disp", ["held_pre"], ["proposer", "ym", "tcat"]),
        "ind_excl_gfs_disp": exact_fe_lpm_cells_wcb(lp.filter((pl.col("cluster").replace_strict(cl_props_map, default=0) >= 5000) & (pl.col("cluster") != "GroyperFinancialServices")), "is_disp", ["held_pre"], ["proposer", "ym", "tcat"]),
        "qid_exact_with_cat_fe": exact_fe_lpm_cells_wcb(lp, "is_disp", ["held_pre_qid_exact"], ["proposer", "ym", "tcat"]),
        "joint_held_pre_vs_post_only_disp": exact_fe_lpm_cells_wcb(lp, "is_disp", ["held_pre", "held_post_only"], ["proposer", "ym", "tcat"]),
        "joint_held_pre_vs_post_only_ov": exact_fe_lpm_cells_wcb(lp, "is_ov", ["held_pre", "held_post_only"], ["proposer", "ym", "tcat"]),
    }

    # ------------------------------------------------------------------
    # 4. Table 5 / A.2 Additions: N=110 shared [-60s,0s] boot p, Low-Freq [-1h,0s], Post-V2 capped-p99, one-sided upper TOST
    # ------------------------------------------------------------------
    def _prep(sub: pl.DataFrame) -> pl.DataFrame:
        return sub.filter(pl.col("buy_cost") > 0).with_columns(
            (pl.col("gross_pnl") / pl.col("buy_cost") * 1e4).alias("roi_bps"),
            pl.col("own_prop1").cast(pl.Float64).alias("own"),
            (pl.col("prop1_ts") >= v2_ts).alias("post_v2"),
            pl.from_epoch("prop1_ts", time_unit="s").dt.strftime("%Y-%m").alias("ym"),
            pl.when(pl.col("vol") <= 0).then(pl.lit("v0"))
            .when(pl.col("vol") < 500).then(pl.lit("v1"))
            .when(pl.col("vol") < 5000).then(pl.lit("v2"))
            .when(pl.col("vol") < 50000).then(pl.lit("v3"))
            .when(pl.col("vol") < 500000).then(pl.lit("v4"))
            .otherwise(pl.lit("v5")).alias("vol_bin"),
        )

    pre60 = _prep(rec.filter((pl.col("dt_s") >= -60) & (pl.col("dt_s") <= 0)))
    sh60_cids = sorted(
        pre60.group_by("cid").agg(o=pl.col("own_prop1").any(), c=(~pl.col("own_prop1")).any())
        .filter(pl.col("o") & pl.col("c"))["cid"].to_list()
    )
    wm60 = pre60.filter(pl.col("cid").is_in(sh60_cids))
    wm60_m = wm60.group_by(["cid", "own_prop1"]).agg(p=pl.col("gross_pnl").sum(), c=pl.col("buy_cost").sum())
    mo = {r["cid"]: (r["p"], r["c"]) for r in wm60_m.filter(pl.col("own_prop1")).to_dicts()}
    mc = {r["cid"]: (r["p"], r["c"]) for r in wm60_m.filter(~pl.col("own_prop1")).to_dicts()}
    ao = np.array([mo[x] for x in sh60_cids]); ac = np.array([mc[x] for x in sh60_cids])
    rng = np.random.default_rng(42)
    bdiffs = []
    for _ in range(5000):
        idx = rng.integers(0, len(sh60_cids), len(sh60_cids))
        so = ao[idx].sum(axis=0); sc = ac[idx].sum(axis=0)
        if so[1] > 0 and sc[1] > 0:
            bdiffs.append((so[0] / so[1] - sc[0] / sc[1]) * 1e4)
    sh60_p = float(2.0 * min(np.mean(np.array(bdiffs) <= 0), np.mean(np.array(bdiffs) >= 0)))

    # Low-Freq Only [-1h,0s] Full FE & Post-V2 capped-p99 Full FE
    ind_names = {c["name"] for c in cfg["clusters"] if cl_props_map[c["name"]] >= 5000}
    def _wls_cr1(df_s: pl.DataFrame, cap99: bool = False) -> dict[str, Any]:
        y = df_s["roi_bps"].to_numpy()
        w = df_s["buy_cost"].to_numpy()
        if cap99:
            w = np.minimum(w, float(np.percentile(w, 99.0)))
        X = build_fe_matrix(df_s, ["cluster", "vol_bin", "segment", "ym"], [df_s["own"].to_numpy()])
        sw = np.sqrt(w)
        beta, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
        resid = y - X @ beta
        XtWX_inv = np.linalg.pinv((X * sw[:, None]).T @ (X * sw[:, None]))
        cl = df_s["cluster"].to_numpy()
        u, inv = np.unique(cl, return_inverse=True)
        G = len(u); N, K = X.shape
        scores = X * (w * resid)[:, None]
        meat = np.zeros((K, K))
        for g in range(G):
            sg = scores[inv == g].sum(axis=0)
            meat += np.outer(sg, sg)
        vc = (G / max(1, G - 1)) * ((N - 1) / max(1, N - K)) * (XtWX_inv @ meat @ XtWX_inv)
        se = float(np.sqrt(max(0.0, vc[1, 1])))
        b = float(beta[1]); df = max(1, G - 1)
        p = float(2.0 * stats.t.sf(abs(b / se), df=df))
        tc = float(stats.t.ppf(0.975, df=df))
        p_upper_50 = float(stats.t.sf((50.0 - b) / se, df=df))
        return {"coef": round(b, 1), "se": round(se, 1), "ci95": [round(b - tc * se, 1), round(b + tc * se, 1)], "p": round(p, 4), "p_upper_50": round(p_upper_50, 4), "N": N, "G": G}

    lf_1h = _prep(rec.filter((pl.col("dt_s") >= -3600) & (pl.col("dt_s") <= 0) & (~pl.col("cluster").is_in(list(ind_names)))))
    post_v2_300 = _prep(rec.filter((pl.col("dt_s").abs() <= 300) & (pl.col("prop1_ts") >= v2_ts)))
    out["table5_additions"] = {
        "shared_60s": {
            "n_mkts": len(sh60_cids),
            "obs_diff_bps": round(float((ao[:, 0].sum() / ao[:, 1].sum() - ac[:, 0].sum() / ac[:, 1].sum()) * 1e4), 1),
            "ci95_bps": [round(float(np.percentile(bdiffs, 2.5)), 1), round(float(np.percentile(bdiffs, 97.5)), 1)],
            "boot_p": round(sh60_p, 4),
        },
        "low_freq_1h_full_fe": _wls_cr1(lf_1h),
        "post_v2_300s_capped_p99": _wls_cr1(post_v2_300, cap99=True),
    }

    # ------------------------------------------------------------------
    # 5. Non-circular Channel-3 validation strictly on 46 CREATE2 pairs (fan-in <= 5 vs <= 15)
    # ------------------------------------------------------------------
    gt_p2w = {r["proposer"].lower(): r["proxy"].lower() for r in ch2c.to_dicts() if r["proposer"].lower() != r["proxy"].lower()}
    gt_props = set(gt_p2w.keys())
    gt_wallets = set(gt_p2w.values())
    all_moov2 = set(lb["proposer"].str.to_lowercase().to_list())
    erc_n = erc20.with_columns(pl.col("from").str.to_lowercase().alias("src"), pl.col("to").str.to_lowercase().alias("dst"))
    erc_p = erc_n.with_columns(pl.min_horizontal("src", "dst").alias("a"), pl.max_horizontal("src", "dst").alias("b")).group_by(["a", "b"]).agg(usd=pl.col("usd").sum())
    cp_props = defaultdict(set); cp_usd = defaultdict(float)
    for r in erc_p.to_dicts():
        a, b, u = r["a"], r["b"], float(r["usd"])
        if a in all_moov2 and b not in all_moov2:
            cp_props[b].add(a); cp_usd[(a, b)] += u
        elif b in all_moov2 and a not in all_moov2:
            cp_props[a].add(b); cp_usd[(b, a)] += u
    gt_in_scan = (set(erc_n["src"].to_list()) | set(erc_n["dst"].to_list())) & gt_props
    ch3_46 = []
    for min_u in [10000, 25000, 50000]:
        for fi in [5, 15]:
            tp = fp = 0
            for (p, w), u in cp_usd.items():
                if p in gt_in_scan and w in gt_wallets and u >= min_u and len(cp_props[w]) <= fi:
                    if w == gt_p2w[p]:
                        tp += 1
                    else:
                        fp += 1
            ch3_46.append({"min_usd": min_u, "max_fanin": fi, "n_gt_create2_in_scan": len(gt_in_scan), "tp": tp, "fp": fp, "pairwise_prec_pct": round(tp / max(1, tp + fp) * 100, 1), "recall_pct": round(tp / max(1, len(gt_in_scan)) * 100, 1)})
    out["ch3_strict_46_create2"] = ch3_46

    # ------------------------------------------------------------------
    # 6. Top Industrial (>=5k props) clusters for clean Table 6 / Fig 2a / Fig 3b (ZERO <5k personal accounts!)
    # ------------------------------------------------------------------
    cl_econ = sts["oracle_net_economics"]["by_cluster_map"]
    top_map = {c["cluster"]: c for c in summ["top_clusters"]}
    ind_table6 = []
    for c_name in [
        "GroyperFinancialServices", "pelik", "123412341234", "kkkkkkkkkkk", "McLov1n",
        "shineforever", "oidocrop", "FlyingPlaty", "Cointrick", "HouseOfPol", "GondorCallsForAid",
    ]:
        o = rec.filter((pl.col("cluster") == c_name) & pl.col("own_prop1"))
        cf = rec.filter((pl.col("cluster") == c_name) & (~pl.col("own_prop1")))
        op = o.filter(pl.col("dt_s") <= 0)
        ec = cl_econ.get(c_name, {})
        ov_n = int(ec.get("n_ov", 0)) + int(ec.get("n_te", 0))
        ind_table6.append({
            "cluster": c_name,
            "props": cl_props_map[c_name],
            "rew_k": round(float(ec.get("gross_rew", 0)) / 1e3, 1),
            "net_ora_k": round(float(ec.get("est_net_oracle_pnl_usd", 0)) / 1e3, 1),
            "pre_pos": op.height,
            "pre_vol_m": round(float(op["buy_cost"].sum()) / 1e6, 2),
            "pre_pnl_k": round(float(op["gross_pnl"].sum()) / 1e3, 1),
            "dt_own_med": round(float(o["dt_s"].median()), 1) if o.height else None,
            "dt_cf_med": round(float(cf["dt_s"].median()), 1) if cf.height else None,
            "ovt_incl_te": ov_n,
        })
    out["industrial_table6_clusters"] = ind_table6

    (DATA / "review_final_polish.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
