"""Stage 4: Generate 5 publication-grade vector PDF figures for the LaTeX manuscript.

Revised to address all peer-review visual, typographic, color-harmony, and labeling critiques:
  fig1_linkage_graph.pdf            — Clean 3-panel flagship entity-linkage graph (>=7pt readable labels, no cryptic abbrevs)
  fig2_timing_did.pdf               — Unconditional timing CDF (explicit +-180s ticks, zero legend overlap) + clean edge decay
  fig3_extraction_decomp.pdf        — Monthly MOOV2 scale (w/ Apr 28 2026 CLOB V2 marker) + net PnL & cost decomposition
  fig4_pga_net_economics.pdf        — Polygon priority-fee competition (499 blocks, 3,065 txs) + archetype net oracle margin
  fig4_orderbook_microstructure.pdf — Color-harmonized PMXT L2 stale liquidity + entity dispute rates w/ accurate annotation
"""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PARTS = DATA / "moov2_parts"
FIGS = ROOT / "paper" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.3,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.24,
    "grid.linewidth": 0.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_NAVY = "#1B365D"
C_TEAL = "#008080"
C_CORAL = "#D55E00"
C_GOLD = "#E69F00"
C_BLUE = "#0072B2"
C_PURPLE = "#7A5195"
C_GRAY = "#6B7280"


def make_fig1_linkage_graph() -> None:
    """Clean, readable 3-panel flagship entity-linkage graph (>=7pt text, no cryptic abbrevs)."""
    fig, ax = plt.subplots(figsize=(7.4, 2.75))
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 4.75)
    ax.axis("off")

    def draw_box(x: float, y: float, w: float, h: float, title: str, subtitle: str, fc: str, ec: str, tc: str = "white") -> None:
        box = mpatches.FancyBboxPatch(
            (x - w / 2, y - h / 2), w, h,
            boxstyle="round,pad=0.04,rounding_size=0.10",
            facecolor=fc, edgecolor=ec, linewidth=0.95, zorder=3,
        )
        ax.add_patch(box)
        ax.text(x, y + h * 0.17, title, ha="center", va="center", fontsize=6.9, fontweight="bold", color=tc, parse_math=False, zorder=4)
        ax.text(x, y - h * 0.21, subtitle, ha="center", va="center", fontsize=6.1, color=tc, alpha=0.95, parse_math=False, zorder=4)

    def draw_arrow(
        x1: float, y1: float, x2: float, y2: float, lbl: str, color: str,
        ls: str = "-", rad: float = 0.0, lpos: tuple[float, float] | None = None,
    ) -> None:
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_length=0.42,head_width=0.23", color=color, lw=1.2, ls=ls, connectionstyle=f"arc3,rad={rad}"),
            zorder=2,
        )
        if lbl:
            mx, my = lpos if lpos is not None else ((x1 + x2) / 2, (y1 + y2) / 2 + 0.14)
            ax.text(
                mx, my, lbl, ha="center", va="center", fontsize=6.0, color=color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="#E2E8F0", lw=0.45, alpha=0.97), zorder=6,
            )

    def draw_frame(x0: float, y0: float, w: float, h: float, title: str) -> None:
        rect = mpatches.FancyBboxPatch(
            (x0, y0), w, h, boxstyle="round,pad=0.03,rounding_size=0.12",
            facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.85, zorder=1,
        )
        ax.add_patch(rect)
        ax.text(x0 + 0.12, y0 + h - 0.13, title, ha="left", va="top", fontsize=7.1, fontweight="bold", color="#1E293B", zorder=4)

    # Panel 1: GroyperFS (#1 Overall Cluster: 33.1% = 32.2% + 0.9%)
    draw_frame(0.06, 0.78, 4.08, 3.90, "1. GroyperFS (#1 Cluster: 33.1%)")
    draw_box(0.95, 3.68, 1.56, 0.68, "0x871e...8aee", "Private EOA (0 senders)", C_GOLD, "#9A6700", "black")
    draw_box(3.15, 3.68, 1.66, 0.68, "0xd9aa1a (#1 Addr)", "1.74M (32.2%) | $1.79M", C_NAVY, "#0F172A")
    draw_box(0.95, 1.48, 1.56, 0.68, "GroyperFinance", "Trader 0xfcd0...", C_TEAL, "#004D4D")
    draw_box(3.15, 1.48, 1.66, 0.68, "0x9c1f9b (#18 Addr)", "46.2k (0.9%) | Safe 0x7d0a", C_NAVY, "#0F172A")
    draw_arrow(2.30, 3.74, 1.76, 3.74, "$11.3M", C_CORAL, lpos=(2.03, 4.14))
    draw_arrow(1.30, 3.31, 2.74, 1.85, "$200k", C_CORAL, lpos=(1.60, 2.78))
    draw_arrow(1.34, 1.85, 2.74, 3.31, "$8.77M", C_CORAL, rad=0.14, lpos=(2.36, 2.52))
    draw_arrow(3.22, 3.31, 3.22, 1.85, "$201k", C_CORAL, lpos=(3.64, 2.58))
    ax.text(2.10, 0.96, "0x9c1f9b \u2192 Safe 0x7d0a via CREATE2 (Tier 1)", ha="center", va="center", fontsize=5.8, color=C_BLUE, fontweight="bold", parse_math=False)

    # Panel 2: CoinTrick (3 Proposers + EIP-7702 pUSD Wrapper)
    draw_frame(4.26, 0.78, 4.08, 3.90, "2. CoinTrick (3 Proposers, +$65k Pre)")
    draw_box(5.16, 3.55, 1.56, 0.70, "CoinTrick Proxy", "0x731a... | $2.87M pre", C_TEAL, "#004D4D")
    draw_box(5.16, 1.52, 1.56, 0.70, "0x959c (EIP-7702)", "pUSD Wrapper ($3.23M)", C_GOLD, "#9A6700", "black")
    draw_box(7.36, 3.76, 1.64, 0.56, "0xedc1e7 (OOv2)", "6.7k MOOV2 + OOv2", C_NAVY, "#0F172A")
    draw_box(7.36, 2.66, 1.64, 0.56, "0x5bc0f6 (Sibling)", "$273k + $76k direct", C_NAVY, "#0F172A")
    draw_box(7.36, 1.52, 1.64, 0.58, "0x9bfa0e (MOOV2)", "24.4k props (Jul-Dec)", C_NAVY, "#0F172A")
    draw_arrow(5.96, 3.72, 6.52, 3.76, "$355k", C_CORAL, lpos=(6.24, 4.04))
    draw_arrow(5.96, 3.40, 6.52, 2.80, "$273k", C_CORAL, lpos=(6.24, 3.16))
    draw_arrow(5.68, 3.18, 6.62, 1.84, "$2.91M", C_CORAL, lpos=(6.06, 2.40))
    draw_arrow(6.52, 1.52, 5.96, 1.52, "pUSD wrap", C_PURPLE, ls="--", lpos=(6.24, 1.18))

    # Panel 3: iPrediction / HouseOfPol (10-Proposer Parallel Cluster)
    draw_frame(8.46, 0.78, 4.08, 3.90, "3. iPrediction / HouseOfPol (10 Addrs)")
    draw_box(9.40, 2.66, 1.62, 0.80, "iPrediction Safe", "0xdb59... | $2.09M pre\n(Tier 1 + Tier 2 hub)", C_TEAL, "#004D4D")
    draw_box(11.58, 3.74, 1.64, 0.58, "0x6b868d (Owner)", "1,580 props (Tier 1)", C_NAVY, "#0F172A")
    draw_box(11.58, 2.66, 1.64, 0.58, "0x7715 & 0x972f", "Siblings ($958k flow)", C_NAVY, "#0F172A")
    draw_box(11.58, 1.52, 1.64, 0.58, "+7 MOOV2 Addrs", "13.2k props total", C_NAVY, "#0F172A")
    draw_arrow(10.74, 3.68, 10.16, 3.08, "CREATE2", C_BLUE, lpos=(10.36, 3.66))
    draw_arrow(10.23, 2.66, 10.74, 2.66, "$958k", C_CORAL, lpos=(10.48, 2.94))
    draw_arrow(10.16, 2.24, 10.74, 1.66, "$771k", C_CORAL, lpos=(10.42, 1.62))
    ax.text(10.50, 0.96, "Parallel multi-address funding from single Safe", ha="center", va="center", fontsize=5.8, color="#475569", style="italic")

    handles = [
        mpatches.Patch(facecolor=C_NAVY, edgecolor="#0F172A", label="Whitelisted MOOV2 Proposer"),
        mpatches.Patch(facecolor=C_TEAL, edgecolor="#004D4D", label="Polymarket Trading Proxy / Account"),
        mpatches.Patch(facecolor=C_GOLD, edgecolor="#9A6700", label="Private EOA / EIP-7702 Hub"),
        mpl.lines.Line2D([0], [0], color=C_BLUE, lw=1.5, label="Tier 1: Cryptographic CREATE2 / Safe.getOwners()"),
        mpl.lines.Line2D([0], [0], color=C_CORAL, lw=1.5, label="Tier 2: Private ERC-20 Flow (>= $10k, <= 15 senders)"),
        mpl.lines.Line2D([0], [0], color=C_PURPLE, lw=1.5, ls="--", label="EIP-7702 pUSD Wrapper Delegation"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.4)
    fig.tight_layout(pad=0.18)
    fig.savefig(FIGS / "fig1_linkage_graph.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Wrote fig1_linkage_graph.pdf")


def make_fig2_timing_did() -> None:
    """2-panel figure: (A) Unconditional timing CDF (explicit +-180s ticks, legend in open lower-right); (B) Clean edge decay."""
    rec = pl.read_parquet(DATA / "reconciled_own_and_cf_positions.parquet").filter(pl.col("resolved"))
    summary = json.loads((DATA / "final_reconciliation_summary.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.55), gridspec_kw={"width_ratios": [1.06, 1.0]})

    # Panel A: Unconditional empirical CDF evaluated across ALL resolved positions, viewed on [-180s, +180s]
    grid = np.linspace(-180, 180, 361)
    for cl, col, lbl in [
        ("Cointrick", C_CORAL, "CoinTrick (-9s vs +96s)"),
        ("123412341234", C_TEAL, "12341234 (-16s vs +184s)"),
        ("kkkkkkkkkkk", C_NAVY, "kkkkkkkkkkk (-107s vs -35s)"),
    ]:
        own_dt = np.sort(rec.filter((pl.col("cluster") == cl) & pl.col("own_prop1"))["dt_s"].to_numpy())
        oth_dt = np.sort(rec.filter((pl.col("cluster") == cl) & (~pl.col("own_prop1")))["dt_s"].to_numpy())
        own_cdf = np.searchsorted(own_dt, grid, side="right") / len(own_dt)
        oth_cdf = np.searchsorted(oth_dt, grid, side="right") / len(oth_dt)
        ax1.plot(grid, own_cdf, color=col, lw=1.65, label=f"{lbl} — Own")
        ax1.plot(grid, oth_cdf, color=col, lw=1.15, ls="--", alpha=0.75, label=f"{lbl.split()[0]} — Other")

    ax1.axvline(0, color="#111827", lw=1.0, ls=":", zorder=4)
    ax1.axhline(0.5, color="#94A3B8", lw=0.75, ls="-.", alpha=0.75, zorder=2)
    ax1.axvspan(-60, 0, color=C_GOLD, alpha=0.13)
    ax1.axvspan(0, 4, color=C_BLUE, alpha=0.25, zorder=2)
    ax1.text(7, 1.01, r"$t_{\mathrm{prop}} = 0$ (+2-4s CLOB lag)", fontsize=6.1, fontweight="bold", color="#111827", va="center")
    ax1.set_xlim(-180, 180)
    ax1.set_xticks([-180, -120, -60, 0, 60, 120, 180])
    ax1.set_ylim(0, 1.08)
    ax1.set_xlabel(r"Entry timing relative to first proposal, $\Delta t = t_{\mathrm{fill}} - t_{\mathrm{prop}}$ (s)")
    ax1.set_ylabel("Unconditional Empirical CDF")
    ax1.set_title("(a) Unconditional Timing CDF: Own vs. Other Proposer")
    # Lower-right region (x > 0, y < 0.36) is completely empty of all curves!
    ax1.legend(loc="lower right", fontsize=5.0, labelspacing=0.18, handlelength=1.6, ncol=1, frameon=True, facecolor="white", framealpha=0.96)

    # Panel B: Clean Edge Decay & Win Rate across contiguous integer-second timing buckets (unified pre vs post colors, no clutter box)
    bk_order = [
        ("EARLY_LT_-1H", "<-1h"),
        ("PRE_-1H_-1M", "[-1h,-61s]"),
        ("PRE_-60_-6S", "[-60s,-6s]"),
        ("PRE_-5_0S", "[-5s,0s]"),
        ("POST_1_15S", "[+1s,+15s]"),
        ("POST_GT_15S", ">+15s"),
    ]
    bdata = summary["own_proposal_aggregate"]["buckets"]
    labels = [x[1] for x in bk_order]
    rois = [bdata[k]["roi_bps"] for k, _ in bk_order]
    wrs = [bdata[k]["wr"] * 100 for k, _ in bk_order]
    vols = [bdata[k]["cost"] / 1e6 for k, _ in bk_order]

    x = np.arange(len(labels))
    # Clear 2-color coding: Pre-proposal = Navy (with coral highlight for primary [-60s,0s] window), Post-proposal = Slate Gray
    ax2.bar(x[:2], rois[:2], width=0.58, color=C_NAVY, edgecolor="#1F2937", lw=0.5, alpha=0.92, zorder=3, label="Pre-Prop. ROI (<-60s)")
    ax2.bar(x[2:4], rois[2:4], width=0.58, color=C_CORAL, edgecolor="#1F2937", lw=0.5, alpha=0.92, zorder=3, label="Sub-Min. ROI [-60s,0s]")
    ax2.bar(x[4:], rois[4:], width=0.58, color=C_GRAY, edgecolor="#1F2937", lw=0.5, alpha=0.88, zorder=3, label="Post-Prop. ROI (>0s)")
    ax2.axvline(3.5, color="#111827", lw=1.0, ls=":", zorder=4)
    ax2.text(3.58, 294, r"$t_{\mathrm{prop}}=0$", fontsize=6.4, fontweight="bold")
    for xi, r, v in zip(x, rois, vols):
        ax2.text(xi, r + 5, f"+{r:.0f}\n(${v:.1f}M)", ha="center", va="bottom", fontsize=5.6, color="#111827")

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=6.3)
    ax2.set_xlabel(r"Entry timing bucket ($\Delta t$, integer seconds)")
    ax2.set_ylabel("Gross ROI (bps)", color=C_NAVY)
    ax2.set_ylim(0, max(rois) * 1.32)
    ax2.set_title("(b) Edge Decay Across Proposal Boundary (N=66.8k)")

    ax2b = ax2.twinx()
    ax2b.spines["top"].set_visible(False)
    ax2b.spines["right"].set_visible(True)
    ax2b.plot(x, wrs, color=C_TEAL, marker="o", ms=4.5, mec="white", mew=0.9, lw=1.6, label="Win Rate (right, %)", zorder=5)
    ax2b.set_ylabel("Win Rate (%)", color=C_TEAL)
    ax2b.set_ylim(85, 102.5)
    ax2b.set_yticks([85, 87.5, 90, 92.5, 95, 97.5, 100])
    ax2b.tick_params(axis="y", colors=C_TEAL)
    ax2b.grid(False)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="center right", bbox_to_anchor=(0.99, 0.41), fontsize=5.2, frameon=True, facecolor="white", framealpha=0.96)

    fig.tight_layout(pad=0.45)
    fig.savefig(FIGS / "fig2_timing_did.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Wrote fig2_timing_did.pdf")


def make_fig3_extraction_decomp() -> None:
    """2-panel figure: (A) Monthly MOOV2 volume (w/ CLOB V2 Apr 28 2026 cutover + Tier-1/Tier-2 breakdown); (B) Net PnL & costs."""
    cfg = json.loads((DATA / "proposer_trader_clusters.json").read_text())
    summary = json.loads((DATA / "final_reconciliation_summary.json").read_text())
    ch1 = pl.read_parquet(DATA / "ch1_direct_proposer_traders.parquet").filter(pl.col("has_trades"))
    ch2c = pl.read_parquet(DATA / "ch2c_crypto_proxy_census.parquet").filter(pl.col("has_trades"))
    t1_props = set(ch1["addr"].str.to_lowercase().to_list()) | set(ch2c["proposer"].str.to_lowercase().to_list())
    pt_props = {p.lower() for c in cfg["clusters"] for p in c["proposers"]}
    t2_only = pt_props - t1_props

    m_aggs = []
    for pf in sorted(PARTS.glob("propose_*.parquet")):
        df = pl.read_parquet(pf, columns=["proposer", "ts"])
        if df.height == 0:
            continue
        df = df.with_columns(
            pl.from_epoch("ts", time_unit="s").dt.strftime("%Y-%m").alias("ym"),
            pl.col("proposer").str.to_lowercase().alias("p"),
        ).with_columns(
            pl.when(pl.col("p").is_in(list(t1_props))).then(pl.lit("t1"))
            .when(pl.col("p").is_in(list(t2_only))).then(pl.lit("t2"))
            .otherwise(pl.lit("nt")).alias("grp")
        )
        m_aggs.append(df.group_by(["ym", "grp"]).agg(n=pl.len()))
    mdf = pl.concat(m_aggs).group_by(["ym", "grp"]).agg(n=pl.col("n").sum()).sort("ym")
    # Production months Sep 2025 - Dec 2026 (10 test proposals in Aug 2025 noted in caption)
    months = sorted([m for m in mdf["ym"].unique().to_list() if m >= "2025-09"])
    t1_vals = [int(mdf.filter((pl.col("ym") == m) & (pl.col("grp") == "t1"))["n"].sum()) / 1e3 for m in months]
    t2_vals = [int(mdf.filter((pl.col("ym") == m) & (pl.col("grp") == "t2"))["n"].sum()) / 1e3 for m in months]
    nt_vals = [int(mdf.filter((pl.col("ym") == m) & (pl.col("grp") == "nt"))["n"].sum()) / 1e3 for m in months]
    b_t2 = t1_vals
    b_nt = [a + b for a, b in zip(t1_vals, t2_vals)]

    disp = pl.read_parquet(DATA / "moov2_all_disputes.parquet").with_columns(
        pl.from_epoch("ts", time_unit="s").dt.strftime("%Y-%m").alias("ym")
    )
    d_vals = [int(disp.filter(pl.col("ym") == m).height) for m in months]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.48), gridspec_kw={"width_ratios": [1.06, 1.04]})
    x = np.arange(len(months))
    # Full months solid, partial Dec 2026* hatched
    ax1.bar(x[:-1], t1_vals[:-1], width=0.68, color=C_TEAL, label="Tier 1 Crypto-Linked (16.6%)", zorder=3)
    ax1.bar(x[:-1], t2_vals[:-1], bottom=b_t2[:-1], width=0.68, color=C_NAVY, label="Tier 2 ERC-20 Added (+43.7%)", zorder=3)
    ax1.bar(x[:-1], nt_vals[:-1], bottom=b_nt[:-1], width=0.68, color="#CBD5E1", edgecolor="#64748B", lw=0.4, label="Unlinked Proposers (39.7%)", zorder=3)
    ax1.bar(x[-1:], t1_vals[-1:], width=0.68, color=C_TEAL, alpha=0.55, hatch="///", edgecolor="white", lw=0.4, zorder=3)
    ax1.bar(x[-1:], t2_vals[-1:], bottom=b_t2[-1:], width=0.68, color=C_NAVY, alpha=0.55, hatch="///", edgecolor="white", lw=0.4, zorder=3)
    ax1.bar(x[-1:], nt_vals[-1:], bottom=b_nt[-1:], width=0.68, color="#CBD5E1", alpha=0.55, hatch="///", edgecolor="#64748B", lw=0.4, zorder=3)

    # Vertical dashed line for CLOB V2 / pUSD cutover (Apr 28, 2026 -> between 2026-04 idx 7 and 2026-05 idx 8)
    v2_idx = months.index("2026-04") + 0.45
    ax1.axvline(v2_idx, color="#334155", lw=0.95, ls="--", zorder=4)
    ax1.text(v2_idx + 0.16, max(a + b for a, b in zip(b_nt, nt_vals)) * 0.88, "CLOB V2\n(Apr 28)", ha="left", va="top", fontsize=5.6, fontweight="bold", color="#334155")

    tick_idx = [i for i in range(0, len(months) - 1, 2)]
    if tick_idx[-1] == len(months) - 2:
        tick_idx[-1] = len(months) - 1
    else:
        tick_idx.append(len(months) - 1)
    tick_lbls = [f"{months[i][2:]}*" if i == len(months) - 1 else months[i][2:] for i in tick_idx]
    ax1.set_xticks(tick_idx)
    ax1.set_xticklabels(tick_lbls, rotation=25, ha="right", fontsize=6.6)
    ax1.set_ylabel("Monthly MOOV2 Proposals (thousands)")
    ax1.set_ylim(0, max(a + b for a, b in zip(b_nt, nt_vals)) * 1.16)
    ax1.set_title("(a) MOOV2 Scale: Tier 1, Tier 2 & CLOB V2 Regime")

    ax1b = ax1.twinx()
    ax1b.spines["top"].set_visible(False)
    ax1b.spines["right"].set_visible(True)
    ax1b.plot(x, d_vals, color=C_CORAL, marker="s", ms=2.8, lw=1.25, label="Monthly Disputes (right)", zorder=5)
    ax1b.set_ylabel("Monthly Disputes", color=C_CORAL)
    ax1b.tick_params(axis="y", colors=C_CORAL)
    ax1b.grid(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=5.3, frameon=True, facecolor="white", framealpha=0.96, labelspacing=0.2)

    # Panel B: Net PnL vs Oracle Costs across Top 10 Active Linked Clusters (with explicit #1 GroyperFS callout!)
    top_cls = summary["top_clusters"]
    st = json.loads((DATA / "statistical_tests_summary.json").read_text())
    cl_econ = st["oracle_net_economics"]["by_cluster_map"]
    pick_names = [
        ("pelik", "pelik (#2 linked)"),
        ("123412341234", "12341234 (#3)"),
        ("kkkkkkkkkkk", "kkkkkkkkkkk"),
        ("McLov1n", "McLov1n (13 addrs)"),
        ("Cointrick", "CoinTrick (3 addrs)"),
        ("FlyingPlaty", "FlyingPlaty"),
        ("shineforever", "shineforever (4 addrs)"),
        ("oidocrop", "oidocrop (3 addrs)"),
        ("GondorCallsForAid", "GondorCallsForAid"),
        ("HouseOfPol", "HouseOfPol (10 addrs)"),
    ]
    cl_map = {c["cluster"]: c for c in top_cls}
    rows = [(disp_n, raw_n, cl_map[raw_n], cl_econ.get(raw_n, {})) for raw_n, disp_n in pick_names if raw_n in cl_map]
    rows.sort(key=lambda t: t[3].get("est_net_oracle_pnl_usd", t[2]["moov2_rew"]) + max(0.0, t[2]["own_pre"]["pnl"]))

    y = np.arange(len(rows))
    names = [t[0] for t in rows]
    net_ora_k = [max(0.0, t[3].get("est_net_oracle_pnl_usd", t[2]["moov2_rew"])) / 1e3 for t in rows]
    pre_early_k = [max(0.0, (t[2]["own_pre"]["pnl"] - t[2]["own_pre60"]["pnl"])) / 1e3 for t in rows]
    pre60_k = [max(0.0, t[2]["own_pre60"]["pnl"]) / 1e3 for t in rows]
    slash_k = [-t[3].get("slash_usd", 0.0) / 1e3 for t in rows]
    gas_k = [-t[3].get("est_gas_usd", 0.0) / 1e3 for t in rows]
    net_tot_k = [
        (t[3].get("est_net_oracle_pnl_usd", t[2]["moov2_rew"]) + max(0.0, t[2]["own_pre"]["pnl"])) / 1e3
        for t in rows
    ]

    ax2.axvline(0, color="#111827", lw=0.85, zorder=4)
    ax2.barh(y, net_ora_k, height=0.62, color=C_NAVY, label="Net UMA Oracle PnL", zorder=3)
    ax2.barh(y, pre_early_k, left=net_ora_k, height=0.62, color=C_TEAL, label="Pre-Prop. Trade PnL (<-60s)", zorder=3)
    left2 = [a + b for a, b in zip(net_ora_k, pre_early_k)]
    ax2.barh(y, pre60_k, left=left2, height=0.62, color=C_CORAL, label="Sub-Min. Trade PnL [-60s,0s]", zorder=3)
    ax2.barh(y, slash_k, height=0.62, color="#B91C1C", alpha=0.88, label="Bond Slashes (cost)", zorder=3)
    ax2.barh(y, gas_k, left=slash_k, height=0.62, color=C_GOLD, alpha=0.92, label="Polygon Gas Burn (cost)", zorder=3)

    for yi, pos_end, nt in zip(y, [a + b + c for a, b, c in zip(net_ora_k, pre_early_k, pre60_k)], net_tot_k):
        ax2.text(pos_end + 6, yi, f"Net ${nt:.0f}k", va="center", ha="left", fontsize=5.7, color="#111827")

    min_neg = min(a + b for a, b in zip(slash_k, gas_k))
    max_pos = max(a + b + c for a, b, c in zip(net_ora_k, pre_early_k, pre60_k))
    ax2.set_yticks(y)
    ax2.set_yticklabels(names, fontsize=6.4)
    ax2.set_xlabel("USD Thousands (Left: Oracle Costs | Right: Net PnL)")
    ax2.set_xlim(min_neg * 1.20 - 15, max_pos * 1.28)
    ax2.set_title("(b) Net PnL vs. Oracle Costs (Top Active Clusters)")
    ax2.legend(loc="lower right", fontsize=5.0, frameon=True, facecolor="white", framealpha=0.96, labelspacing=0.20)
    ax2.text(
        0.985, 0.44, "#1 GroyperFS (off-scale):\n+$1.59M net oracle (+$7k bonus)\n-$267k slash | -$42k gas\n-$0.8k own trade PnL",
        transform=ax2.transAxes, ha="right", va="center", fontsize=4.7, color="#334155", parse_math=False,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#F8FAFC", edgecolor="#CBD5E1", alpha=0.96),
    )

    fig.tight_layout(pad=0.45)
    fig.savefig(FIGS / "fig3_extraction_decomp.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Wrote fig3_extraction_decomp.pdf")


def make_fig4_pga_net_economics() -> None:
    """2-panel figure: (A) Polygon priority-fee competition (499 blocks, 3,065 txs); (B) Archetype net oracle margin."""
    pga = json.loads((DATA / "polygon_pga_summary.json").read_text())
    st = json.loads((DATA / "statistical_tests_summary.json").read_text())
    arch = st["oracle_net_economics"]["by_archetype"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.52), gridspec_kw={"width_ratios": [1.06, 1.04]})

    top_map = {r["cluster"]: r for r in pga["top_clusters_pga"]}
    relay_row = next(r for r in pga["by_execution_architecture"] if r["exec_arch"] == "gasless_ui_relay")
    pga_items = [
        ("UI Relay (4.6%)", relay_row["med_prio_gwei"], relay_row["p90_prio_gwei"], 100.0, False),
        ("pelik (#2 linked)", top_map["pelik"]["med_prio_gwei"], top_map["pelik"]["p90_prio_gwei"], top_map["pelik"]["pga_win_rate_pct"], True),
        ("GroyperFS (#1 all)", top_map["GroyperFinancialServices"]["med_prio_gwei"], top_map["GroyperFinancialServices"]["p90_prio_gwei"], top_map["GroyperFinancialServices"]["pga_win_rate_pct"], True),
        ("0x21c18d", top_map["0x21c18d29"]["med_prio_gwei"], top_map["0x21c18d29"]["p90_prio_gwei"], top_map["0x21c18d29"]["pga_win_rate_pct"], False),
        ("0x4a1df1 (#2 all)", top_map["0x4a1df156"]["med_prio_gwei"], top_map["0x4a1df156"]["p90_prio_gwei"], top_map["0x4a1df156"]["pga_win_rate_pct"], False),
        ("0x176a56", top_map["0x176a56a1"]["med_prio_gwei"], top_map["0x176a56a1"]["p90_prio_gwei"], top_map["0x176a56a1"]["pga_win_rate_pct"], False),
        ("0xc9ffd4", top_map["0xc9ffd41c"]["med_prio_gwei"], top_map["0xc9ffd41c"]["p90_prio_gwei"], top_map["0xc9ffd41c"]["pga_win_rate_pct"], False),
        ("0x94f7ef", top_map["0x94f7ef03"]["med_prio_gwei"], top_map["0x94f7ef03"]["p90_prio_gwei"], top_map["0x94f7ef03"]["pga_win_rate_pct"], False),
        ("0x8d0401", top_map["0x8d04011b"]["med_prio_gwei"], top_map["0x8d04011b"]["p90_prio_gwei"], top_map["0x8d04011b"]["pga_win_rate_pct"], False),
    ]
    y1 = np.arange(len(pga_items))
    lbls1 = [x[0] for x in pga_items]
    meds = [x[1] for x in pga_items]
    p90s = [x[2] for x in pga_items]
    wrs = [x[3] for x in pga_items]

    ax1.axvline(30.0, color="#94A3B8", lw=0.8, ls=":", zorder=2)
    for yi, m, p90, wr, is_pt in zip(y1, meds, p90s, wrs, [x[4] for x in pga_items]):
        col = C_TEAL if is_pt else C_NAVY
        ax1.hlines(yi, m, max(m, p90), color=col, lw=1.8, alpha=0.78, zorder=3)
        ax1.scatter([m], [yi], color=col, s=24, zorder=4)
        ax1.scatter([p90], [yi], color=C_CORAL, marker="D", s=16, zorder=4)
        wr_col = "#B91C1C" if wr < 50 else "#1F2937"
        ax1.text(115_000, yi, f"WR {wr:.0f}%", va="center", ha="left", fontsize=5.5, fontweight="bold" if wr < 50 else "normal", color=wr_col)

    ax1.scatter([], [], color=C_TEAL, s=20, label="Median fee (linked)")
    ax1.scatter([], [], color=C_NAVY, s=20, label="Median fee (unlinked)")
    ax1.scatter([], [], color=C_CORAL, marker="D", s=16, label="p90 priority fee")
    ax1.set_xscale("log")
    ax1.set_xlim(18, 1_100_000)
    ax1.set_xticks([30, 100, 1000, 10000, 100000])
    ax1.set_xticklabels(["30", "100", "1k", "10k", "100k"], fontsize=6.5)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(lbls1, fontsize=6.1)
    ax1.set_ylim(-0.7, 10.95)
    ax1.set_xlabel("Polygon EIP-1559 Priority Fee (gwei, log scale)")
    ax1.set_title("(a) Priority-Fee Competition (499 Blocks, 3,065 Txs)")
    ax1.legend(loc="lower right", bbox_to_anchor=(0.75, 0.02), fontsize=4.9, frameon=True, facecolor="white", framealpha=0.96, labelspacing=0.18)
    hh_rev = pga["hh_pga_tx_revert_rate_pct"]
    ax1.text(
        0.02, 0.975, f"68.2% custom routers | {hh_rev:.1f}% HH tx revert\nPeak bid: 166.6k gwei | Gas: 4.9% of gross",
        transform=ax1.transAxes, ha="left", va="top", fontsize=4.8, color="#1F2937", parse_math=False,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#F8FAFC", edgecolor="#CBD5E1", alpha=0.96),
    )

    # Panel B: Archetype Net Oracle Margin vs Bond Slashes & Gas (unified terminology: Low-Freq. Trading!)
    a_order = [
        ("pt_ind", f"Ind. Trading\n(>=5k)\nWR {arch['pt_ind']['prop_wr_pct']:.3f}%"),
        ("nt_ind", f"Ind. Non-Tr.\n(>=5k)\nWR {arch['nt_ind']['prop_wr_pct']:.3f}%"),
        ("nt_small", f"Low-Freq. NT\n(<5k)\nWR {arch['nt_small']['prop_wr_pct']:.3f}%"),
        ("pt_small", f"Low-Freq. Tr.\n(<5k)\nWR {arch['pt_small']['prop_wr_pct']:.3f}%"),
    ]
    x2 = np.arange(len(a_order))
    cats2 = [x[1] for x in a_order]
    net_m = [arch[k]["est_net_oracle_pnl_usd"] / arch[k]["gross_rew_usd"] * 100.0 for k, _ in a_order]
    slash_p = [-arch[k]["slash_loss_usd"] / arch[k]["gross_rew_usd"] * 100.0 for k, _ in a_order]
    gas_p = [-arch[k]["est_gas_usd_at_eco_mean"] / arch[k]["gross_rew_usd"] * 100.0 for k, _ in a_order]

    w2 = 0.27
    ax2.axhline(0, color="#111827", lw=0.8, zorder=4)
    ax2.bar(x2 - w2, net_m, width=w2, color=C_TEAL, edgecolor="#1F2937", lw=0.45, label="Net Oracle Margin (%)", zorder=3)
    ax2.bar(x2, slash_p, width=w2, color="#B91C1C", edgecolor="#1F2937", lw=0.45, label="Bond Slashes (%)", zorder=3)
    ax2.bar(x2 + w2, gas_p, width=w2, color=C_GOLD, edgecolor="#1F2937", lw=0.45, label="Polygon Gas Burn (%)", zorder=3)

    for xi, nm, sp in zip(x2, net_m, slash_p):
        if nm >= 0:
            ax2.text(xi - w2, nm + 4, f"+{nm:.0f}%", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=C_TEAL)
        else:
            ax2.text(xi - w2, nm - 5, f"{nm:.0f}%", ha="center", va="top", fontsize=5.6, fontweight="bold", color="#B91C1C")
        ax2.text(xi, sp - 5, f"{sp:.0f}%", ha="center", va="top", fontsize=5.5, color="#B91C1C")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats2, fontsize=5.9)
    ax2.set_ylabel("% of Gross UMA Rewards")
    ax2.set_ylim(-188, 114)
    ax2.set_title("(b) Net Oracle Margin vs. Slashes & Gas by Archetype")
    ax2.legend(loc="lower left", fontsize=5.2, frameon=True, facecolor="white", framealpha=0.96)
    eco = st["oracle_net_economics"]["ecosystem_all_529"]
    sl_m = eco["slash_loss_usd"] / 1e6
    nt_m = eco["est_net_oracle_pnl_usd"] / 1e6
    ax2.text(
        0.985, 0.96, f"All 487 Entities (529 Addrs, $7.40M):\nSlashes -${sl_m:.2f}M (30.8%) = 6.3x Gas\nNet +${nt_m:.2f}M | Break-even WR ~99.8%",
        transform=ax2.transAxes, ha="right", va="top", fontsize=4.8, color="#1F2937", parse_math=False,
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFF7ED", edgecolor=C_CORAL, lw=0.6, alpha=0.96),
    )

    fig.tight_layout(pad=0.45)
    fig.savefig(FIGS / "fig4_pga_net_economics.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Wrote fig4_pga_net_economics.pdf")


def make_fig4_orderbook_microstructure() -> None:
    """2-panel figure: (A) Color-harmonized PMXT L2 stale liquidity (N=392); (B) Entity-level dispute rates w/ accurate callout."""
    pmxt = json.loads((DATA / "pmxt_stale_liquidity_summary.json").read_text())
    st = json.loads((DATA / "statistical_tests_summary.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.48), gridspec_kw={"width_ratios": [1.14, 0.96]})

    # Panel A: HARMONIZED COLORS! Feed = Navy/Blue (bars & line), No-Feed = Coral (bars & line)!
    ts_keys = ["m60", "m15", "m5", "p0", "p15", "p60"]
    ts_lbls = ["-60s", "-15s", "-5s", "0s", "+15s", "+60s"]
    x1 = np.arange(len(ts_keys))

    feed_t = pmxt["curves"]["undisputed_feed"]["t"]
    nf_t = pmxt["curves"]["undisputed_nofeed"]["t"]
    feed_r100 = [feed_t[k]["rent100_p90"] for k in ts_keys]
    feed_r99 = [feed_t[k]["rent99_p90"] for k in ts_keys]
    nf_r100 = [nf_t[k]["rent100_p90"] for k in ts_keys]
    feed_ge99 = [feed_t[k]["pct_ge99"] for k in ts_keys]
    nf_ge99 = [nf_t[k]["pct_ge99"] for k in ts_keys]

    w1 = 0.27
    ax1.bar(x1 - w1, feed_r100, width=w1, color=C_NAVY, alpha=0.90, edgecolor="#0F172A", lw=0.4, label="Feed p90 Rent <$1.00 (N=220)", zorder=3)
    ax1.bar(x1, feed_r99, width=w1, color=C_BLUE, alpha=0.88, edgecolor="#0F172A", lw=0.4, label="Feed p90 Rent <$0.99", zorder=3)
    ax1.bar(x1 + w1, nf_r100, width=w1, color=C_CORAL, alpha=0.88, edgecolor="#7C2D12", lw=0.4, label="No-Feed p90 Rent <$1.00 (N=172)", zorder=3)

    ax1.axvline(3.0, color="#111827", lw=1.0, ls=":", zorder=4)
    ax1.text(3.08, 35.5, r"$t_{\mathrm{prop}}=0$", fontsize=6.4, fontweight="bold", color="#111827")

    for xi, v in zip(x1 - w1, feed_r100):
        if v >= 1.0:
            ax1.text(xi, v + 0.8, f"${v:.1f}" if v < 10 else f"${v:.0f}", ha="center", va="bottom", fontsize=5.4, color=C_NAVY, fontweight="bold")
    ax1.text(0, feed_r99[0] + 0.8, f"${feed_r99[0]:.0f}", ha="center", va="bottom", fontsize=5.4, color=C_BLUE, fontweight="bold")
    ax1.text(0 + w1, nf_r100[0] + 0.8, f"${nf_r100[0]:.1f}", ha="center", va="bottom", fontsize=5.2, color=C_CORAL)

    ax1.set_xticks(x1)
    ax1.set_xticklabels(ts_lbls, fontsize=6.9)
    ax1.set_xlabel(r"Time relative to ProposePrice ($t - t_{\mathrm{prop}}$)")
    ax1.set_ylabel("p90 Extractable Rent (USD)", color=C_NAVY)
    ax1.set_ylim(0, 62)
    ax1.set_title("(a) Public PMXT Pre-Proposal Book Depth (N=392)")

    ax1b = ax1.twinx()
    ax1b.spines["top"].set_visible(False)
    ax1b.spines["right"].set_visible(True)
    # Harmonized line colors: Feed = Blue/Navy, No-Feed = Coral!
    ax1b.plot(x1, feed_ge99, color=C_BLUE, marker="s", ms=3.5, mec="white", mew=0.5, lw=1.5, ls="--", label="Feed: no ask <$0.99 (right)", zorder=5)
    ax1b.plot(x1, nf_ge99, color=C_CORAL, marker="o", ms=3.5, mec="white", mew=0.5, lw=1.5, ls="-.", label="No-Feed: no ask <$0.99 (right)", zorder=5)
    ax1b.set_ylabel("No Ask < $0.99 (%)", color="#334155")
    ax1b.set_ylim(20, 108)
    ax1b.tick_params(axis="y", colors="#334155")
    ax1b.grid(False)

    # Legend in wide-open center-right space (x>=2, y=10..36 on left axis — bars are <=$3 there, lines are >=85% above!)
    h1, lb1 = ax1.get_legend_handles_labels()
    h2, lb2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, lb1 + lb2, loc="center right", bbox_to_anchor=(0.99, 0.36), fontsize=4.95, frameon=True, facecolor="white", framealpha=0.97, ncol=1, labelspacing=0.18)

    # Panel B: Entity-Level Dispute & Bond-Slash Rates (unified terminology + neutral non-misleading callout, NO wrong arrow!)
    ent = st["disputes"]["by_entity_archetype"]
    ci_map = st["disputes"]["entity_boot_95ci"]
    order = [
        ("pt_ind", f"Industrial\nTrading\n(N={ent['pt_ind']['n']}, 3.18M)"),
        ("nt_ind", f"Industrial\nNon-Trad.\n(N={ent['nt_ind']['n']}, 2.03M)"),
        ("nt_small", f"Low-Freq.\nNon-Trad.\n(N={ent['nt_small']['n']}, 110k)"),
        ("pt_small", f"Low-Freq.\nTrading\n(N={ent['pt_small']['n']}, 71k)"),
    ]
    cats = [x[1] for x in order]
    disp_r = [ent[k]["pooled_disp_pct"] for k, _ in order]
    ov_r = [ent[k]["pooled_ov_pct"] for k, _ in order]
    ci_lo = [max(0.0, ent[k]["pooled_disp_pct"] - ci_map[k][0]) for k, _ in order]
    ci_hi = [max(0.0, ci_map[k][1] - ent[k]["pooled_disp_pct"]) for k, _ in order]
    x = np.arange(len(cats))
    w = 0.36
    ax2.bar(
        x - w / 2, disp_r, width=w, color=C_CORAL, edgecolor="#1F2937", lw=0.5,
        yerr=[ci_lo, ci_hi], capsize=2.4, error_kw={"elinewidth": 0.9, "ecolor": "#7C2D12", "capthick": 0.85},
        label="Dispute Rate (% +- 95% CI)", zorder=3,
    )
    ax2.bar(x + w / 2, ov_r, width=w, color=C_NAVY, edgecolor="#1F2937", lw=0.5, label="Overturned / Slashed (%)", zorder=3)
    for xi, d_v, hi_e, o_v in zip(x, disp_r, ci_hi, ov_r):
        ax2.text(xi - w / 2 - 0.03, d_v + hi_e + 0.035, f"{d_v:.2f}%", ha="center", va="bottom", fontsize=5.6, color=C_CORAL, fontweight="bold")
        ax2.text(xi + w / 2 + 0.03, o_v + 0.035, f"{o_v:.2f}%", ha="center", va="bottom", fontsize=5.6, color=C_NAVY)

    # Neutral, accurate callout box (exact 1-to-1 proposal-level FE + RivalHeldPre placebo, WCB p-values matching Sec. 5.2!)
    ax2.text(
        0.03, 0.62,
        "Within-proposer FE (N=3.25M):\n"
        "HeldPre: +0.137 pp disp. (p_WCB=0.017)\n"
        "+0.050 pp ovt. (p_WCB=0.003)\n"
        "vs. RivalHeldPre: +0.024 pp (p_WCB=0.42)\n"
        "41 pos.-aligned (39% vs 4.8% DVM)",
        transform=ax2.transAxes, ha="left", va="center", fontsize=4.65, color="#1E293B", parse_math=False,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF7ED", edgecolor=C_CORAL, lw=0.65, alpha=0.97),
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=6.1)
    ax2.set_ylabel("Share of Submitted Proposals (%)")
    ax2.set_ylim(0, 1.90)
    ax2.set_title("(b) Entity-Level Dispute & Slash Rate by Archetype")
    ax2.legend(loc="upper left", fontsize=5.6, frameon=True, facecolor="white", framealpha=0.96)

    fig.tight_layout(pad=0.45)
    fig.savefig(FIGS / "fig5_orderbook_microstructure.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Wrote fig5_orderbook_microstructure.pdf")


def main() -> None:
    make_fig1_linkage_graph()
    make_fig2_timing_did()
    make_fig3_extraction_decomp()
    make_fig4_pga_net_economics()
    make_fig4_orderbook_microstructure()
    print("DONE generating all 5 revised vector PDF figures!")


if __name__ == "__main__":
    main()
