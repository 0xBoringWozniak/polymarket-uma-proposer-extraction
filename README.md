# When the Oracle Trades: Replication Code & Cluster Registry

Public replication scripts and pseudonymized 258-cluster registry for *When the Oracle Trades: Vertical Integration, Oracle Economics, and Governance Risk on Polymarket* (Anatoly Krestenko, Rostislav Berezovskiy, and Aleksandr Pchelintsev).

All scripts use exclusively public Polygon PoS RPC logs (through block 99,226,516), Polymarket APIs, the public HuggingFace PMXT L2 archive, and Binance `POLUSDT` daily closes.

## Layout

- `collect/` — MOOV2 census, `CREATE2` + ERC-20 attribution, trade tapes, API cross-check, and Polygon PGA gas sample.
- `analysis/` — reconciliation, PMXT L2 depth audit, panel FE / TOST / WCB regressions, dispute audits, and figure generation.
- `registry/cluster_registry.csv` — 258 linked clusters (`>=5k` industrial handles only; `<5k` accounts pseudonymized as `LowFreq_Cluster_NNN`).

## Reproduction

```bash
uv sync

# 1. Data collection
uv run python collect/01_moov2_census.py
uv run python collect/02_discover_proposer_traders.py
uv run python collect/02c_cryptographic_proxy_census.py
uv run python collect/02e_analyze_erc20_graph.py
uv run python collect/02b_statistical_and_oov2_discovery.py
uv run python collect/02d_fetch_crypto_tapes.py
uv run python collect/02f_build_clean_clusters_and_fetch_missing_tapes.py
uv run python collect/02g_official_pnl_crosscheck.py
uv run python collect/02h_polygon_pga_gas_wars.py

# 2. Analysis & figures
uv run python analysis/03_full_reconciliation.py
uv run python analysis/03b_pmxt_stale_liquidity.py
uv run python analysis/03c_statistical_tests_and_strict_disputes.py
uv run python analysis/03d_review_revisions.py
uv run python analysis/03e_review_followup.py
uv run python analysis/03f_final_polish_checks.py
uv run python analysis/03g_final_audit_fixes.py
uv run python analysis/04_build_figures.py
```
