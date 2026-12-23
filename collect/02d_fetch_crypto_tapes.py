"""Fast parallel all-time Data API v2 tape fetcher for ALL cryptographically linked MOOV2
proposer-trader wallets (Channel 1 Direct + Channel 2c CREATE2 Safe/Magic Proxies + known ERC-20 clusters).
Caches each wallet to data/tapes/<wallet>.parquet so Stage 3 reconciliation runs instantaneously.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "collect"))
from _common import iter_user_trades_v2  # noqa: E402

DATA = ROOT / "data"
TAPES = DATA / "tapes"
TAPES.mkdir(parents=True, exist_ok=True)


def fetch_one(wallet: str) -> tuple[str, int]:
    w = wallet.lower()
    out_p = TAPES / f"{w}.parquet"
    if out_p.exists():
        return w, pl.read_parquet(out_p, columns=["ts"]).height

    # Fetch all trades back to 2025-07-01 (1 month before MOOV2 launch on 2025-08-01), up to 500 pages = 250k fills
    rows = list(iter_user_trades_v2(w, taker_only=False, limit=500, max_pages=500, min_ts=1751328000))
    if not rows:
        df = pl.DataFrame(schema={
            "wallet": pl.String, "cid": pl.String, "asset": pl.String, "side": pl.String,
            "outcome": pl.String, "price": pl.Float64, "size": pl.Float64, "ts": pl.Int64,
            "tx": pl.String, "title": pl.String, "slug": pl.String,
        })
    else:
        parsed = []
        for r in rows:
            parsed.append({
                "wallet": w,
                "cid": (r.get("condition_id") or r.get("conditionId") or r.get("market") or "").lower(),
                "asset": str(r.get("token_id") or r.get("asset") or ""),
                "side": (r.get("side") or "").upper(),
                "outcome": str(r.get("outcome") or ""),
                "price": float(r.get("price") or 0.0),
                "size": float(r.get("size") or 0.0),
                "ts": int(r.get("timestamp") or 0),
                "tx": (r.get("transaction_hash") or r.get("transactionHash") or "").lower(),
                "title": str(r.get("title") or "")[:200],
                "slug": str(r.get("slug") or ""),
            })
        df = pl.DataFrame(parsed).unique(subset=["tx", "asset", "side", "size", "price", "ts"])
    df.write_parquet(out_p)
    return w, df.height


def main() -> None:
    t0 = time.time()
    ch1 = pl.read_parquet(DATA / "ch1_direct_proposer_traders.parquet").filter(pl.col("has_trades"))
    ch2c = pl.read_parquet(DATA / "ch2c_crypto_proxy_census.parquet").filter(pl.col("has_trades"))
    wallets = sorted(
        set(ch1["addr"].to_list())
        | set(ch2c["proxy"].to_list())
    )
    print(f"Fetching all-time Data API v2 tapes for {len(wallets)} wallets...", flush=True)
    tot_fills = 0
    done = 0
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(fetch_one, w): w for w in wallets}
        for f in as_completed(futs):
            done += 1
            w, n = f.result()
            tot_fills += n
            if done % 40 == 0 or done == len(wallets):
                print(f"  tapes {done:3d}/{len(wallets)} | total fills={tot_fills:,} ({time.time()-t0:.1f}s)", flush=True)
    print(f"DONE fetching {len(wallets)} wallet tapes ({tot_fills:,} total fills) in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
