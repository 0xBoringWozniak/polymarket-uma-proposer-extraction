"""Full all-time on-chain census of Polymarket's Managed Optimistic Oracle V2 (MOOV2: 0x2c0367a9...)
from block 75,000,000 (Aug 2025) to head (Dec 2026).

Single-pass eth_getLogs fetching ProposePrice, DisputePrice, and Settle simultaneously,
checkpointed in 1,000,000-block partitions under data/moov2_parts/.
"""
import datetime as dt
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
import polars as pl
from eth_utils import keccak

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PARTS = DATA / "moov2_parts"
PARTS.mkdir(parents=True, exist_ok=True)

RPC = "https://rpc-mainnet.matic.quiknode.pro"
MOOV2 = "0x2c0367a9db231ddebd88a94b4f6461a6e47c58b1"

TOPIC_PROPOSE = "0x6e51dd00371aabffa82cd401592f76ed51e98a9ea4b58751c70463a2c78b5ca1"
TOPIC_DISPUTE = "0x" + keccak(text="DisputePrice(address,address,address,bytes32,uint256,bytes,int256)").hex()
TOPIC_SETTLE = "0x" + keccak(text="Settle(address,address,address,bytes32,uint256,bytes,int256,uint256)").hex()

START_BLOCK = 75_000_000


def rpc_call(http: httpx.Client, method: str, params: list[Any]) -> Any:
    last = None
    for i in range(8):
        try:
            r = http.post(RPC, json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
            if r.status_code == 429:
                time.sleep(1.5 + 2.0 * i)
                continue
            j = r.json()
            if "error" not in j:
                return j["result"]
            last = j["error"]
            msg = str(last).lower()
            if any(k in msg for k in ("more than", "limit", "too many", "range", "size")):
                raise ValueError(f"range_error: {last}")
        except ValueError:
            raise
        except Exception as e:
            last = e
        time.sleep(1.0 + 1.5 * i)
    raise RuntimeError(f"rpc {method} failed: {last}")


def extract_title(anc: bytes) -> str:
    text = anc.decode(errors="replace")
    if text.startswith("{"):
        try:
            return str(json.loads(text).get("title") or "")[:200]
        except Exception:
            return ""
    if text.startswith("q: title: "):
        e = text.find(", description:")
        return (text[10:e] if e != -1 else text[10:210])[:200]
    return ""


def decode_event(lg: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    t0 = lg["topics"][0].lower()
    d = bytes.fromhex(lg["data"][2:])

    def w(i: int, signed: bool = False) -> int:
        return int.from_bytes(d[32 * i : 32 * i + 32], "big", signed=signed)

    off = w(2)
    n = int.from_bytes(d[off : off + 32], "big")
    anc = d[off + 32 : off + 32 + n]
    qid = "0x" + keccak(anc).hex()
    ts = int(lg["blockTimestamp"], 16)
    blk = int(lg["blockNumber"], 16)
    tx = lg["transactionHash"]
    req = "0x" + lg["topics"][1][-40:].lower()
    prop = "0x" + lg["topics"][2][-40:].lower()

    if t0 == TOPIC_PROPOSE.lower():
        return "propose", {
            "qid": qid,
            "title": extract_title(anc),
            "ts": ts,
            "block": blk,
            "tx_idx": int(lg.get("transactionIndex", "0x0"), 16),
            "log_idx": int(lg.get("logIndex", "0x0"), 16),
            "tx": tx,
            "requester": req,
            "proposer": prop,
            "price": w(3, signed=True) / 1e18,
            "expiration": w(4),
        }
    elif t0 == TOPIC_DISPUTE.lower():
        return "dispute", {
            "qid": qid,
            "title": extract_title(anc),
            "ts": ts,
            "block": blk,
            "tx": tx,
            "requester": req,
            "proposer": prop,
            "disputer": "0x" + lg["topics"][3][-40:].lower(),
            "price": w(3, signed=True) / 1e18,
        }
    else:  # Settle
        payout = w(4) / 1e6
        disp = "0x" + lg["topics"][3][-40:].lower()
        return "settle", {
            "qid": qid,
            "ts": ts,
            "block": blk,
            "tx": tx,
            "requester": req,
            "proposer": prop,
            "disputer": disp,
            "price": w(3, signed=True) / 1e18,
            "payout": payout,
        }


def fetch_subchunk(lo: int, hi: int) -> tuple[list[dict], list[dict], list[dict]]:
    with httpx.Client(timeout=60.0) as http:
        def _get(a: int, b: int) -> list[dict]:
            try:
                return rpc_call(
                    http,
                    "eth_getLogs",
                    [{
                        "fromBlock": hex(a),
                        "toBlock": hex(b),
                        "address": [MOOV2],
                        "topics": [[TOPIC_PROPOSE, TOPIC_DISPUTE, TOPIC_SETTLE]],
                    }],
                )
            except ValueError:
                if b - a <= 200:
                    raise
                mid = (a + b) // 2
                return _get(a, mid) + _get(mid + 1, b)

        raw = _get(lo, hi)
        props, disps, setts = [], [], []
        for lg in raw:
            kind, row = decode_event(lg)
            if kind == "propose":
                props.append(row)
            elif kind == "dispute":
                disps.append(row)
            else:
                setts.append(row)
        return props, disps, setts


def main() -> None:
    t0 = time.time()
    with httpx.Client(timeout=30.0) as http:
        head = int(rpc_call(http, "eth_blockNumber", []), 16)
        head_ts = int(rpc_call(http, "eth_getBlockByNumber", [hex(head), False])["timestamp"], 16)
    print(f"MOOV2 census: {START_BLOCK:,} -> {head:,} ({dt.datetime.fromtimestamp(head_ts, dt.UTC)})", flush=True)

    part_bounds = [(b, min(b + 999_999, head)) for b in range(START_BLOCK, head + 1, 1_000_000)]
    for idx, (plo, phi) in enumerate(part_bounds):
        p_prop = PARTS / f"propose_{plo}.parquet"
        p_disp = PARTS / f"dispute_{plo}.parquet"
        p_sett = PARTS / f"settle_{plo}.parquet"
        if p_prop.exists() and p_disp.exists() and p_sett.exists():
            continue

        chunks = [(b, min(b + 4_999, phi)) for b in range(plo, phi + 1, 5_000)]
        props, disps, setts = [], [], []
        with ThreadPoolExecutor(max_workers=10) as ex:
            futs = [ex.submit(fetch_subchunk, a, b) for a, b in chunks]
            for f in as_completed(futs):
                pr, dp, st = f.result()
                props.extend(pr)
                disps.extend(dp)
                setts.extend(st)

        # Write partition parquets (even if empty, write schema-valid empty frame)
        (pl.DataFrame(props, infer_schema_length=None) if props else pl.DataFrame(schema={
            "qid": pl.String, "title": pl.String, "ts": pl.Int64, "block": pl.Int64,
            "tx_idx": pl.Int64, "log_idx": pl.Int64, "tx": pl.String,
            "requester": pl.String, "proposer": pl.String, "price": pl.Float64, "expiration": pl.Int64,
        })).write_parquet(p_prop)

        (pl.DataFrame(disps, infer_schema_length=None) if disps else pl.DataFrame(schema={
            "qid": pl.String, "title": pl.String, "ts": pl.Int64, "block": pl.Int64,
            "tx": pl.String, "requester": pl.String, "proposer": pl.String,
            "disputer": pl.String, "price": pl.Float64,
        })).write_parquet(p_disp)

        (pl.DataFrame(setts, infer_schema_length=None) if setts else pl.DataFrame(schema={
            "qid": pl.String, "ts": pl.Int64, "block": pl.Int64, "tx": pl.String,
            "requester": pl.String, "proposer": pl.String, "disputer": pl.String,
            "price": pl.Float64, "payout": pl.Float64,
        })).write_parquet(p_sett)

        print(
            f"  part {idx+1:2d}/{len(part_bounds)} [{plo:,}..{phi:,}]: "
            f"props={len(props):7,}, disps={len(disps):4,}, setts={len(setts):7,} ({time.time()-t0:.1f}s)",
            flush=True,
        )

    # Build consolidated summary tables (disputes + per-proposer all-time leaderboard)
    all_disp = pl.concat([pl.read_parquet(p) for p in sorted(PARTS.glob("dispute_*.parquet"))]).sort(["block"])
    all_disp.write_parquet(DATA / "moov2_all_disputes.parquet")

    # Stream-aggregate proposer stats across all parts (low RAM!)
    prop_aggs = []
    for p in sorted(PARTS.glob("propose_*.parquet")):
        df = pl.read_parquet(p, columns=["proposer", "ts", "price", "requester"])
        if df.height == 0:
            continue
        prop_aggs.append(df.group_by("proposer").agg(
            n_props=pl.len(),
            n_bin=pl.col("price").is_in([0.0, 1.0]).sum(),
            first_ts=pl.col("ts").min(),
            last_ts=pl.col("ts").max(),
        ))
    proposer_props = (
        pl.concat(prop_aggs)
        .group_by("proposer")
        .agg(
            n_props=pl.col("n_props").sum(),
            n_bin=pl.col("n_bin").sum(),
            first_ts=pl.col("first_ts").min(),
            last_ts=pl.col("last_ts").max(),
        )
    )

    sett_aggs = []
    ZERO = "0x" + "0" * 40
    for p in sorted(PARTS.glob("settle_*.parquet")):
        df = pl.read_parquet(p, columns=["proposer", "disputer", "payout", "ts"])
        if df.height == 0:
            continue
        df = df.with_columns(
            (pl.col("disputer") == ZERO).alias("undisputed"),
            pl.when(pl.col("disputer") != ZERO).then(0.0)
              .when((pl.col("payout") >= 750.0) & (pl.col("payout") < 775.0)).then(pl.col("payout") - 750.0)
              .when((pl.col("payout") >= 500.0) & (pl.col("payout") < 550.0)).then(pl.col("payout") - 500.0)
              .when((pl.col("payout") >= 100.0) & (pl.col("payout") < 120.0)).then(pl.col("payout") - 100.0)
              .when(pl.col("payout") < 50.0).then(pl.col("payout"))
              .otherwise(0.0).alias("est_reward"),
        )
        sett_aggs.append(df.group_by("proposer").agg(
            n_settled=pl.len(),
            n_undisputed=pl.col("undisputed").sum(),
            gross_reward_usd=pl.col("est_reward").sum(),
        ))
    proposer_setts = (
        pl.concat(sett_aggs)
        .group_by("proposer")
        .agg(
            n_settled=pl.col("n_settled").sum(),
            n_undisputed=pl.col("n_undisputed").sum(),
            gross_reward_usd=pl.col("gross_reward_usd").sum(),
        )
    )

    disp_aggs = all_disp.group_by("proposer").agg(n_disputed=pl.len())

    leaderboard = (
        proposer_props
        .join(proposer_setts, on="proposer", how="left")
        .join(disp_aggs, on="proposer", how="left")
        .with_columns(
            pl.col("n_settled").fill_null(0),
            pl.col("n_undisputed").fill_null(0),
            pl.col("gross_reward_usd").fill_null(0.0).round(2),
            pl.col("n_disputed").fill_null(0),
        )
        .sort("n_props", descending=True)
    )
    leaderboard.write_parquet(DATA / "moov2_proposer_leaderboard.parquet")
    (DATA / "moov2_census_meta.json").write_text(json.dumps({
        "start_block": START_BLOCK, "head_block": head, "head_ts": head_ts,
        "unique_proposers": leaderboard.height,
        "total_proposals": int(leaderboard["n_props"].sum()),
        "total_settled": int(leaderboard["n_settled"].sum()),
        "total_disputes": int(all_disp.height),
        "total_gross_reward_usd": round(float(leaderboard["gross_reward_usd"].sum()), 2),
        "elapsed_s": round(time.time() - t0, 1),
    }, indent=2))
    print(f"\nDONE MOOV2 CENSUS in {time.time()-t0:.1f}s!", flush=True)
    print(f"  Unique proposers: {leaderboard.height:,}")
    print(f"  Total proposals:  {int(leaderboard['n_props'].sum()):,}")
    print(f"  Total settled:    {int(leaderboard['n_settled'].sum()):,}")
    print(f"  Total disputes:   {all_disp.height:,}")
    print(f"  Total rewards:    ${leaderboard['gross_reward_usd'].sum():,.2f}")
    print(leaderboard.head(25))


if __name__ == "__main__":
    main()
