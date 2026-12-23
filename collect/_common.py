"""Self-contained public RPC, Gamma API, and Polymarket Data API v2 helpers.
No private credentials or proprietary dependencies required for reproduction.
"""
import time
from collections.abc import Iterator
from typing import Any

import httpx

RPC_URL = "https://rpc-mainnet.matic.quiknode.pro"
GAMMA_URL = "https://gamma-api.polymarket.com"
DATA_API_URL = "https://data-api.polymarket.com"
CLOB_URL = "https://clob.polymarket.com"
USER_AGENT = "polymarket-uma-proposer-research/0.1"

# Verified Polygon mainnet addresses
MOOV2 = "0x2c0367a9db231ddebd88a94b4f6461a6e47c58b1"
OOV2 = "0xee3afe347d5c74317041e2618c49534daf887c24"
USDC_E = "0x2791bca1f2de4661ed88a30c99a7a9449aa84174"
USDC = "0x3c499c542cef5e3811e1192ce70d8cc03d5c3359"
PUSD = "0xc011a7e12a19f7b1f670d46f03b03f3342e82dfb"

TOPIC_TRANSFER = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"
TOPIC_PROPOSE = "0x6e51dd00371aabffa82cd401592f76ed51e98a9ea4b58751c70463a2c78b5ca1"

# Public protocol/bridge infrastructure excluded from private fund-flow clustering
KNOWN_INFRA = {
    "0x0000000000000000000000000000000000000000",
    MOOV2, OOV2, USDC_E, USDC, PUSD,
    "0x4bfb41d5b3570defd03c39a9a4d8de6bd8b8982e",  # CTF Exchange
    "0xc5d563a36ae78145c45a50134d48a1215220f80a",  # NegRisk CTF Exchange
    "0x4d97dcd97ec945f40cf65f87097ace5ea0476045",  # ConditionalTokens (CTF)
    "0xd91e80cf2e7be2e162c6513ced06f1dd0da35296",  # NegRisk Adapter
    "0x65070be91477460d8a7aeeb94ef92fe056c2f2a7",  # UmaCtfAdapter v3
    "0x69c47de9d4d3dad79590d61b9e05918e03775f24",  # NegRisk UmaCtfAdapter
    "0x2f5e3684cb1f318ec51b00edba38d79ac2c0aa9d",  # Old NegRisk Adapter
    "0x157ce2d672854c848c9b79c49a8cc6cc89176a49",  # UmaCtfAdapter v2
    "0x6a9d222616c90fca5754cd1333cfd9b7fb6a4f74",  # UmaCtfAdapter v1
    "0x632da7ecad445c090dafe1b03c24c113bd0edd13",  # Polymarket UI gasless proposal relay
    "0xe111180000d2663c0091e4f400237545b87b996b",  # Polymarket operator relayer
    "0x78769d50be1763ed1ca0d5e878d93f05aabff29e",  # Fee module
    "0xe3f18acc55091e2c48d883fc8c8413319d4ab7b0",  # NegRisk fee module
    "0xf70da97812cb96acdf810712aa562db8dfa3dbef",  # Relay solver
    "0x4cd00e387622c35bddb9b4c962c136462338bc31",  # Relay receiver
    "0xb92fe925dc43a0ecde6c8b1a2709c170ec4fff4f",  # Public bridge/swap contract (1,455 senders in 5d)
    "0x000000000022d473030f116ddee9f6b43ac78ba3",  # Permit2
}


def pad32(addr: str) -> str:
    return "0x" + "0" * 24 + addr.lower().replace("0x", "")


def rpc_call(http: httpx.Client, method: str, params: list[Any], retries: int = 8) -> Any:
    last = None
    for i in range(retries):
        try:
            r = http.post(RPC_URL, json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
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
        time.sleep(0.8 + 1.5 * i)
    raise RuntimeError(f"RPC {method} failed: {last}")


def iter_user_trades_v2(
    user: str,
    taker_only: bool = False,
    limit: int = 500,
    max_pages: int = 500,
    min_ts: int = 0,
) -> Iterator[dict[str, Any]]:
    """Cursor-paginate historical Polymarket Data API v2 trades for `user` (newest -> oldest)."""
    headers = {"Accept": "application/json", "User-Agent": USER_AGENT}
    cursor: str | None = None
    with httpx.Client(base_url=DATA_API_URL, headers=headers, timeout=30.0) as c:
        for _ in range(max_pages):
            params: dict[str, str] = {
                "user": user.lower(),
                "limit": str(limit),
                "taker_only": "true" if taker_only else "false",
            }
            if cursor:
                params["cursor"] = cursor
            j = None
            for attempt in range(5):
                try:
                    r = c.get("/v2/trades", params=params)
                    if r.status_code == 429:
                        time.sleep(1.5 + attempt * 1.5)
                        continue
                    if r.status_code == 200:
                        j = r.json()
                        break
                    if r.status_code in (400, 404):
                        return
                except Exception:
                    time.sleep(1.0 + attempt)
            if not j:
                break
            rows = j.get("data") or []
            if not rows:
                break
            yield from rows
            if min_ts > 0:
                oldest = min(int(r.get("timestamp") or 0) for r in rows)
                if oldest < min_ts:
                    break
            pag = j.get("pagination") or j.get("meta") or {}
            cursor = pag.get("next_cursor")
            if not cursor or not pag.get("has_more"):
                break
