"""Build the static options-wall payload from Alpaca option data.

The GitHub Pages client only receives this public, aggregated payload. Alpaca
credentials are read from the environment and are never written to the output.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, time as datetime_time, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)

ROOT = Path(__file__).resolve().parent.parent
JSON_INPUT_PATH = ROOT / "etfs.json"
JSON_OUTPUT_PATH = ROOT / "options" / "walls.js"
DATA_BASE = "https://data.alpaca.markets"
TRADING_BASE = os.getenv("APCA_TRADING_BASE_URL", "https://paper-api.alpaca.markets").rstrip("/")
TRADING_FALLBACK_BASE = (
    "https://api.alpaca.markets"
    if "paper-api" in TRADING_BASE
    else "https://paper-api.alpaca.markets"
)
OPTIONS_FEED = os.getenv("APCA_OPTIONS_FEED", "opra").lower()
REQUEST_INTERVAL_SECONDS = 0.36
CONTRACT_BATCH_SIZE = 25
PRICE_BATCH_SIZE = 100
MAX_WORKERS = 5
MAX_CHART_STRIKES = 55
PACIFIC = ZoneInfo("America/Los_Angeles")
NEW_YORK = ZoneInfo("America/New_York")

_last_request_at = 0.0
_request_lock = threading.Lock()
_active_trading_base = TRADING_BASE


class AlpacaError(RuntimeError):
    def __init__(
        self, message: str, status: int | None = None, detail: str | None = None
    ):
        super().__init__(message)
        self.status = status
        self.detail = detail


def require_credentials() -> tuple[str, str]:
    key = os.getenv("APCA_API_KEY_ID", "").strip()
    secret = os.getenv("APCA_API_SECRET_KEY", "").strip()
    if not key or not secret:
        raise RuntimeError(
            "Set GitHub Actions secrets APCA_API_KEY_ID and "
            "APCA_API_SECRET_KEY before running this workflow."
        )
    return key, secret


def api_get(base: str, path: str, params: dict[str, Any]) -> dict[str, Any]:
    """Call an Alpaca GET endpoint with pacing and retry handling."""
    global _last_request_at
    key, secret = require_credentials()
    query = urlencode({k: v for k, v in params.items() if v is not None})
    url = f"{base}{path}?{query}" if query else f"{base}{path}"
    headers = {
        "APCA-API-KEY-ID": key,
        "APCA-API-SECRET-KEY": secret,
        "Accept": "application/json",
        "User-Agent": "pinescript-libs-options-walls/1.0",
    }

    for attempt in range(5):
        with _request_lock:
            wait = REQUEST_INTERVAL_SECONDS - (time.monotonic() - _last_request_at)
            if wait > 0:
                time.sleep(wait)
            _last_request_at = time.monotonic()
        request = Request(url, headers=headers, method="GET")
        try:
            with urlopen(request, timeout=30) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            if exc.code == 429 and attempt < 4:
                retry_after = exc.headers.get("Retry-After", "")
                try:
                    delay = max(float(retry_after), 2**attempt)
                except ValueError:
                    delay = 2**attempt
                logging.warning("Alpaca rate limit; retrying in %.1f seconds", delay)
                time.sleep(delay)
                continue
            try:
                detail = exc.read().decode("utf-8")[:400]
            except Exception:
                detail = str(exc)
            raise AlpacaError(
                f"Alpaca returned HTTP {exc.code}: {detail}",
                status=exc.code,
                detail=detail,
            ) from exc
        except (URLError, TimeoutError) as exc:
            if attempt == 4:
                raise AlpacaError(f"Alpaca request failed: {exc}") from exc
            delay = 2**attempt
            logging.warning("Alpaca request issue; retrying in %s seconds", delay)
            time.sleep(delay)

    raise AlpacaError("Alpaca request failed after retries")


def chunks(values: list[str], size: int):
    for start in range(0, len(values), size):
        yield values[start : start + size]


def api_get_contracts(params: dict[str, Any]) -> dict[str, Any]:
    """Use whichever Alpaca trading endpoint matches the supplied API keys."""
    global _active_trading_base
    try:
        return api_get(_active_trading_base, "/v2/options/contracts", params)
    except AlpacaError as exc:
        if exc.status != 401:
            raise
        logging.info("Trading API rejected the configured host; trying the alternate host")
        _active_trading_base = TRADING_FALLBACK_BASE
        return api_get(_active_trading_base, "/v2/options/contracts", params)


def invalid_underlying_symbols(exc: AlpacaError) -> set[str]:
    """Extract symbols Alpaca explicitly rejects from a 422 response."""
    if exc.status != 422 or not exc.detail:
        return set()
    try:
        message = json.loads(exc.detail).get("message", "")
    except (json.JSONDecodeError, AttributeError):
        return set()

    prefix = "invalid underlying symbols:"
    if not message.lower().startswith(prefix):
        return set()
    return {
        symbol.strip().upper()
        for symbol in re.split(r"[,\s]+", message[len(prefix) :])
        if symbol.strip()
    }


def fetch_all_contracts(
    symbols: list[str], start_date: date, end_date: date
) -> list[dict[str, Any]]:
    contracts: list[dict[str, Any]] = []
    for symbol_batch in chunks(symbols, CONTRACT_BATCH_SIZE):
        pending_symbols = list(symbol_batch)
        while pending_symbols:
            page_token = None
            batch_contracts: list[dict[str, Any]] = []
            try:
                while True:
                    payload = api_get_contracts(
                        {
                            "underlying_symbols": ",".join(pending_symbols),
                            "expiration_date_gte": start_date.isoformat(),
                            "expiration_date_lte": end_date.isoformat(),
                            "status": "active",
                            "limit": 10000,
                            "page_token": page_token,
                        },
                    )
                    batch_contracts.extend(payload.get("option_contracts", []))
                    page_token = payload.get("next_page_token") or payload.get("page_token")
                    if not page_token:
                        break
            except AlpacaError as exc:
                rejected = invalid_underlying_symbols(exc) & {
                    symbol.upper() for symbol in pending_symbols
                }
                if not rejected:
                    raise
                logging.warning(
                    "Skipping Alpaca-invalid underlying symbol(s): %s",
                    ", ".join(sorted(rejected)),
                )
                pending_symbols = [
                    symbol for symbol in pending_symbols if symbol.upper() not in rejected
                ]
                continue

            contracts.extend(batch_contracts)
            break
    return contracts


def fetch_stock_spots(symbols: list[str]) -> dict[str, dict[str, Any]]:
    spots: dict[str, dict[str, Any]] = {}
    for symbol_batch in chunks(symbols, PRICE_BATCH_SIZE):
        payload = api_get(
            DATA_BASE,
            "/v2/stocks/snapshots",
            {"symbols": ",".join(symbol_batch), "feed": "iex"},
        )
        spots.update(payload)
    return spots


def fetch_option_snapshots(
    symbol: str, expiration: str, feed: str
) -> tuple[dict[str, Any], str]:
    """Fetch one underlying/expiration; fall back from OPRA to indicative."""
    active_feed = feed
    page_token = None
    snapshots: dict[str, Any] = {}
    while True:
        try:
            payload = api_get(
                DATA_BASE,
                f"/v1beta1/options/snapshots/{symbol}",
                {
                    "expiration_date": expiration,
                    "feed": active_feed,
                    "limit": 1000,
                    "page_token": page_token,
                },
            )
        except AlpacaError as exc:
            if exc.status == 403 and active_feed == "opra":
                logging.info("OPRA is unavailable for this key; using indicative feed")
                return fetch_option_snapshots(symbol, expiration, "indicative")
            raise
        snapshots.update(payload.get("snapshots", {}))
        page_token = payload.get("next_page_token")
        if not page_token:
            break
    return snapshots, active_feed


def third_friday(year: int, month: int) -> date:
    first = date(year, month, 1)
    days_to_friday = (4 - first.weekday()) % 7
    return first + timedelta(days=days_to_friday + 14)


def period_dates(expirations: set[date], today: date) -> dict[str, date | None]:
    """Resolve the page's short-term, EOW and next monthly OPEX expirations."""
    short_term = min((expiry for expiry in expirations if expiry > today), default=None)

    days_to_friday = (4 - today.weekday()) % 7
    friday = today + timedelta(days=days_to_friday)
    this_week = [exp for exp in expirations if today <= exp <= friday]
    eow = max(this_week) if this_week else None

    opex = None
    month_cursor = date(today.year, today.month, 1)
    for _ in range(5):
        monthly_friday = third_friday(month_cursor.year, month_cursor.month)
        if monthly_friday >= today and monthly_friday in expirations:
            opex = monthly_friday
            break
        holiday_adjusted = monthly_friday - timedelta(days=1)
        if holiday_adjusted >= today and holiday_adjusted in expirations:
            opex = holiday_adjusted
            break
        if month_cursor.month == 12:
            month_cursor = date(month_cursor.year + 1, 1, 1)
        else:
            month_cursor = date(month_cursor.year, month_cursor.month + 1, 1)

    return {"shortTerm": short_term, "eow": eow, "opex": opex}


def finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def black_scholes_gamma(
    spot: float, strike: float, iv: float, expiry: date, now: datetime
) -> float | None:
    """Approximate gamma for same-day options when Alpaca omits its Greek."""
    if spot <= 0 or strike <= 0 or iv <= 0:
        return None
    expiry_at_close = datetime.combine(
        expiry, datetime_time(16, 0), tzinfo=NEW_YORK
    )
    years = (expiry_at_close.astimezone(timezone.utc) - now).total_seconds() / (
        365.0 * 24.0 * 60.0 * 60.0
    )
    if years <= 0:
        return None
    sigma_root_t = iv * math.sqrt(years)
    if sigma_root_t <= 0:
        return None
    rate = 0.04
    d1 = (
        math.log(spot / strike) + (rate + (iv * iv / 2.0)) * years
    ) / sigma_root_t
    density = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    return density / (spot * sigma_root_t)


def estimate_gamma_flip(
    positions: list[dict[str, Any]], spot: float, expiry: date, now: datetime
) -> float | None:
    """Find the nearest spot where a Black-Scholes repricing changes net GEX sign."""
    if not positions:
        return None

    def net_at(candidate_spot: float) -> float:
        total = 0.0
        for position in positions:
            gamma = black_scholes_gamma(
                candidate_spot, position["strike"], position["iv"], expiry, now
            )
            if gamma is None:
                continue
            amount = gamma * position["openInterest"] * 100.0 * candidate_spot**2 * 0.01
            total += amount if position["type"] == "call" else -amount
        return total

    samples = [spot * (0.5 + i * 0.01) for i in range(101)]
    crossings: list[tuple[float, float]] = []
    previous_price = samples[0]
    previous_value = net_at(previous_price)
    for candidate in samples[1:]:
        candidate_value = net_at(candidate)
        if previous_value == 0 or candidate_value == 0 or (previous_value < 0) != (candidate_value < 0):
            crossings.append((previous_price, candidate))
        previous_price, previous_value = candidate, candidate_value

    if not crossings:
        return None
    low, high = min(crossings, key=lambda interval: abs(sum(interval) / 2.0 - spot))
    low_value = net_at(low)
    for _ in range(36):
        midpoint = (low + high) / 2.0
        middle_value = net_at(midpoint)
        if abs(middle_value) < 0.01:
            return round(midpoint, 2)
        if (low_value < 0) == (middle_value < 0):
            low, low_value = midpoint, middle_value
        else:
            high = midpoint
    return round((low + high) / 2.0, 2)


def build_period(
    expiration: date,
    contracts: list[dict[str, Any]],
    spot: float,
    snapshots: dict[str, Any],
    as_of: datetime,
) -> dict[str, Any] | None:
    contract_by_symbol = {
        item.get("symbol"): item for item in contracts if item.get("symbol")
    }
    levels: dict[float, dict[str, float]] = {}
    oi_dates: set[str] = set()
    flip_positions: list[dict[str, Any]] = []
    gamma_missing = 0
    gamma_estimated = 0
    oi_missing = 0
    used = 0

    for option_symbol, snapshot in snapshots.items():
        contract = contract_by_symbol.get(option_symbol)
        if not contract:
            continue
        strike = finite_number(contract.get("strike_price"))
        open_interest = finite_number(contract.get("open_interest"))
        if strike is None:
            continue
        if open_interest is None or open_interest <= 0:
            oi_missing += 1
            continue

        greeks = snapshot.get("greeks") or {}
        gamma = finite_number(greeks.get("gamma"))
        if gamma is None or gamma <= 0:
            implied_volatility = finite_number(snapshot.get("impliedVolatility"))
            gamma = (
                black_scholes_gamma(
                    spot, strike, implied_volatility, expiration, as_of
                )
                if implied_volatility is not None
                else None
            )
            if gamma is not None:
                gamma_estimated += 1
        if gamma is None or gamma <= 0:
            gamma_missing += 1
            continue

        contract_type = str(contract.get("type", "")).lower()
        if contract_type not in {"call", "put"}:
            continue
        implied_volatility = finite_number(snapshot.get("impliedVolatility"))
        if implied_volatility is not None and implied_volatility > 0:
            flip_positions.append(
                {
                    "strike": strike,
                    "openInterest": open_interest,
                    "iv": implied_volatility,
                    "type": contract_type,
                }
            )

        # Standard one-percent dollar gamma: gamma × OI × 100 × spot² × 1%.
        exposure = gamma * open_interest * 100.0 * spot * spot * 0.01
        if contract_type == "put":
            exposure *= -1.0
        row = levels.setdefault(strike, {"callGex": 0.0, "putGex": 0.0})
        row["callGex" if contract_type == "call" else "putGex"] += exposure
        oi_date = contract.get("open_interest_date")
        if oi_date:
            oi_dates.add(str(oi_date))
        used += 1

    if not levels:
        return None

    strike_rows = []
    for strike, exposure in levels.items():
        strike_rows.append(
            {
                "strike": strike,
                "callGex": round(exposure["callGex"], 2),
                "putGex": round(exposure["putGex"], 2),
                "netGex": round(exposure["callGex"] + exposure["putGex"], 2),
            }
        )

    calls = [row for row in strike_rows if row["callGex"] > 0]
    puts = [row for row in strike_rows if row["putGex"] < 0]
    call_wall = max(calls, key=lambda row: row["callGex"]) if calls else None
    put_wall = min(puts, key=lambda row: row["putGex"]) if puts else None
    net_gex = sum(row["netGex"] for row in strike_rows)

    # Keep the payload small while preserving the dominant profile and both walls.
    by_strength = sorted(
        strike_rows,
        key=lambda row: max(abs(row["callGex"]), abs(row["putGex"])),
        reverse=True,
    )
    keep_strikes = {row["strike"] for row in by_strength[:MAX_CHART_STRIKES]}
    if call_wall:
        keep_strikes.add(call_wall["strike"])
    if put_wall:
        keep_strikes.add(put_wall["strike"])
    chart_rows = sorted(
        (row for row in strike_rows if row["strike"] in keep_strikes),
        key=lambda row: row["strike"],
    )

    return {
        "expiration": expiration.isoformat(),
        "netGex": round(net_gex, 2),
        "callWall": call_wall["strike"] if call_wall else None,
        "putWall": put_wall["strike"] if put_wall else None,
        "gammaFlip": estimate_gamma_flip(flip_positions, spot, expiration, as_of),
        "callWallGex": call_wall["callGex"] if call_wall else None,
        "putWallGex": put_wall["putGex"] if put_wall else None,
        "openInterestDate": max(oi_dates) if oi_dates else None,
        "contractsUsed": used,
        "contractsGammaEstimated": gamma_estimated,
        "contractsMissingGamma": gamma_missing,
        "contractsMissingOpenInterest": oi_missing,
        "strikes": chart_rows,
    }


def load_tickers() -> list[str]:
    if not JSON_INPUT_PATH.exists():
        raise FileNotFoundError(f"Input configuration file not found: {JSON_INPUT_PATH}")
    config = json.loads(JSON_INPUT_PATH.read_text())
    tickers: list[str] = []
    for category in ("INDEXES", "ETFS", "EXTRA_TICKERS"):
        tickers.extend(config.get(category, []))
    return list(dict.fromkeys(str(t).strip().upper() for t in tickers if t))


def spot_from_snapshot(snapshot: dict[str, Any] | None) -> tuple[float | None, str | None]:
    if not snapshot:
        return None, None
    latest_trade = snapshot.get("latestTrade") or {}
    daily_bar = snapshot.get("dailyBar") or {}
    price = finite_number(latest_trade.get("p")) or finite_number(daily_bar.get("c"))
    timestamp = latest_trade.get("t") or daily_bar.get("t")
    return price, timestamp


def process_ticker(
    ticker: str,
    spot_payload: dict[str, Any],
    contracts_by_ticker: dict[str, list[dict[str, Any]]],
    selected_dates: dict[str, date | None],
    snapshots_cache: dict[tuple[str, str], tuple[dict[str, Any], str]],
    as_of: datetime,
    feed: str,
) -> dict[str, Any] | None:
    spot, spot_timestamp = spot_from_snapshot(spot_payload.get(ticker))
    if spot is None:
        logging.warning("%s: no Alpaca spot snapshot", ticker)
        return None

    contract_list = contracts_by_ticker.get(ticker, [])
    periods: dict[str, Any] = {}
    for label, expiry in selected_dates.items():
        if expiry is None:
            periods[label] = None
            continue
        expiry_text = expiry.isoformat()
        expiry_contracts = [
            contract for contract in contract_list
            if contract.get("expiration_date") == expiry_text
        ]
        if not expiry_contracts:
            periods[label] = None
            continue
        cache_key = (ticker, expiry_text)
        if cache_key not in snapshots_cache:
            snapshots_cache[cache_key] = fetch_option_snapshots(
                ticker, expiry_text, feed
            )
        snapshots, feed = snapshots_cache[cache_key]
        periods[label] = build_period(
            expiry, expiry_contracts, spot, snapshots, as_of
        )
        if periods[label]:
            periods[label]["feed"] = feed

    if not any(periods.values()):
        logging.warning("%s: no usable option exposure for S/T, EOW, or OPEX", ticker)
        return None
    return {
        "spot": round(spot, 2),
        "spotTimestamp": spot_timestamp,
        "periods": periods,
    }


def generate(ticker_filter: str | None = None) -> dict[str, Any]:
    require_credentials()
    tickers = load_tickers()
    if ticker_filter:
        requested = ticker_filter.upper()
        tickers = [requested]
    today = datetime.now(PACIFIC).date()
    as_of = datetime.now(timezone.utc)
    end_date = today + timedelta(days=120)

    # Batch the contract and spot lookups; option Greeks are fetched only for
    # each ticker's resolved short-term, EOW, and next OPEX expirations.
    logging.info("Loading Alpaca contract metadata for %d tickers", len(tickers))
    contracts = fetch_all_contracts(tickers, today, end_date)
    contracts_by_ticker: dict[str, list[dict[str, Any]]] = {}
    expiration_sets: dict[str, set[date]] = {}
    for contract in contracts:
        underlying = str(contract.get("underlying_symbol", "")).upper()
        try:
            expiry = date.fromisoformat(str(contract.get("expiration_date")))
        except ValueError:
            continue
        contracts_by_ticker.setdefault(underlying, []).append(contract)
        expiration_sets.setdefault(underlying, set()).add(expiry)

    periods_by_ticker = {
        ticker: period_dates(expiration_sets.get(ticker, set()), today)
        for ticker in tickers
    }

    logging.info("Loading Alpaca spot snapshots")
    spot_payload = fetch_stock_spots(tickers)

    snapshot_cache: dict[tuple[str, str], tuple[dict[str, Any], str]] = {}
    active_feed = OPTIONS_FEED
    probe = next(
        (
            (ticker, expiry)
            for ticker in tickers
            for expiry in periods_by_ticker[ticker].values()
            if expiry is not None and contracts_by_ticker.get(ticker)
        ),
        None,
    )
    if probe:
        probe_ticker, probe_expiry = probe
        probe_key = (probe_ticker, probe_expiry.isoformat())
        snapshot_cache[probe_key] = fetch_option_snapshots(
            probe_ticker, probe_expiry.isoformat(), OPTIONS_FEED
        )
        active_feed = snapshot_cache[probe_key][1]

    results: dict[str, Any] = {}
    feed_used: set[str] = set()

    # A small worker pool cuts idle HTTP latency without issuing burst traffic.
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {
            pool.submit(
                process_ticker,
                ticker,
                spot_payload,
                contracts_by_ticker,
                periods_by_ticker[ticker],
                snapshot_cache,
                as_of,
                active_feed,
            ): ticker
            for ticker in tickers
            if ticker in contracts_by_ticker and ticker in spot_payload
        }
        for future in as_completed(futures):
            ticker = futures[future]
            try:
                result = future.result()
                if result:
                    results[ticker] = result
                    for period in result["periods"].values():
                        if period:
                            feed_used.add(period.get("feed", OPTIONS_FEED))
                    logging.info(
                        "%s spot=%.2f S/T=%s EOW=%s OPEX=%s",
                        ticker,
                        result["spot"],
                        (result["periods"].get("shortTerm") or {}).get("expiration", "--"),
                        (result["periods"].get("eow") or {}).get("expiration", "--"),
                        (result["periods"].get("opex") or {}).get("expiration", "--"),
                    )
            except Exception as exc:
                logging.warning("%s skipped: %s", ticker, exc)

    payload = {
        "schemaVersion": 2,
        "generatedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "marketDate": today.isoformat(),
        "optionsFeed": sorted(feed_used) or [OPTIONS_FEED],
        "gexMethod": "gamma × open interest × 100 × spot² × 1%; calls positive, puts negative",
        "tickerCount": len(results),
        "tickers": dict(sorted(results.items())),
    }
    logging.info(
        "Generated %d tickers (%d unavailable); feeds=%s",
        len(results), len(tickers) - len(results), sorted(feed_used),
    )
    return payload


def write_payload(payload: dict[str, Any], output_path: Path) -> None:
    serialized = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    output_path.write_text(f"const wallsData = {serialized};\n")
    logging.info("Wrote %s (%d bytes)", output_path, output_path.stat().st_size)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Alpaca-based options GEX walls")
    parser.add_argument("-t", "--ticker", help="Generate one ticker for a quick local preview")
    parser.add_argument(
        "-o", "--output", type=Path,
        help="Output JavaScript file (defaults to walls-preview.js for --ticker, otherwise walls.js)",
    )
    args = parser.parse_args()
    output_path = args.output or (
        ROOT / "options" / "walls-preview.js" if args.ticker else JSON_OUTPUT_PATH
    )
    write_payload(generate(args.ticker), output_path)


if __name__ == "__main__":
    main()
