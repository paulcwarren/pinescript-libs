#!/usr/bin/env python3
"""Read-only probe of Alpaca's free historical SIP daily bars.

Set APCA_API_KEY_ID and APCA_API_SECRET_KEY in the environment before running.
The probe requests recent adjusted daily bars for XLC and several holdings and
prints only the latest returned bar for each symbol.
"""

from datetime import datetime, timedelta, timezone
import json
import os
import sys
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


BASE_URL = "https://data.alpaca.markets/v2/stocks/bars"
SYMBOLS = ["XLC", "META", "NFLX", "TMUS"]


def main():
    key_id = os.environ.get("APCA_API_KEY_ID")
    secret_key = os.environ.get("APCA_API_SECRET_KEY")

    if not key_id or not secret_key:
        print(
            "Set APCA_API_KEY_ID and APCA_API_SECRET_KEY in your shell, "
            "then rerun this probe.",
            file=sys.stderr,
        )
        return 2

    now_utc = datetime.now(timezone.utc)
    query = urlencode(
        {
            "symbols": ",".join(SYMBOLS),
            "timeframe": "1Day",
            "start": (now_utc.date() - timedelta(days=14)).isoformat(),
            # Free accounts can query consolidated SIP history older than 15m.
            "end": (now_utc - timedelta(minutes=20))
            .isoformat()
            .replace("+00:00", "Z"),
            "limit": 10000,
            "adjustment": "all",
            "feed": "sip",
            "sort": "asc",
        }
    )
    request = Request(
        f"{BASE_URL}?{query}",
        headers={
            "APCA-API-KEY-ID": key_id,
            "APCA-API-SECRET-KEY": secret_key,
            "Accept": "application/json",
        },
    )

    try:
        with urlopen(request, timeout=30) as response:
            payload = json.load(response)
    except HTTPError as exc:
        # The body is useful for diagnosing API permissions. Never print headers.
        detail = exc.read().decode("utf-8", errors="replace")
        print(f"Alpaca returned HTTP {exc.code}: {detail}", file=sys.stderr)
        return 1
    except URLError as exc:
        print(f"Could not reach Alpaca: {exc.reason}", file=sys.stderr)
        return 1

    bars_by_symbol = payload.get("bars", {})
    print(f"Requested SIP daily bars for: {', '.join(SYMBOLS)}")
    for symbol in SYMBOLS:
        bars = bars_by_symbol.get(symbol, [])
        if not bars:
            print(f"{symbol}: no bars returned")
            continue

        bar = bars[-1]
        print(
            f"{symbol}: {bar['t']}  "
            f"O={bar['o']:.4f} H={bar['h']:.4f} "
            f"L={bar['l']:.4f} C={bar['c']:.4f}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
