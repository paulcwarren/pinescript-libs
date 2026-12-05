#!/usr/bin/env python3
"""
TradingView-inspired GICS Sector Candles + SMA22 Breadth Dashboard.

- Daily candlesticks for each sector ETF.
- Breadth = percentage of top holdings above their own SMA22.
- Displayed breadth smoothed with a 5-period EMA.
- One year displayed, with extra history for SMA warm-up.
- No weekend gaps: x-axis contains trading sessions only.
- Synchronized dotted vertical and horizontal crosshairs across both panels.
- No hover labels or zoom/pan interaction.
- Monthly x-axis labels displayed horizontally as "Oct 2026", "Nov 2026", etc.
- Sector charts dynamically ranked by the five-session change in EMA5 breadth.
- Highest positive breadth change appears first.
"""

from datetime import datetime, timedelta, timezone
from getpass import getpass
import json
import logging
import math
import os
from pathlib import Path
import sys
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import webbrowser
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yfinance as yf


# ============================================================
# CONFIGURATION
# ============================================================

SECTORS = {
    "Technology": "XLK",
    "Health Care": "XLV",
    "Financials": "XLF",
    "Consumer Discretionary": "XLY",
    "Communication Services": "XLC",
    "Industrials": "XLI",
    "Consumer Staples": "XLP",
    "Energy": "XLE",
    "Utilities": "XLU",
    "Real Estate": "XLRE",
    "Materials": "XLB",
    "Semicondictors": "SOXX",
    "Cloud": "CLOU",
    "Software": "IGV",
    "Biotech": "XBI",
    "Regional Banking": "KRE",
    "Insurance": "KIE",
    "Capital Markets": "KCE",
    "Homebuilders": "XHB",
}

TOP_N_HOLDINGS = 10
SMA_LENGTH = 22
BREADTH_EMA_LENGTH = 5
BREADTH_CHANGE_SESSIONS = 5
DI_LENGTH = 15
ADX_SMOOTHING = 15

HISTORY_YEARS = 2
DISPLAY_YEARS = 1
OUTPUT_HTML = Path(__file__).resolve().parents[2] / "sector_breadth_dashboard.html"
AUTO_OPEN_BROWSER = True
SHOW_ETF_SMA22 = False
SHOW_20_80_LINES = True

CHART_BACKGROUND = "#131722"
PANEL_BACKGROUND = "#131722"
GRID_COLOR = "#2A2E39"
TEXT_COLOR = "#D1D4DC"
TITLE_COLOR = "#FFFFFF"
UP_COLOR = "#26A69A"
DOWN_COLOR = "#EF5350"
BREADTH_COLOR = "#B388FF"
LEADING_BREADTH_COLOR = "#4CAF50"
WEAKENING_BREADTH_COLOR = "#FF9800"
LAGGING_BREADTH_COLOR = "#EF5350"
IMPROVING_BREADTH_COLOR = "#CDDC39"
REFERENCE_COLOR = "#787B86"
CROSSHAIR_COLOR = "#A0A4AD"
PLUS_DI_COLOR = "#4CAF50"
MINUS_DI_COLOR = "#EF5350"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)


# ============================================================
# DATA
# ============================================================

def get_top_holdings(etf, limit=TOP_N_HOLDINGS):
    """Return the current top holdings for an ETF."""
    try:
        holdings = yf.Ticker(etf).funds_data.top_holdings

        if holdings is None or holdings.empty:
            logging.warning("No holdings returned for %s", etf)
            return []

        symbols = [
            str(symbol).strip()
            for symbol in holdings.index
            if str(symbol).strip()
        ]
        return list(dict.fromkeys(symbols))[:limit]

    except Exception as exc:
        logging.warning(
            "Could not retrieve holdings for %s: %s", etf, exc
        )
        return []


def get_alpaca_credentials():
    """Read Alpaca credentials from the environment or a hidden terminal prompt."""
    key_id = os.environ.get("APCA_API_KEY_ID")
    secret_key = os.environ.get("APCA_API_SECRET_KEY")

    if (not key_id or not secret_key) and not sys.stdin.isatty():
        raise RuntimeError(
            "Set APCA_API_KEY_ID and APCA_API_SECRET_KEY, or run from a "
            "terminal to enter them securely when prompted."
        )

    if not key_id:
        key_id = getpass("Alpaca API key ID: ")
    if not secret_key:
        secret_key = getpass("Alpaca API secret: ")

    if not key_id or not secret_key:
        raise RuntimeError("Both Alpaca API credentials are required.")

    return key_id, secret_key


def download_prices(tickers, key_id, secret_key):
    """Download split- and dividend-adjusted daily OHLC prices from Alpaca."""
    tickers = list(dict.fromkeys(tickers))

    if not tickers:
        return pd.DataFrame()

    # Yahoo writes share-class symbols with a hyphen (BRK-B); Alpaca uses a
    # dot (BRK.B). Keep a reverse map so the rest of the dashboard can use
    # the original holdings symbols unchanged.
    alpaca_to_source_ticker = {
        ticker.replace("-", "."): ticker
        for ticker in tickers
    }
    alpaca_tickers = list(alpaca_to_source_ticker)

    market_date = datetime.now(ZoneInfo("America/New_York")).date()
    try:
        start_date = market_date.replace(year=market_date.year - HISTORY_YEARS)
    except ValueError:
        # Handle February 29 when looking back across a non-leap year.
        start_date = market_date.replace(
            year=market_date.year - HISTORY_YEARS,
            day=28,
        )

    end_time = datetime.now(timezone.utc) - timedelta(minutes=20)
    query = {
        "symbols": ",".join(alpaca_tickers),
        "timeframe": "1Day",
        "start": start_date.isoformat(),
        "end": end_time.isoformat().replace("+00:00", "Z"),
        "limit": 10000,
        "adjustment": "all",
        "feed": "sip",
        "sort": "asc",
    }
    bars_by_ticker = {}

    try:
        while True:
            request = Request(
                "https://data.alpaca.markets/v2/stocks/bars?"
                + urlencode(query),
                headers={
                    "APCA-API-KEY-ID": key_id,
                    "APCA-API-SECRET-KEY": secret_key,
                    "Accept": "application/json",
                },
            )
            with urlopen(request, timeout=60) as response:
                payload = json.load(response)

            for ticker, bars in payload.get("bars", {}).items():
                source_ticker = alpaca_to_source_ticker.get(ticker, ticker)
                bars_by_ticker.setdefault(source_ticker, []).extend(bars)

            page_token = payload.get("next_page_token")
            if not page_token:
                break
            query["page_token"] = page_token

    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        logging.error("Alpaca price request failed (HTTP %s): %s", exc.code, detail)
        return pd.DataFrame()
    except (URLError, TimeoutError, json.JSONDecodeError) as exc:
        logging.error("Alpaca price download failed: %s", exc)
        return pd.DataFrame()

    records = []
    for ticker, bars in bars_by_ticker.items():
        for bar in bars:
            records.append(
                {
                    "Date": bar["t"],
                    "Ticker": ticker,
                    "Open": bar["o"],
                    "High": bar["h"],
                    "Low": bar["l"],
                    "Close": bar["c"],
                }
            )

    if not records:
        return pd.DataFrame()

    prices = pd.DataFrame.from_records(records)
    prices["Date"] = pd.to_datetime(prices["Date"], utc=True).dt.tz_localize(None)
    prices = prices.set_index(["Date", "Ticker"])
    prices = prices.unstack("Ticker")
    prices.columns = prices.columns.swaplevel(0, 1)

    return prices.sort_index().sort_index(axis=1)


def extract_field(data, ticker, field):
    """Extract a field from single- or multi-ticker OHLC data."""
    if data is None or data.empty:
        return pd.Series(dtype=float)

    try:
        if isinstance(data.columns, pd.MultiIndex):
            if (ticker, field) in data.columns:
                series = data[(ticker, field)]
            elif (field, ticker) in data.columns:
                series = data[(field, ticker)]
            else:
                return pd.Series(dtype=float)
        else:
            if field not in data.columns:
                return pd.Series(dtype=float)
            series = data[field]

        return pd.to_numeric(series, errors="coerce").dropna()

    except Exception:
        return pd.Series(dtype=float)


def calculate_breadth(holdings, price_data):
    """
    Calculate equal-weighted breadth.

    Raw breadth is the percentage of available holdings whose
    closing price is strictly above their own SMA22.
    Holdings without sufficient history are excluded from the
    denominator for that day.
    """
    above_sma = []

    for ticker in holdings:
        close = extract_field(price_data, ticker, "Close")

        if close.empty:
            logging.warning(
                "No closing-price data for holding %s", ticker
            )
            continue

        sma = close.rolling(
            window=SMA_LENGTH,
            min_periods=SMA_LENGTH,
        ).mean()

        valid = close.notna() & sma.notna()
        above = (close > sma).where(valid)
        above_sma.append(above.rename(ticker))

    if not above_sma:
        return pd.Series(dtype=float)

    matrix = pd.concat(above_sma, axis=1)
    valid_count = matrix.notna().sum(axis=1)
    above_count = matrix.fillna(False).sum(axis=1)
    denominator = valid_count.where(valid_count > 0)

    breadth = (above_count / denominator) * 100
    breadth.name = "Breadth"

    return breadth


def smooth_breadth(breadth):
    """Smooth raw breadth with an EMA over trading sessions."""
    if breadth.empty:
        return breadth

    return breadth.ewm(
        span=BREADTH_EMA_LENGTH,
        adjust=False,
        min_periods=1,
    ).mean().rename("Breadth EMA5")


def wilder_rma(values, length):
    """Wilder's RMA, seeded with the first full-window simple average."""
    values = pd.to_numeric(values, errors="coerce").astype(float)
    result = pd.Series(float("nan"), index=values.index, dtype=float)
    seed = values.rolling(window=length, min_periods=length).mean()
    seed_index = seed.first_valid_index()

    if seed_index is None:
        return result

    seed_position = values.index.get_loc(seed_index)
    result.iloc[seed_position] = seed.loc[seed_index]

    for position in range(seed_position + 1, len(values)):
        value = values.iloc[position]
        previous = result.iloc[position - 1]
        if pd.isna(value):
            result.iloc[position] = previous
        else:
            result.iloc[position] = (
                previous * (length - 1) + value
            ) / length

    return result


def calculate_dmi(ohlc):
    """Calculate Wilder +DI, -DI, and ADX from one ETF's daily OHLC."""
    high = ohlc["High"]
    low = ohlc["Low"]
    close = ohlc["Close"]

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = up_move.where(
        (up_move > down_move) & (up_move > 0),
        0.0,
    )
    minus_dm = down_move.where(
        (down_move > up_move) & (down_move > 0),
        0.0,
    )

    previous_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    smoothed_tr = wilder_rma(true_range, DI_LENGTH)
    smoothed_plus_dm = wilder_rma(plus_dm, DI_LENGTH)
    smoothed_minus_dm = wilder_rma(minus_dm, DI_LENGTH)

    plus_di = (100 * smoothed_plus_dm / smoothed_tr).rename("+DI")
    minus_di = (100 * smoothed_minus_dm / smoothed_tr).rename("-DI")
    di_sum = plus_di + minus_di
    dx = (100 * (plus_di - minus_di).abs() / di_sum).where(di_sum > 0)
    adx = wilder_rma(dx, ADX_SMOOTHING).rename("ADX")

    return pd.concat([plus_di, minus_di, adx], axis=1)


def calculate_breadth_change(breadth_ema):
    """
    Calculate the change in EMA5 breadth over five trading sessions.

    Change = latest EMA5 breadth minus EMA5 breadth five sessions
    earlier. This uses six observations, including the latest one.
    Positive values mean breadth is improving; negative values
    mean breadth is deteriorating.
    """
    valid = breadth_ema.dropna()

    required_observations = BREADTH_CHANGE_SESSIONS + 1

    if len(valid) < required_observations:
        return float("nan")

    latest_value = float(valid.iloc[-1])
    prior_value = float(valid.iloc[-required_observations])

    return latest_value - prior_value


def get_breadth_quadrant(breadth_ema_value, breadth_change):
    """Return the RRG-style breadth quadrant for a sector."""
    if not (
        math.isfinite(breadth_ema_value)
        and math.isfinite(breadth_change)
    ):
        return 4

    if breadth_ema_value >= 50:
        return 0 if breadth_change >= 0 else 1

    return 2 if breadth_change < 0 else 3


# ============================================================
# CHART
# ============================================================

def create_sector_chart(name, etf, price_data, breadth):
    """Create ETF price, breadth, DMI panels, and the breadth ranking score."""
    open_price = extract_field(price_data, etf, "Open")
    high_price = extract_field(price_data, etf, "High")
    low_price = extract_field(price_data, etf, "Low")
    close_price = extract_field(price_data, etf, "Close")

    if close_price.empty:
        logging.warning("Skipping %s: no ETF price data", etf)
        return None

    ohlc = pd.concat(
        [
            open_price.rename("Open"),
            high_price.rename("High"),
            low_price.rename("Low"),
            close_price.rename("Close"),
        ],
        axis=1,
    ).dropna()

    if ohlc.empty:
        logging.warning("Skipping %s: no complete OHLC data", etf)
        return None

    dmi = calculate_dmi(ohlc)
    cutoff = ohlc.index.max() - pd.DateOffset(years=DISPLAY_YEARS)
    ohlc = ohlc.loc[ohlc.index >= cutoff]
    breadth = breadth.loc[breadth.index >= cutoff]
    dmi = dmi.loc[dmi.index >= cutoff]

    # Keep the categorical trading-session axis to eliminate
    # weekend and holiday gaps.
    trading_dates = ohlc.index.strftime("%Y-%m-%d").tolist()

    # Align breadth to the ETF's actual trading sessions.
    breadth = breadth.copy()
    breadth.index = pd.to_datetime(breadth.index).strftime("%Y-%m-%d")
    breadth = breadth.reindex(trading_dates)
    dmi = dmi.copy()
    dmi.index = pd.to_datetime(dmi.index).strftime("%Y-%m-%d")
    dmi = dmi.reindex(trading_dates)

    # Calculate the ranking score using the same displayed EMA5.
    breadth_ema = smooth_breadth(breadth)
    valid_breadth_ema = breadth_ema.dropna()
    breadth_ema_value = (
        float(valid_breadth_ema.iloc[-1])
        if not valid_breadth_ema.empty
        else float("nan")
    )
    breadth_change = calculate_breadth_change(breadth_ema)
    breadth_quadrant = get_breadth_quadrant(
        breadth_ema_value,
        breadth_change,
    )
    breadth_line_color = {
        0: LEADING_BREADTH_COLOR,
        1: WEAKENING_BREADTH_COLOR,
        2: LAGGING_BREADTH_COLOR,
        3: IMPROVING_BREADTH_COLOR,
    }.get(breadth_quadrant, BREADTH_COLOR)

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.55, 0.27, 0.18],
        subplot_titles=[
            f"{name} ({etf})",
            "",
            "",
        ],
    )

    # ETF candlesticks
    fig.add_trace(
        go.Candlestick(
            x=trading_dates,
            open=ohlc["Open"].tolist(),
            high=ohlc["High"].tolist(),
            low=ohlc["Low"].tolist(),
            close=ohlc["Close"].tolist(),
            name=etf,
            increasing_line_color=UP_COLOR,
            increasing_fillcolor=UP_COLOR,
            decreasing_line_color=DOWN_COLOR,
            decreasing_fillcolor=DOWN_COLOR,
            hoverinfo="none",
        ),
        row=1,
        col=1,
    )

    # Optional ETF SMA22
    if SHOW_ETF_SMA22:
        sma = close_price.rolling(
            window=SMA_LENGTH,
            min_periods=SMA_LENGTH,
        ).mean()
        sma = sma.loc[sma.index >= cutoff]

        fig.add_trace(
            go.Scatter(
                x=sma.index.strftime("%Y-%m-%d"),
                y=sma.values,
                mode="lines",
                line=dict(color="#F7C843", width=1.2),
                name=f"{etf} SMA22",
                hoverinfo="none",
            ),
            row=1,
            col=1,
        )

    # Smoothed breadth EMA5
    fig.add_trace(
        go.Scatter(
            x=trading_dates,
            y=breadth_ema.values,
            mode="lines",
            line=dict(color=breadth_line_color, width=2),
            name=f"Breadth EMA{BREADTH_EMA_LENGTH}",
            connectgaps=False,
            hoverinfo="none",
        ),
        row=2,
        col=1,
    )

    # DMI lines. ADX is calculated but intentionally not plotted.
    fig.add_trace(
        go.Scatter(
            x=trading_dates,
            y=dmi["+DI"].tolist(),
            mode="lines",
            line=dict(color=PLUS_DI_COLOR, width=1.7),
            name="+DI",
            connectgaps=False,
            hoverinfo="none",
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=trading_dates,
            y=dmi["-DI"].tolist(),
            mode="lines",
            line=dict(color=MINUS_DI_COLOR, width=1.7),
            name="-DI",
            connectgaps=False,
            hoverinfo="none",
        ),
        row=3,
        col=1,
    )

    # Only 20 and 80 reference levels
    if SHOW_20_80_LINES:
        for level in (20, 80):
            fig.add_hline(
                y=level,
                row=2,
                col=1,
                line=dict(
                    color=REFERENCE_COLOR,
                    width=1,
                    dash="dot",
                ),
            )

    # Vertical crosshair spanning both panels.
    fig.add_shape(
        type="line",
        xref="x",
        yref="paper",
        x0=trading_dates[0],
        x1=trading_dates[0],
        y0=0,
        y1=1,
        visible=False,
        line=dict(
            color=CROSSHAIR_COLOR,
            width=1,
            dash="dot",
        ),
    )
    vertical_crosshair_index = len(fig.layout.shapes) - 1

    # Horizontal crosshair for the ETF price panel.
    fig.add_shape(
        type="line",
        xref="paper",
        yref="y",
        x0=0,
        x1=1,
        y0=0,
        y1=0,
        visible=False,
        line=dict(
            color=CROSSHAIR_COLOR,
            width=1,
            dash="dot",
        ),
    )
    price_crosshair_index = len(fig.layout.shapes) - 1

    # Horizontal crosshair for the breadth panel.
    fig.add_shape(
        type="line",
        xref="paper",
        yref="y2",
        x0=0,
        x1=1,
        y0=0,
        y1=0,
        visible=False,
        line=dict(
            color=CROSSHAIR_COLOR,
            width=1,
            dash="dot",
        ),
    )
    breadth_crosshair_index = len(fig.layout.shapes) - 1

    # DMI crosshairs show the +DI and -DI values for the hovered session.
    for color in (PLUS_DI_COLOR, MINUS_DI_COLOR):
        fig.add_shape(
            type="line",
            xref="paper",
            yref="y3",
            x0=0,
            x1=1,
            y0=0,
            y1=0,
            visible=False,
            line=dict(
                color=color,
                width=1,
                dash="dot",
            ),
        )
    plus_di_crosshair_index = len(fig.layout.shapes) - 2
    minus_di_crosshair_index = len(fig.layout.shapes) - 1

    # Center the sector title.
    fig.update_annotations(
        font=dict(size=15, color=TITLE_COLOR),
        x=0.5,
        xanchor="center",
    )

    # Price scale on the right.
    fig.update_yaxes(
        side="right",
        showgrid=True,
        gridcolor=GRID_COLOR,
        zeroline=False,
        tickfont=dict(color=TEXT_COLOR),
        fixedrange=True,
        row=1,
        col=1,
    )

    # Breadth scale on the right, labeled only at 20 and 80.
    fig.update_yaxes(
        side="right",
        range=[0, 100],
        tickmode="array",
        tickvals=[20, 80],
        ticktext=["20", "80"],
        showgrid=True,
        gridcolor=GRID_COLOR,
        zeroline=False,
        tickfont=dict(color=TEXT_COLOR),
        fixedrange=True,
        row=2,
        col=1,
    )

    # Keep DMI in the requested 0-50 range and label only its endpoints.
    fig.update_yaxes(
        side="right",
        range=[0, 50],
        tickmode="array",
        tickvals=[0, 50],
        ticktext=["0", "50"],
        showgrid=True,
        gridcolor=GRID_COLOR,
        zeroline=False,
        tickfont=dict(color=TEXT_COLOR),
        fixedrange=True,
        row=3,
        col=1,
    )

    # Monthly labels on the categorical trading-session axis.
    monthly_ticks = (
        ohlc.index.to_period("M")
        .drop_duplicates()
        .to_timestamp()
    )
    monthly_tick_dates = []
    monthly_tick_labels = []

    for month_start in monthly_ticks:
        month_rows = ohlc.index[
            ohlc.index.to_period("M") == month_start.to_period("M")
        ]

        if len(month_rows):
            monthly_tick_dates.append(
                month_rows[0].strftime("%Y-%m-%d")
            )
            monthly_tick_labels.append(month_start.strftime("%b %Y"))

    fig.update_layout(
        hovermode="x",
        dragmode=False,
        showlegend=False,
        paper_bgcolor=CHART_BACKGROUND,
        plot_bgcolor=PANEL_BACKGROUND,
        font=dict(color=TEXT_COLOR),
        margin=dict(l=20, r=65, t=42, b=25),
        height=560,
        xaxis_rangeslider_visible=False,
        xaxis=dict(
            type="category",
            categoryorder="array",
            categoryarray=trading_dates,
            tickmode="array",
            tickvals=monthly_tick_dates,
            ticktext=monthly_tick_labels,
            tickangle=0,
            rangeslider=dict(visible=False),
            fixedrange=True,
            showgrid=False,
        ),
        xaxis2=dict(
            type="category",
            categoryorder="array",
            categoryarray=trading_dates,
            tickmode="array",
            tickvals=monthly_tick_dates,
            ticktext=monthly_tick_labels,
            tickangle=0,
            fixedrange=True,
            showgrid=False,
        ),
        xaxis3=dict(
            type="category",
            categoryorder="array",
            categoryarray=trading_dates,
            tickmode="array",
            tickvals=monthly_tick_dates,
            ticktext=monthly_tick_labels,
            tickangle=0,
            fixedrange=True,
            showgrid=False,
        ),
    )

    return (
        fig,
        vertical_crosshair_index,
        price_crosshair_index,
        breadth_crosshair_index,
        plus_di_crosshair_index,
        minus_di_crosshair_index,
        breadth_ema_value,
        breadth_change,
        ohlc,
        breadth_ema,
        dmi,
    )


# ============================================================
# HTML CROSSHAIR
# ============================================================

def build_chart_html(
    fig,
    vertical_crosshair_index,
    price_crosshair_index,
    breadth_crosshair_index,
    plus_di_crosshair_index,
    minus_di_crosshair_index,
    chart_id,
    ohlc_df,
    breadth_ema_series,
    dmi_df,
):
    """Render chart HTML and move synchronized crosshairs on hover."""
    chart_html = fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        div_id=chart_id,
        config={
            "displayModeBar": False,
            "scrollZoom": False,
            "doubleClick": False,
            "staticPlot": False,
        },
    )

    prices_json = ohlc_df["Close"].to_dict()
    price_map = {k.strftime("%Y-%m-%d"): float(v) for k, v in prices_json.items()}
    breadth_map = {str(k): (float(v) if not math.isnan(v) else None) for k, v in breadth_ema_series.items()}
    plus_di_map = {
        str(k): (float(v) if pd.notna(v) else None)
        for k, v in dmi_df["+DI"].items()
    }
    minus_di_map = {
        str(k): (float(v) if pd.notna(v) else None)
        for k, v in dmi_df["-DI"].items()
    }

    import json
    price_map_json = json.dumps(price_map)
    breadth_map_json = json.dumps(breadth_map)
    plus_di_map_json = json.dumps(plus_di_map)
    minus_di_map_json = json.dumps(minus_di_map)

    crosshair_script = f"""
<script>
(function() {{
    const chartId = {chart_id!r};
    const verticalIndex = {vertical_crosshair_index};
    const priceIndex = {price_crosshair_index};
    const breadthIndex = {breadth_crosshair_index};
    const plusDiIndex = {plus_di_crosshair_index};
    const minusDiIndex = {minus_di_crosshair_index};
    const priceMap = {price_map_json};
    const breadthMap = {breadth_map_json};
    const plusDiMap = {plus_di_map_json};
    const minusDiMap = {minus_di_map_json};
    const dmiToggle = document.getElementById("dmi-toggle");

    function attachCrosshair() {{
        const gd = document.getElementById(chartId);

        if (!gd || !gd.on || !gd._fullLayout) {{
            requestAnimationFrame(attachCrosshair);
            return;
        }}

        if (gd.dataset.crosshairAttached === "true") return;
        gd.dataset.crosshairAttached = "true";

        let lastX = null;

        gd.on("plotly_hover", function(eventData) {{
            if (!eventData || !eventData.points ||
                eventData.points.length === 0) return;

            const point = eventData.points[0];
            const x = point.x;

            if (x === undefined || x === null) return;
            if (x === lastX) return;

            lastX = x;

            const priceVal = priceMap[x];
            const breadthVal = breadthMap[x];
            const plusDiVal = plusDiMap[x];
            const minusDiVal = minusDiMap[x];

            const update = {{}};

            update["shapes[" + verticalIndex + "].x0"] = x;
            update["shapes[" + verticalIndex + "].x1"] = x;
            update["shapes[" + verticalIndex + "].visible"] = true;

            if (priceVal !== undefined && priceVal !== null) {{
                update["shapes[" + priceIndex + "].y0"] = priceVal;
                update["shapes[" + priceIndex + "].y1"] = priceVal;
                update["shapes[" + priceIndex + "].visible"] = true;
            }} else {{
                update["shapes[" + priceIndex + "].visible"] = false;
            }}

            if (breadthVal !== undefined && breadthVal !== null) {{
                update["shapes[" + breadthIndex + "].y0"] = breadthVal;
                update["shapes[" + breadthIndex + "].y1"] = breadthVal;
                update["shapes[" + breadthIndex + "].visible"] = true;
            }} else {{
                update["shapes[" + breadthIndex + "].visible"] = false;
            }}

            if (dmiToggle && dmiToggle.checked &&
                plusDiVal !== undefined && plusDiVal !== null) {{
                update["shapes[" + plusDiIndex + "].y0"] = plusDiVal;
                update["shapes[" + plusDiIndex + "].y1"] = plusDiVal;
                update["shapes[" + plusDiIndex + "].visible"] = true;
            }} else {{
                update["shapes[" + plusDiIndex + "].visible"] = false;
            }}

            if (dmiToggle && dmiToggle.checked &&
                minusDiVal !== undefined && minusDiVal !== null) {{
                update["shapes[" + minusDiIndex + "].y0"] = minusDiVal;
                update["shapes[" + minusDiIndex + "].y1"] = minusDiVal;
                update["shapes[" + minusDiIndex + "].visible"] = true;
            }} else {{
                update["shapes[" + minusDiIndex + "].visible"] = false;
            }}

            Plotly.relayout(gd, update);
        }});

        gd.on("plotly_unhover", function() {{
            lastX = null;

            const update = {{}};
            update["shapes[" + verticalIndex + "].visible"] = false;
            update["shapes[" + priceIndex + "].visible"] = false;
            update["shapes[" + breadthIndex + "].visible"] = false;
            update["shapes[" + plusDiIndex + "].visible"] = false;
            update["shapes[" + minusDiIndex + "].visible"] = false;

            Plotly.relayout(gd, update);
        }});
    }}

    attachCrosshair();
}})();
</script>
"""

    return chart_html + crosshair_script


# ============================================================
# MAIN
# ============================================================

def main():
    key_id, secret_key = get_alpaca_credentials()

    logging.info("Retrieving sector ETF holdings...")

    holdings_by_sector = {}
    all_tickers = []

    for name, etf in SECTORS.items():
        holdings = get_top_holdings(etf)
        holdings_by_sector[name] = holdings
        all_tickers.append(etf)
        all_tickers.extend(holdings)

        logging.info(
            "%s (%s): %d holdings retrieved",
            name,
            etf,
            len(holdings),
        )

    all_tickers = list(dict.fromkeys(all_tickers))

    logging.info(
        "Downloading prices for %d tickers...", len(all_tickers)
    )

    price_data = download_prices(all_tickers, key_id, secret_key)

    if price_data.empty:
        raise RuntimeError(
            "No price data downloaded. Check your Alpaca API access and connection."
        )

    chart_results = []
    for index, (name, etf) in enumerate(SECTORS.items()):
        holdings = holdings_by_sector.get(name, [])

        if not holdings:
            logging.warning("Skipping %s: no holdings available", name)
            continue

        breadth = calculate_breadth(holdings, price_data)

        result = create_sector_chart(
            name,
            etf,
            price_data,
            breadth,
        )

        if result is None:
            continue

        (
            fig,
            vertical_crosshair_index,
            price_crosshair_index,
            breadth_crosshair_index,
            plus_di_crosshair_index,
            minus_di_crosshair_index,
            breadth_ema_value,
            breadth_change,
            ohlc_df,
            breadth_ema_series,
            dmi_df,
        ) = result

        chart_id = f"sector_chart_{index}"

        chart_html = build_chart_html(
            fig,
            vertical_crosshair_index,
            price_crosshair_index,
            breadth_crosshair_index,
            plus_di_crosshair_index,
            minus_di_crosshair_index,
            chart_id,
            ohlc_df,
            breadth_ema_series,
            dmi_df,
        )

        chart_results.append(
            {
                "name": name,
                "etf": etf,
                "data_through": ohlc_df.index.max().strftime("%B %d, %Y"),
                "breadth_ema_value": breadth_ema_value,
                "breadth_change": breadth_change,
                "html": chart_html,
            }
        )

    if not chart_results:
        raise RuntimeError("No charts could be created.")

    chart_results.sort(
        key=lambda item: (
            get_breadth_quadrant(
                item["breadth_ema_value"],
                item["breadth_change"],
            ),
            -item["breadth_ema_value"]
            if math.isfinite(item["breadth_ema_value"])
            else float("inf"),
        ),
    )

    dashboard_parts = []

    for rank, result in enumerate(chart_results, start=1):
        change = result["breadth_change"]

        if math.isfinite(change):
            logging.info(
                "Rank %02d: %-26s (%s) breadth change: %+.2f percentage points",
                rank,
                result["name"],
                result["etf"],
                change,
            )
            change_label = f"{change:+.2f} pp"
        else:
            logging.info(
                "Rank %02d: %-26s (%s) breadth change unavailable",
                rank,
                result["name"],
                result["etf"],
            )
            change_label = "N/A"

        dashboard_parts.append(
            f'<div class="sector-chart">'
            f'<div class="sector-rank">'
            f'<span>#{rank} &nbsp; {result["name"]} ({result["etf"]})</span>'
            f'<span class="chart-date">Data through: {result["data_through"]}</span>'
            f'<span class="breadth-change">{change_label} over '
            f'{BREADTH_CHANGE_SESSIONS} sessions</span>'
            f'</div>'
            f'{result["html"]}'
            f'</div>'
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GICS Sector Breadth Dashboard</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
    body {{
        margin: 0;
        padding: 18px;
        background: {CHART_BACKGROUND};
        color: {TEXT_COLOR};
        font-family: Arial, sans-serif;
    }}
    h1 {{
        text-align: center;
        font-size: 22px;
        margin: 8px 0 22px;
        color: {TITLE_COLOR};
    }}
    .sector-chart {{
        margin: 0 auto 18px;
        max-width: 1600px;
        border-bottom: 1px solid {GRID_COLOR};
        padding-bottom: 12px;
    }}
    .sector-rank {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 12px;
        margin: 0 65px 4px 20px;
        padding: 7px 0;
        font-size: 14px;
        font-weight: bold;
        color: {TITLE_COLOR};
    }}
    .chart-date {{
        color: {TEXT_COLOR};
        font-weight: normal;
        font-size: 13px;
    }}
    .breadth-change {{
        color: {BREADTH_COLOR};
        font-weight: normal;
        white-space: nowrap;
    }}
    .dashboard-controls {{
        width: fit-content;
        margin: 0 auto 16px;
        padding: 9px 14px;
        border: 1px solid {GRID_COLOR};
        border-radius: 4px;
        background: {PANEL_BACKGROUND};
        color: {TEXT_COLOR};
        font-size: 14px;
    }}
    .dashboard-controls label {{
        display: flex;
        align-items: center;
        gap: 8px;
        cursor: pointer;
        user-select: none;
    }}
    .dashboard-controls input {{
        width: 16px;
        height: 16px;
        margin: 0;
        accent-color: {PLUS_DI_COLOR};
    }}
</style>
</head>
<body>
<h1>GICS Sector Candles &amp; SMA22 Breadth</h1>
<div class="dashboard-controls">
    <label><input type="checkbox" id="dmi-toggle" checked> Show DMI panes</label>
</div>
{''.join(dashboard_parts)}
<script>
(function() {{
    const toggle = document.getElementById("dmi-toggle");
    const visibleDomains = {{
        "yaxis.domain": [0.483, 1],
        "yaxis2.domain": [0.1992, 0.453],
        "yaxis3.domain": [0, 0.1692],
        "yaxis3.showticklabels": true,
        "yaxis3.showgrid": true,
        "xaxis2.showticklabels": false,
        "xaxis3.showticklabels": true,
        "height": 560
    }};
    const hiddenDomains = {{
        "yaxis.domain": [0.337, 1],
        "yaxis2.domain": [0, 0.312],
        "yaxis3.domain": [0, 0.001],
        "yaxis3.showticklabels": false,
        "yaxis3.showgrid": false,
        "xaxis2.showticklabels": true,
        "xaxis3.showticklabels": false,
        "height": 450
    }};

    function setDmiVisibility(visible) {{
        document.querySelectorAll(".plotly-graph-div").forEach(function(gd) {{
            const dmiTraceIndexes = [];
            gd.data.forEach(function(trace, index) {{
                if (trace.name === "+DI" || trace.name === "-DI") {{
                    dmiTraceIndexes.push(index);
                }}
            }});
            if (dmiTraceIndexes.length) {{
                Plotly.restyle(gd, {{ visible: visible }}, dmiTraceIndexes);
            }}

            const layoutUpdate = Object.assign(
                {{}}, visible ? visibleDomains : hiddenDomains
            );
            (gd.layout.shapes || []).forEach(function(shape, index) {{
                if (shape.xref === "paper" && shape.yref === "y3") {{
                    layoutUpdate["shapes[" + index + "].visible"] = false;
                }}
            }});
            Plotly.relayout(gd, layoutUpdate);
        }});
    }}

    toggle.addEventListener("change", function() {{
        setDmiVisibility(toggle.checked);
    }});
}})();
</script>
</body>
</html>
"""

    output_path = Path(OUTPUT_HTML).resolve()
    output_path.write_text(html, encoding="utf-8")

    logging.info("Dashboard written to %s", output_path)

    if AUTO_OPEN_BROWSER:
        webbrowser.open(output_path.as_uri())


if __name__ == "__main__":
    main()
