#!/usr/env/python3
"""
Interactive ETF relative-strength dashboard with 5-day daily rank tracking and Total Delta.

Downloads ETF and SPY prices with yfinance, plots ETF rank positions from one
EOD session to the next, and builds an HTML page with a large full-width chart
and a complete, unclipped leaderboard table below.

Install:
    python3 -m pip install --upgrade yfinance pandas plotly

Run:
    python3 relative_strength_dashboard.py
"""

from __future__ import annotations

import argparse
import re
import sys
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Iterable

import pandas as pd
import plotly.graph_objects as go
import yfinance as yf


DEFAULT_TICKERS = [
    "SPY", "XLK", "XLY", "XLC", "XLF", "XLV", "XLU", "XLP", "XLRE", "XLE", "XLB",
    "XRT", "XOP", "XME", "XHB", "XLI", "KRE", "IBB", "CLOU", "QQQ", "KWEB", "PBW",
    "TAN", "BLOK", "SOXX", "IGV", "ROBO", "QTUM", "GLD", "SLV",
    "IYT", "KIE", "UFO", "MAGS", "DRAM",
]

BENCHMARK = "SPY"
EASTERN = "America/New_York"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive ETF/SPY relative-strength rank dashboard with 5-day rank history.")
    parser.add_argument("--period", default="7d", help="Yahoo Finance history period (default: 7d to capture 5 full trading sessions).")
    parser.add_argument("--interval", default="5m", help="Yahoo Finance bar interval (default: 5m).")
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=None,
        help="Optional ETF symbols to chart. SPY is used as the benchmark.",
    )
    parser.add_argument(
        "--output",
        default="relative_strength_dashboard.html",
        help="HTML file to create (default: relative_strength_dashboard.html).",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Create the HTML file without opening it in a browser.",
    )
    return parser.parse_args()


def extract_close(data: pd.DataFrame, ticker: str) -> pd.Series | None:
    """Extract one ticker's Close series from yfinance's single- or multi-ticker output."""
    if data is None or data.empty:
        return None

    try:
        if isinstance(data.columns, pd.MultiIndex):
            if ticker in data.columns.get_level_values(-1):
                series = data.xs(ticker, axis=1, level=-1)["Close"]
            elif ticker in data.columns.get_level_values(0):
                series = data.xs(ticker, axis=1, level=0)["Close"]
            else:
                return None
            if isinstance(series, pd.DataFrame):
                series = series.iloc[:, 0]
        else:
            if "Close" not in data.columns:
                return None
            series = data["Close"]

        series = pd.to_numeric(series, errors="coerce").dropna()
        if series.empty:
            return None
        series.name = ticker
        return series
    except (KeyError, ValueError, TypeError):
        return None


def download_prices(tickers: Iterable[str], period: str, interval: str) -> dict[str, pd.Series]:
    symbols = list(dict.fromkeys([*tickers, BENCHMARK]))
    print(f"Downloading {interval} bars for {len(symbols)} symbols (including {BENCHMARK})...")
    try:
        data = yf.download(
            tickers=symbols,
            period=period,
            interval=interval,
            auto_adjust=True,
            group_by="column",
            threads=True,
            progress=False,
            prepost=False,
        )
    except Exception as exc:
        raise RuntimeError(f"Yahoo Finance download failed: {exc}") from exc

    prices: dict[str, pd.Series] = {}
    for ticker in symbols:
        close = extract_close(data, ticker)
        if close is None:
            print(f"Warning: no usable close data for {ticker}; skipping it.", file=sys.stderr)
        else:
            prices[ticker] = close

    if BENCHMARK not in prices:
        raise RuntimeError("Could not download SPY benchmark data. Check your connection or try again later.")
    return prices


def normalize_index(index: pd.Index) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    return idx.tz_convert(EASTERN)


def make_relative_performance(prices: dict[str, pd.Series]) -> pd.DataFrame:
    """Calculate each ETF/SPY ratio as percentage change rebased to chart start."""
    frame = pd.concat(prices.values(), axis=1).sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    frame.index = normalize_index(frame.index)
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()

    frame = frame.loc[frame[BENCHMARK].notna()].copy()
    frame = frame.ffill()
    frame = frame.dropna(subset=[BENCHMARK])
    if frame.empty:
        raise RuntimeError("No overlapping SPY price data was available.")

    spy = frame[BENCHMARK]
    relative: dict[str, pd.Series] = {}
    
    for ticker in frame.columns:
        ratio = frame[ticker] / spy
        ratio = ratio.dropna()
        if ratio.empty:
            continue

        first_valid_ratio = ratio.iloc[0]
        rel = (ratio / first_valid_ratio - 1.0) * 100.0
        relative[ticker] = rel.rename(ticker)

    result = pd.concat(relative.values(), axis=1).sort_index() if relative else pd.DataFrame()
    if result.empty:
        raise RuntimeError("No ETF data overlapped with SPY.")
    return result


def regular_session_bars(frame: pd.DataFrame) -> pd.DataFrame:
    """Return regular US equity-session bars (09:30–16:00 New York time)."""
    if frame.empty:
        return frame
    local_index = frame.index.tz_convert(EASTERN)
    minute_of_day = local_index.hour * 60 + local_index.minute
    mask = (minute_of_day >= 9 * 60 + 30) & (minute_of_day <= 16 * 60)
    return frame.loc[mask]


def rank_snapshot(row: pd.Series) -> pd.Series:
    return row.dropna().rank(method="min", ascending=False).astype(int)


def build_dashboard(relative: pd.DataFrame, output: Path) -> pd.DataFrame:
    session = regular_session_bars(relative)
    if session.empty:
        raise RuntimeError("No regular-session bars found. Try another interval or period.")

    dates = sorted(list(set(ts.date() for ts in session.index)))
    session_closes = []
    
    for d in dates:
        day_bars = session.loc[[ts.date() == d for ts in session.index]]
        if not day_bars.empty:
            session_closes.append((d, day_bars.iloc[-1]))

    session_closes = session_closes[-6:]
    num_sessions = len(session_closes)

    ranks_by_session = [rank_snapshot(sc[1]) for sc in session_closes]

    current_values = session.iloc[-1].dropna()
    current_ranks = ranks_by_session[-1] if ranks_by_session else rank_snapshot(current_values)

    records = []
    for ticker, value in current_values.items():
        deltas = {}
        for lag in range(5):
            idx_curr = num_sessions - 1 - lag
            idx_prev = idx_curr - 1
            col_name = f"T-{lag} Δ"
            
            if idx_curr >= 0 and idx_prev >= 0 and idx_curr < num_sessions:
                r_curr = ranks_by_session[idx_curr].get(ticker, pd.NA)
                r_prev = ranks_by_session[idx_prev].get(ticker, pd.NA)
                if pd.notna(r_curr) and pd.notna(r_prev):
                    deltas[col_name] = int(r_prev) - int(r_curr)
                else:
                    deltas[col_name] = pd.NA
            else:
                deltas[col_name] = pd.NA

        valid_deltas = [v for v in deltas.values() if pd.notna(v)]
        total_delta = sum(valid_deltas) if valid_deltas else pd.NA

        consistent = len(valid_deltas) >= 2 and all(v >= 0 for v in valid_deltas) and any(v > 0 for v in valid_deltas)

        record = {
            "Ticker": ticker,
            "Rank": int(current_ranks[ticker]),
            "Rel. perf.": float(value),
            "Total Δ": total_delta,
            "T-0 Δ": deltas["T-0 Δ"],
            "T-1 Δ": deltas["T-1 Δ"],
            "T-2 Δ": deltas["T-2 Δ"],
            "T-3 Δ": deltas["T-3 Δ"],
            "T-4 Δ": deltas["T-4 Δ"],
            "Consistent": consistent,
        }
        records.append(record)

    leaderboard = pd.DataFrame(records).sort_values(
        ["Rank", "Ticker"], ascending=[True, True], ignore_index=True
    )

    # Build Rank History DataFrame for EOD rank position plotting
    rank_records = {}
    session_date_labels = []
    for d_val, eod_series in session_closes:
        date_str = d_val.strftime("%Y-%m-%d")
        session_date_labels.append(date_str)
        r_snap = rank_snapshot(eod_series)
        for ticker, r_val in r_snap.items():
            if ticker not in rank_records:
                rank_records[ticker] = {}
            rank_records[ticker][date_str] = int(r_val)

    rank_history_df = pd.DataFrame(rank_records)

    # Compute a padding date for label placement
    last_date_str = session_date_labels[-1]
    pad_date_str = (datetime.strptime(last_date_str, "%Y-%m-%d") + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    # 1. Build Rank Position Chart (EOD Position to EOD Position with Centered Label Hover Traces)
    chart_fig = go.Figure()
    final_sorted = current_values.sort_values()
    palette = [
        "#00D4FF", "#FFB000", "#FF4D6D", "#4ADE80", "#C084FC", "#FB923C",
        "#2DD4BF", "#60A5FA", "#F472B6", "#A3E635", "#E879F9", "#F87171",
        "#38BDF8", "#FACC15", "#34D399", "#818CF8", "#FB7185", "#22D3EE",
        "#A78BFA", "#F97316",
    ]

    # Pass 1: Add lines and markers (hover ignored)
    for i, ticker in enumerate(final_sorted.index):
        if ticker not in rank_history_df.columns:
            continue
        series = rank_history_df[ticker].dropna()
        if series.empty:
            continue

        if ticker == BENCHMARK:
            color = "#FFFFFF"
            width = 2.5
        else:
            color = palette[i % len(palette)]
            width = 1.7

        chart_fig.add_trace(
            go.Scatter(
                x=series.index,
                y=series.values,
                mode="lines+markers",
                name=ticker,
                connectgaps=False,
                cliponaxis=False,
                line={"color": color, "width": width},
                marker={"size": 5},
                hoverinfo="skip",
                showlegend=False,
            )
        )

    # Pass 2: Add dedicated sector label text traces at the padding date (centered directly over the text)
    for i, ticker in enumerate(final_sorted.index):
        if ticker not in rank_history_df.columns:
            continue
        series = rank_history_df[ticker].dropna()
        if series.empty:
            continue

        if ticker == BENCHMARK:
            color = "#FFFFFF"
        else:
            color = palette[i % len(palette)]

        last_val = int(series.iloc[-1])

        chart_fig.add_trace(
            go.Scatter(
                x=[pad_date_str],
                y=[last_val],
                mode="text",
                name=f"{ticker}_label",
                text=[f"<b>{ticker}</b>"],
                textposition="middle center",
                textfont={"size": 13, "color": color},
                cliponaxis=False,
                hoverinfo="text",
                hovertext=f"<b>{ticker}</b> — Rank: {last_val} ({last_date_str})",
                showlegend=False,
            )
        )

    last_time = session.index[-1].strftime("%Y-%m-%d %H:%M %Z")
    chart_fig.update_layout(
        title={
            "text": (
                f"ETF Relative Strength Rank History (EOD Sessions)"
                f"<br><sup>Latest bar: {last_time} · Hover directly over sector name labels on the right to isolate traces</sup>"
            ),
            "x": 0.02,
            "xanchor": "left",
        },
        template="plotly_dark",
        paper_bgcolor="#111722",
        plot_bgcolor="#111722",
        height=850,
        margin={"l": 65, "r": 90, "t": 90, "b": 40},
        hovermode="closest",
        showlegend=False,
    )
    chart_fig.update_xaxes(
        title_text="Trading Session Date",
        gridcolor="#26303D",
        rangebreaks=[
            {"bounds": ["sat", "mon"]},
        ],
    )
    chart_fig.update_yaxes(
        title_text="Rank Position (1 = Best)",
        autorange="reversed",
        dtick=1,
        gridcolor="#26303D",
    )

    # 2. Build Leaderboard Table (Dedicated Figure with Dynamic Height)
    table_rows = []
    col_fills = [[] for _ in range(9)]

    for idx, row in leaderboard.iterrows():
        is_consistent = row["Consistent"]
        base_fill = "#064E3B" if is_consistent else ("#151B26" if idx % 2 == 0 else "#1D2633")

        def fmt_delta(val):
            return "—" if pd.isna(val) else f"{int(val):+d}"

        def get_delta_fill(val):
            if is_consistent:
                return "#064E3B"
            if pd.isna(val):
                return base_fill
            if val > 0:
                return "#166534"
            elif val < 0:
                return "#991B1B"
            return base_fill

        table_rows.append([
            f'{int(row["Rank"])}',
            row["Ticker"],
            f'{row["Rel. perf."]:+.2f}%',
            fmt_delta(row["Total Δ"]),
            fmt_delta(row["T-0 Δ"]),
            fmt_delta(row["T-1 Δ"]),
            fmt_delta(row["T-2 Δ"]),
            fmt_delta(row["T-3 Δ"]),
            fmt_delta(row["T-4 Δ"]),
        ])

        col_fills[0].append(base_fill)
        col_fills[1].append(base_fill)
        col_fills[2].append(base_fill)
        col_fills[3].append(get_delta_fill(row["Total Δ"]))
        col_fills[4].append(get_delta_fill(row["T-0 Δ"]))
        col_fills[5].append(get_delta_fill(row["T-1 Δ"]))
        col_fills[6].append(get_delta_fill(row["T-2 Δ"]))
        col_fills[7].append(get_delta_fill(row["T-3 Δ"]))
        col_fills[8].append(get_delta_fill(row["T-4 Δ"]))

    headers = ["Rank", "ETF", "Rel. perf.", "Total Δ", "T-0 Δ", "T-1 Δ", "T-2 Δ", "T-3 Δ", "T-4 Δ"]
    cell_values = list(map(list, zip(*table_rows))) if table_rows else [[] for _ in headers]

    table_fig = go.Figure(
        data=[
            go.Table(
                columnwidth=[0.4, 0.6, 0.8, 0.6, 0.55, 0.55, 0.55, 0.55, 0.55],
                header={
                    "values": headers,
                    "fill_color": "#293445",
                    "font": {"color": "#F3F4F6", "size": 12},
                    "align": ["center", "left", "right", "center", "center", "center", "center", "center", "center"],
                    "height": 30,
                    "line_color": "#39465A",
                },
                cells={
                    "values": cell_values,
                    "fill_color": col_fills,
                    "font": {"color": "#F3F4F6", "size": 11},
                    "align": ["center", "left", "right", "center", "center", "center", "center", "center", "center"],
                    "height": 25,
                    "line_color": "#293445",
                },
            )
        ]
    )

    table_height = 80 + (26 * len(leaderboard))
    table_fig.update_layout(
        title={
            "text": "5-Day Rank Change Leaderboard",
            "x": 0.02,
            "xanchor": "left",
        },
        template="plotly_dark",
        paper_bgcolor="#111722",
        plot_bgcolor="#111722",
        height=table_height,
        margin={"l": 65, "r": 90, "t": 50, "b": 30},
    )

    # 3. Combine both figures into an HTML page wrapper with Centered Label Hover Script
    chart_html = chart_fig.to_html(full_html=False, include_plotlyjs="cdn", div_id="rank-chart")
    table_html = table_fig.to_html(full_html=False, include_plotlyjs=False)

    full_page_html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8" />
    <title>ETF Relative Strength Rank Dashboard</title>
    <style>
        body {{
            background-color: #111722;
            color: #F3F4F6;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            margin: 0;
            padding: 10px;
        }}
        .container {{
            display: flex;
            flex-direction: column;
            gap: 20px;
            max-width: 100%;
        }}
        .chart-box {{
            width: 100%;
            min-height: 850px;
        }}
        .table-box {{
            width: 100%;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="chart-box">{chart_html}</div>
        <div class="table-box">{table_html}</div>
    </div>
    <script>
        window.addEventListener('DOMContentLoaded', () => {{
            const chartDiv = document.getElementById('rank-chart');
            if (chartDiv && window.Plotly) {{
                chartDiv.on('plotly_hover', function(data) {{
                    if (!data.points || data.points.length === 0) return;
                    const curveNumber = data.points[0].curveNumber;
                    const numTraces = chartDiv.data.length;
                    const N = numTraces / 2;
                    
                    const targetIdx = curveNumber % N;
                    
                    const opacities = new Array(numTraces).fill(0.15);
                    opacities[targetIdx]     = 1.0; // Line trace
                    opacities[targetIdx + N] = 1.0; // Text label trace
                    Plotly.restyle(chartDiv, 'opacity', opacities);
                }});

                chartDiv.on('plotly_unhover', function() {{
                    const numTraces = chartDiv.data.length;
                    const opacities = new Array(numTraces).fill(1.0);
                    Plotly.restyle(chartDiv, 'opacity', opacities);
                }});
            }}
        }});
    </script>
</body>
</html>
"""

    with open(output, "w", encoding="utf-8") as f:
        f.write(full_page_html)

    return leaderboard


def print_ascii_table(leaderboard: pd.DataFrame) -> None:
    """Print the complete leaderboard table with Total Delta and 5-day rank deltas."""
    RESET = "\033[0m"
    BOLD = "\033[1m"
    CYAN = "\033[36m"
    GREEN_BG = "\033[42m\033[30m"
    GREEN_TXT = "\033[32m"
    RED_TXT = "\033[31m"
    GRAY_TXT = "\033[90m"

    col_widths = [6, 8, 12, 9, 7, 7, 7, 7, 7]
    
    def top_border():
        return f"┌{'─'*col_widths[0]}┬{'─'*col_widths[1]}┬{'─'*col_widths[2]}┬{'─'*col_widths[3]}┬{'─'*col_widths[4]}┬{'─'*col_widths[5]}┬{'─'*col_widths[6]}┬{'─'*col_widths[7]}┬{'─'*col_widths[8]}┐"

    def header_row():
        h = ["Rank", "ETF", "Rel. Perf.", "Total Δ", "T-0 Δ", "T-1 Δ", "T-2 Δ", "T-3 Δ", "T-4 Δ"]
        return (
            f"│{BOLD}{CYAN}{h[0]:^{col_widths[0]}}{RESET}"
            f"│{BOLD}{CYAN}{h[1]:^{col_widths[1]}}{RESET}"
            f"│{BOLD}{CYAN}{h[2]:^{col_widths[2]}}{RESET}"
            f"│{BOLD}{CYAN}{h[3]:^{col_widths[3]}}{RESET}"
            f"│{BOLD}{CYAN}{h[4]:^{col_widths[4]}}{RESET}"
            f"│{BOLD}{CYAN}{h[5]:^{col_widths[5]}}{RESET}"
            f"│{BOLD}{CYAN}{h[6]:^{col_widths[6]}}{RESET}"
            f"│{BOLD}{CYAN}{h[7]:^{col_widths[7]}}{RESET}"
            f"│{BOLD}{CYAN}{h[8]:^{col_widths[8]}}{RESET}│"
        )

    def mid_border():
        return f"├{'─'*col_widths[0]}┼{'─'*col_widths[1]}┼{'─'*col_widths[2]}┼{'─'*col_widths[3]}┼{'─'*col_widths[4]}┼{'─'*col_widths[5]}┼{'─'*col_widths[6]}┼{'─'*col_widths[7]}┼{'─'*col_widths[8]}┤"

    def bottom_border():
        return f"└{'─'*col_widths[0]}┴{'─'*col_widths[1]}┴{'─'*col_widths[2]}┴{'─'*col_widths[3]}┴{'─'*col_widths[4]}┴{'─'*col_widths[5]}┴{'─'*col_widths[6]}┴{'─'*col_widths[7]}┴{'─'*col_widths[8]}┘"

    print("\n" + top_border())
    print(header_row())
    print(mid_border())

    for _, row in leaderboard.iterrows():
        is_consistent = row["Consistent"]
        bg_prefix = GREEN_BG if is_consistent else ""
        bg_suffix = RESET if is_consistent else ""

        rank = f"{int(row['Rank'])}"
        ticker = str(row["Ticker"])
        rel_perf_str = f"{row['Rel. perf.']:+.2f}%"

        def fmt_d(val):
            if pd.isna(val):
                return f"{GRAY_TXT}—{RESET if not is_consistent else GREEN_BG}"
            v = int(val)
            if is_consistent:
                return f"{v:+d}"
            if v > 0:
                return f"{GREEN_TXT}{v:+d}{RESET}"
            elif v < 0:
                return f"{RED_TXT}{v:+d}{RESET}"
            return " 0"

        dt = fmt_d(row["Total Δ"])
        d0 = fmt_d(row["T-0 Δ"])
        d1 = fmt_d(row["T-1 Δ"])
        d2 = fmt_d(row["T-2 Δ"])
        d3 = fmt_d(row["T-3 Δ"])
        d4 = fmt_d(row["T-4 Δ"])

        def pad(text: str, width: int, align: str = "right") -> str:
            plain_len = len(re.sub(r'\x1b\[[0-9;]*m', '', text))
            spaces = ' ' * max(0, width - plain_len)
            if align == "center":
                left = ' ' * (max(0, width - plain_len) // 2)
                right = ' ' * (width - plain_len - len(left))
                return f"{left}{text}{right}"
            elif align == "left":
                return f" {text}{spaces[1:]}" if width > 1 else text
            return f"{spaces[:-1]}{text} "

        row_str = (
            f"│{bg_prefix}{pad(rank, col_widths[0], 'center')}{bg_suffix}"
            f"│{bg_prefix}{pad(ticker, col_widths[1], 'left')}{bg_suffix}"
            f"│{bg_prefix}{pad(rel_perf_str, col_widths[2], 'right')}{bg_suffix}"
            f"│{bg_prefix}{pad(dt, col_widths[3], 'center')}{bg_suffix}"
            f"│{bg_prefix}{pad(d0, col_widths[4], 'center')}{bg_suffix}"
            f"│{bg_prefix}{pad(d1, col_widths[5], 'center')}{bg_suffix}"
            f"│{bg_prefix}{pad(d2, col_widths[6], 'center')}{bg_suffix}"
            f"│{bg_prefix}{pad(d3, col_widths[7], 'center')}{bg_suffix}"
            f"│{bg_prefix}{pad(d4, col_widths[8], 'center')}{bg_suffix}│"
        )
        print(row_str)

    print(bottom_border())


def main() -> int:
    args = parse_args()
    tickers = args.tickers if args.tickers else DEFAULT_TICKERS
    tickers = [t.strip().upper() for t in tickers if t.strip()]
    tickers = list(dict.fromkeys(tickers))

    try:
        prices = download_prices(tickers, args.period, args.interval)
        relative = make_relative_performance(prices)
        output = Path(args.output).expanduser().resolve()
        leaderboard = build_dashboard(relative, output)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"\nCreated dashboard: {output}")
    print(f"ETFs evaluated: {len(leaderboard)}")
    
    print_ascii_table(leaderboard)

    if not args.no_open:
        webbrowser.open(output.as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())