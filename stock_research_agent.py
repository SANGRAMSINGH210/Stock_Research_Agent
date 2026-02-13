import argparse
import io
import json
import math
import os
import re
import textwrap
from contextlib import nullcontext, redirect_stdout
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv
from openai import OpenAI


YAHOO_SEARCH_URL = "https://query1.finance.yahoo.com/v1/finance/search"


def safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(result):
        return None
    return result


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(value, high))


def resolve_ticker(company_query: str, timeout: int = 15) -> Tuple[str, str]:
    q = company_query.strip()
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9\.\-]{0,9}", q):
        symbol = q.upper()
        # Validate ticker-like input; if invalid, fall back to company search.
        try:
            probe = yf.Ticker(symbol).history(period="5d", interval="1d", auto_adjust=True)
            if probe is not None and not probe.empty:
                return symbol, symbol
        except Exception:
            pass

    params = {"q": company_query, "quotesCount": 10, "newsCount": 0}
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(YAHOO_SEARCH_URL, params=params, timeout=timeout, headers=headers)
    resp.raise_for_status()
    payload = resp.json()
    quotes = payload.get("quotes", [])
    if not quotes:
        raise ValueError(f"No Yahoo Finance symbol found for: {company_query}")

    equities = [q for q in quotes if q.get("quoteType") == "EQUITY" and q.get("symbol")]
    chosen = equities[0] if equities else quotes[0]
    symbol = chosen.get("symbol")
    name = chosen.get("shortname") or chosen.get("longname") or symbol
    if not symbol:
        raise ValueError(f"Unable to resolve symbol for: {company_query}")
    return symbol, name


def fetch_history(symbol: str, period: str = "6mo", interval: str = "1d") -> pd.DataFrame:
    ticker = yf.Ticker(symbol)
    hist = ticker.history(period=period, interval=interval, auto_adjust=True)
    if hist is None or hist.empty:
        raise ValueError(f"No price history available for {symbol}")
    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [col for col in required if col not in hist.columns]
    if missing:
        raise ValueError(f"Missing required history columns: {missing}")
    return hist


def calc_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["Close"]

    out["SMA20"] = close.rolling(20, min_periods=20).mean()
    out["SMA50"] = close.rolling(50, min_periods=50).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).rolling(14, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    out["RSI14"] = 100 - (100 / (1 + rs))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["MACD"] = ema12 - ema26
    out["MACD_SIGNAL"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACD_HIST"] = out["MACD"] - out["MACD_SIGNAL"]

    std20 = close.rolling(20, min_periods=20).std()
    out["BB_UPPER"] = out["SMA20"] + 2 * std20
    out["BB_LOWER"] = out["SMA20"] - 2 * std20
    out["BB_WIDTH"] = (out["BB_UPPER"] - out["BB_LOWER"]) / out["SMA20"]

    high_low = out["High"] - out["Low"]
    high_close = (out["High"] - close.shift(1)).abs()
    low_close = (out["Low"] - close.shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    out["ATR14"] = tr.rolling(14, min_periods=14).mean()

    out["VOL20"] = out["Volume"].rolling(20, min_periods=20).mean()
    out["HIGH20"] = out["High"].rolling(20, min_periods=20).max()
    out["HIGH52W"] = out["High"].rolling(252, min_periods=120).max()
    out["LOW52W"] = out["Low"].rolling(252, min_periods=120).min()
    return out


def latest_series_value(df: pd.DataFrame, field: str) -> Optional[float]:
    if df is None or df.empty:
        return None
    if field not in df.index:
        return None
    series = df.loc[field].dropna()
    if series.empty:
        return None
    return safe_float(series.iloc[0])


def percent_change(series: pd.Series, days: int) -> Optional[float]:
    if len(series) <= days:
        return None
    now = safe_float(series.iloc[-1])
    prev = safe_float(series.iloc[-1 - days])
    if now is None or prev in (None, 0):
        return None
    return (now - prev) / abs(prev)


def fetch_technical_snapshot(ind: pd.DataFrame) -> Dict[str, Any]:
    if ind.empty:
        raise ValueError("No indicator data available.")

    latest = ind.iloc[-1]
    prev = ind.iloc[-2] if len(ind) > 1 else latest
    close_series = ind["Close"]

    close = safe_float(latest.get("Close"))
    high20 = safe_float(latest.get("HIGH20"))
    high52 = safe_float(latest.get("HIGH52W"))
    low52 = safe_float(latest.get("LOW52W"))
    atr14 = safe_float(latest.get("ATR14"))
    vol = safe_float(latest.get("Volume"))
    vol20 = safe_float(latest.get("VOL20"))
    macd_hist = safe_float(latest.get("MACD_HIST"))
    macd_hist_prev = safe_float(prev.get("MACD_HIST"))

    dist_20h = None
    if close is not None and high20 not in (None, 0):
        dist_20h = (high20 - close) / high20

    dist_52h = None
    if close is not None and high52 not in (None, 0):
        dist_52h = (high52 - close) / high52

    atr_pct = None
    if atr14 is not None and close not in (None, 0):
        atr_pct = atr14 / close

    vol_ratio = None
    if vol is not None and vol20 not in (None, 0):
        vol_ratio = vol / vol20

    price_pos_52w = None
    if close is not None and high52 is not None and low52 is not None and high52 != low52:
        price_pos_52w = (close - low52) / (high52 - low52)

    return {
        "as_of": str(pd.to_datetime(latest.name).date()),
        "close": close,
        "sma20": safe_float(latest.get("SMA20")),
        "sma50": safe_float(latest.get("SMA50")),
        "rsi14": safe_float(latest.get("RSI14")),
        "macd": safe_float(latest.get("MACD")),
        "macd_signal": safe_float(latest.get("MACD_SIGNAL")),
        "macd_hist": macd_hist,
        "macd_hist_prev": macd_hist_prev,
        "bb_width": safe_float(latest.get("BB_WIDTH")),
        "atr14": atr14,
        "atr_pct": atr_pct,
        "volume": vol,
        "vol20": vol20,
        "volume_ratio": vol_ratio,
        "distance_to_20d_high": dist_20h,
        "distance_to_52w_high": dist_52h,
        "price_position_52w": price_pos_52w,
        "return_5d": percent_change(close_series, 5),
        "return_20d": percent_change(close_series, 20),
        "return_60d": percent_change(close_series, 60),
    }


def fetch_financial_snapshot(symbol: str) -> Dict[str, Any]:
    ticker = yf.Ticker(symbol)
    info = ticker.info or {}
    fin = ticker.financials
    bal = ticker.balance_sheet
    q_bal = ticker.quarterly_balance_sheet
    cash = ticker.cashflow

    revenue_now = latest_series_value(fin, "Total Revenue")
    revenue_prev = None
    if fin is not None and not fin.empty and "Total Revenue" in fin.index:
        rev_series = fin.loc["Total Revenue"].dropna()
        if len(rev_series) > 1:
            revenue_prev = safe_float(rev_series.iloc[1])

    net_income = latest_series_value(fin, "Net Income")
    operating_income = latest_series_value(fin, "Operating Income")
    total_debt = latest_series_value(bal, "Total Debt")
    shareholder_equity = latest_series_value(bal, "Stockholders Equity")
    current_assets = latest_series_value(q_bal, "Current Assets")
    current_liabilities = latest_series_value(q_bal, "Current Liabilities")
    op_cashflow = latest_series_value(cash, "Operating Cash Flow")

    op_cashflow_prev = None
    if cash is not None and not cash.empty and "Operating Cash Flow" in cash.index:
        cfo_series = cash.loc["Operating Cash Flow"].dropna()
        if len(cfo_series) > 1:
            op_cashflow_prev = safe_float(cfo_series.iloc[1])

    revenue_growth = None
    if revenue_now not in (None, 0) and revenue_prev not in (None, 0):
        revenue_growth = (revenue_now - revenue_prev) / abs(revenue_prev)

    net_margin = None
    if net_income is not None and revenue_now not in (None, 0):
        net_margin = net_income / revenue_now

    operating_margin = None
    if operating_income is not None and revenue_now not in (None, 0):
        operating_margin = operating_income / revenue_now

    debt_to_equity = None
    if total_debt is not None and shareholder_equity not in (None, 0):
        debt_to_equity = total_debt / shareholder_equity

    current_ratio = None
    if current_assets is not None and current_liabilities not in (None, 0):
        current_ratio = current_assets / current_liabilities

    cfo_growth = None
    if op_cashflow not in (None, 0) and op_cashflow_prev not in (None, 0):
        cfo_growth = (op_cashflow - op_cashflow_prev) / abs(op_cashflow_prev)

    return {
        "market_cap": safe_float(info.get("marketCap")),
        "enterprise_value": safe_float(info.get("enterpriseValue")),
        "trailing_pe": safe_float(info.get("trailingPE")),
        "forward_pe": safe_float(info.get("forwardPE")),
        "peg_ratio": safe_float(info.get("pegRatio")),
        "price_to_book": safe_float(info.get("priceToBook")),
        "return_on_equity": safe_float(info.get("returnOnEquity")),
        "return_on_assets": safe_float(info.get("returnOnAssets")),
        "profit_margins": safe_float(info.get("profitMargins")),
        "operating_margins": safe_float(info.get("operatingMargins")),
        "debt_to_equity_info": safe_float(info.get("debtToEquity")),
        "revenue_growth_info": safe_float(info.get("revenueGrowth")),
        "earnings_growth_info": safe_float(info.get("earningsGrowth")),
        "free_cashflow": safe_float(info.get("freeCashflow")),
        "operating_cashflow_info": safe_float(info.get("operatingCashflow")),
        "revenue_growth_stmt": revenue_growth,
        "net_margin_stmt": net_margin,
        "operating_margin_stmt": operating_margin,
        "debt_to_equity_stmt": debt_to_equity,
        "current_ratio_stmt": current_ratio,
        "operating_cashflow_growth_stmt": cfo_growth,
    }


def extract_json(text: str) -> Dict[str, Any]:
    direct = text.strip()
    if direct.startswith("{") and direct.endswith("}"):
        return json.loads(direct)

    fenced = re.search(r"```json\s*(\{.*\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        return json.loads(fenced.group(1))

    brace_start = text.find("{")
    brace_end = text.rfind("}")
    if brace_start != -1 and brace_end != -1 and brace_end > brace_start:
        return json.loads(text[brace_start : brace_end + 1])
    raise ValueError("Model did not return valid JSON.")


def call_llm_breakout_analysis(
    api_key: str,
    model: str,
    company_name: str,
    symbol: str,
    technical_snapshot: Dict[str, Any],
    financial_snapshot: Dict[str, Any],
) -> Dict[str, Any]:
    client = OpenAI(api_key=api_key)

    system_prompt = (
        "You are a stock research analyst. "
        "Use only the provided data. Do not invent values. "
        "Return strict JSON only with this schema: "
        "{"
        "\"breakout_probability\": number 0-100,"
        "\"breakout_confidence\": number 0-100,"
        "\"technical_summary\": string,"
        "\"technical_signals\": [string, ...],"
        "\"financial_score\": number 0-100,"
        "\"financial_summary\": string,"
        "\"financial_signals\": [string, ...],"
        "\"risk_flags\": [string, ...],"
        "\"overall_view\": string"
        "}. "
        "No markdown. No extra keys."
    )

    user_payload = {
        "company_name": company_name,
        "symbol": symbol,
        "technical_snapshot": technical_snapshot,
        "financial_snapshot": financial_snapshot,
        "task": (
            "Estimate short-term breakout probability and financial quality. "
            "Be explicit about uncertainty and missing data."
        ),
    }

    completion = client.chat.completions.create(
        model=model,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_payload)},
        ],
    )

    content = completion.choices[0].message.content or "{}"
    result = extract_json(content)

    # Soft-guard numeric ranges.
    result["breakout_probability"] = clamp(float(result.get("breakout_probability", 50)), 0, 100)
    result["breakout_confidence"] = clamp(float(result.get("breakout_confidence", 50)), 0, 100)
    result["financial_score"] = clamp(float(result.get("financial_score", 50)), 0, 100)

    for key in ["technical_signals", "financial_signals", "risk_flags"]:
        if not isinstance(result.get(key), list):
            result[key] = []
    for key in ["technical_summary", "financial_summary", "overall_view"]:
        if not isinstance(result.get(key), str):
            result[key] = "N/A"

    return result


def normalize_stock_list(raw: Any) -> list[Dict[str, str]]:
    if not isinstance(raw, list):
        return []
    out: list[Dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        symbol = str(item.get("symbol", "")).strip()
        name = str(item.get("name", "")).strip()
        rationale = str(item.get("rationale", "")).strip()
        if not symbol:
            continue
        out.append(
            {
                "symbol": symbol,
                "name": name or "N/A",
                "rationale": rationale or "N/A",
            }
        )
    return out[:5]


def call_llm_market_research(api_key: str, model: str, sector: str) -> Dict[str, Any]:
    client = OpenAI(api_key=api_key)

    system_prompt = (
        "You are a sector research analyst. "
        "Provide a detailed outlook for the given sector and suggest beneficiaries. "
        "Return strict JSON only with this schema: "
        "{"
        "\"sector\": string,"
        "\"outlook_horizon\": string,"
        "\"sector_outlook\": string,"
        "\"key_drivers\": [string, ...],"
        "\"major_risks\": [string, ...],"
        "\"us_stocks\": [{\"symbol\": string, \"name\": string, \"rationale\": string}, ...],"
        "\"india_stocks\": [{\"symbol\": string, \"name\": string, \"rationale\": string}, ...],"
        "\"allocation_view\": string"
        "}. "
        "Exactly 5 stocks in us_stocks and exactly 5 stocks in india_stocks. "
        "Use listed companies only. No markdown. No extra keys."
    )

    completion = client.chat.completions.create(
        model=model,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "sector": sector,
                        "task": "Give a detailed sector outlook and top 5 US + top 5 India beneficiary stocks."
                    }
                ),
            },
        ],
    )

    content = completion.choices[0].message.content or "{}"
    result = extract_json(content)

    if not isinstance(result.get("sector"), str):
        result["sector"] = sector
    if not isinstance(result.get("outlook_horizon"), str):
        result["outlook_horizon"] = "12-24 months"
    if not isinstance(result.get("sector_outlook"), str):
        result["sector_outlook"] = "N/A"
    if not isinstance(result.get("allocation_view"), str):
        result["allocation_view"] = "N/A"
    for key in ["key_drivers", "major_risks"]:
        if not isinstance(result.get(key), list):
            result[key] = []

    result["us_stocks"] = normalize_stock_list(result.get("us_stocks"))
    result["india_stocks"] = normalize_stock_list(result.get("india_stocks"))

    return result


def format_pct(value: Optional[float]) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100:.2f}%"


def format_num(value: Optional[float]) -> str:
    if value is None:
        return "N/A"
    abs_v = abs(value)
    if abs_v >= 1_000_000_000_000:
        return f"{value / 1_000_000_000_000:.2f}T"
    if abs_v >= 1_000_000_000:
        return f"{value / 1_000_000_000:.2f}B"
    if abs_v >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    return f"{value:.2f}"


def print_list(title: str, values: Any) -> None:
    print(f"\n{title}")
    if not values:
        print("- N/A")
        return
    for item in values:
        print(f"- {item}")


def print_stock_picks(title: str, picks: list[Dict[str, str]]) -> None:
    print(f"\n{title}")
    if not picks:
        print("- N/A")
        return
    for idx, item in enumerate(picks, start=1):
        print(f"{idx}. {item['symbol']} | {item['name']}")
        print(f"   Rationale: {item['rationale']}")


def write_pdf_from_text(text: str, output_path: str) -> None:
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas
    except ImportError as exc:
        raise RuntimeError(
            "PDF export requires reportlab. Install with: python -m pip install reportlab"
        ) from exc

    c = canvas.Canvas(output_path, pagesize=A4)
    width, height = A4
    margin_x = 40
    y = height - 40
    line_height = 14
    wrap_chars = 110

    for raw_line in text.splitlines():
        wrapped = textwrap.wrap(raw_line, width=wrap_chars) or [""]
        for line in wrapped:
            if y < 40:
                c.showPage()
                y = height - 40
            c.drawString(margin_x, y, line)
            y -= line_height

    c.save()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="LLM-powered stock research agent: breakout mode + market research mode."
    )
    parser.add_argument("query", help="Company/ticker (breakout mode) or sector name (market_research mode)")
    parser.add_argument(
        "--mode",
        default="breakout",
        choices=["breakout", "market_research"],
        help="Agent mode (default: breakout)",
    )
    parser.add_argument("--period", default="1y", help="History period for technical context (default: 1y)")
    parser.add_argument("--interval", default="1d", help="Price interval (default: 1d)")
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL", "gpt-5-mini"), help="OpenAI model name")
    parser.add_argument("--pdf", action="store_true", help="Save report as PDF instead of terminal output")
    parser.add_argument("--pdf-path", default=None, help="Output PDF path (default: auto-generated file name)")
    args = parser.parse_args()

    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY is not set.")

    buffer = io.StringIO() if args.pdf else None
    ctx = redirect_stdout(buffer) if args.pdf else nullcontext()

    with ctx:
        if args.mode == "breakout":
            symbol, resolved_name = resolve_ticker(args.query)
            history = fetch_history(symbol, period=args.period, interval=args.interval)
            indicators = calc_indicators(history).dropna()
            if indicators.empty:
                raise ValueError("Not enough history to compute indicators.")

            technical_snapshot = fetch_technical_snapshot(indicators)
            financial_snapshot = fetch_financial_snapshot(symbol)

            analysis = call_llm_breakout_analysis(
                api_key=api_key,
                model=args.model,
                company_name=resolved_name,
                symbol=symbol,
                technical_snapshot=technical_snapshot,
                financial_snapshot=financial_snapshot,
            )

            print("\n=== LLM STOCK RESEARCH REPORT (BREAKOUT) ===")
            print(f"Company: {resolved_name}")
            print(f"Symbol:  {symbol}")
            print(f"As of:   {technical_snapshot.get('as_of', 'N/A')}")
            print(f"Price:   {format_num(technical_snapshot.get('close'))}")
            print(f"Model:   {args.model}")

            print(f"\nBreakout Probability (short term): {analysis['breakout_probability']:.1f}%")
            print(f"Confidence: {analysis['breakout_confidence']:.1f}%")
            print(f"Technical Summary: {analysis['technical_summary']}")

            print_list("Technical Signals", analysis["technical_signals"])

            print(f"\nFinancial Score: {analysis['financial_score']:.1f}/100")
            print(f"Financial Summary: {analysis['financial_summary']}")
            print_list("Financial Signals", analysis["financial_signals"])
            print_list("Risk Flags", analysis["risk_flags"])

            print("\nOverall View")
            print(analysis["overall_view"])

            print("\nData Snapshot (selected)")
            print(f"- 5D Return: {format_pct(technical_snapshot.get('return_5d'))}")
            print(f"- 20D Return: {format_pct(technical_snapshot.get('return_20d'))}")
            print(f"- RSI14: {format_num(technical_snapshot.get('rsi14'))}")
            print(f"- Volume Ratio: {format_num(technical_snapshot.get('volume_ratio'))}")
            print(f"- Market Cap: {format_num(financial_snapshot.get('market_cap'))}")
            print(f"- Trailing P/E: {format_num(financial_snapshot.get('trailing_pe'))}")
            print(f"- Revenue Growth (stmt): {format_pct(financial_snapshot.get('revenue_growth_stmt'))}")
            print(f"- Net Margin (stmt): {format_pct(financial_snapshot.get('net_margin_stmt'))}")
        else:
            sector_report = call_llm_market_research(api_key=api_key, model=args.model, sector=args.query)
            print("\n=== LLM MARKET RESEARCH REPORT ===")
            print(f"Sector:  {sector_report['sector']}")
            print(f"Horizon: {sector_report['outlook_horizon']}")
            print(f"Model:   {args.model}")

            print("\nSector Outlook")
            print(sector_report["sector_outlook"])
            print_list("Key Drivers", sector_report["key_drivers"])
            print_list("Major Risks", sector_report["major_risks"])
            print_stock_picks("Top 5 US Stocks", sector_report["us_stocks"])
            print_stock_picks("Top 5 India Stocks", sector_report["india_stocks"])
            print("\nAllocation View")
            print(sector_report["allocation_view"])

        print("\nDisclaimer: Generated analysis for research use only, not investment advice.")

    if args.pdf:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_name = f"stock_research_{args.mode}_{timestamp}.pdf"
        script_dir = os.path.dirname(os.path.abspath(__file__))
        output_path = args.pdf_path or os.path.join(script_dir, default_name)
        output_path = os.path.abspath(output_path)
        write_pdf_from_text(buffer.getvalue(), output_path)
        print(f"PDF report saved to: {output_path}")


if __name__ == "__main__":
    main()
