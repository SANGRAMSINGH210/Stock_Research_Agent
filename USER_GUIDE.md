# Stock Research Tool - User Guide

This guide explains exactly how to run the tool.

## 1. Open the project folder

```powershell
cd C:\Users\ADMIN\OneDrive\Agents\Stock_Research
```

## 2. Install dependencies (one-time)

```powershell
python -m pip install -r requirements.txt
```

## 3. Configure your OpenAI key (one-time)

Create `.env` from template:

```powershell
Copy-Item .env.example .env
```

Open `.env` and set:

```text
OPENAI_API_KEY=your_real_openai_key
OPENAI_MODEL=gpt-5-mini
```

## 4. Run the tool

The script supports two modes:

- `breakout` (default): company/ticker technical + financial analysis
- `market_research`: sector outlook + 5 US and 5 India stocks

### A) Breakout mode

```powershell
python stock_research_agent.py "AAPL" --mode breakout
python stock_research_agent.py "Apple" --mode breakout
```

Optional parameters:

```powershell
python stock_research_agent.py "AAPL" --mode breakout --period 1y --interval 1d --model gpt-5-mini
```

### B) Market research mode

```powershell
python stock_research_agent.py "critical minerals" --mode market_research
python stock_research_agent.py "semiconductors" --mode market_research
```

## 5. Generate PDF reports

Auto-named PDF:

```powershell
python stock_research_agent.py "critical minerals" --mode market_research --pdf
```

Custom PDF name:

```powershell
python stock_research_agent.py "AAPL" --mode breakout --pdf --pdf-path aapl_report.pdf
```

## 6. Where outputs appear

- Normal run: printed in terminal
- PDF run: saved in this folder (`Stock_Research`) unless you pass a custom `--pdf-path`

## 7. Quick troubleshooting

- `OPENAI_API_KEY is not set`:
  - Check `.env` exists and key is valid.
- Network/rate-limit errors:
  - Retry after a short wait.
- Import errors (missing package):
  - Re-run `python -m pip install -r requirements.txt`.

## 8. Help command

```powershell
python stock_research_agent.py --help
```
