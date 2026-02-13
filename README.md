# LLM Stock Research Agent

Python CLI agent that:
- Takes a company name (or ticker) as input.
- Pulls technical and financial data from Yahoo Finance.
- Sends a structured data snapshot to an OpenAI model.
- Returns LLM-generated breakout probability and financial analysis.
- Supports `market_research` mode for sector outlook + stock picks.

## Setup

```powershell
python -m pip install -r requirements.txt
```

Create a local `.env` file (the script auto-loads it):

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set:

```powershell
OPENAI_API_KEY=your_api_key_here
OPENAI_MODEL=gpt-5-mini
```

## Usage

```powershell
python stock_research_agent.py "Apple"
python stock_research_agent.py "Adani Enterprises"
python stock_research_agent.py "AAPL" --period 1y --interval 1d --model gpt-5-mini
python stock_research_agent.py "semiconductors" --mode market_research
python stock_research_agent.py "critical minerals" --mode market_research --pdf
python stock_research_agent.py "AAPL" --mode breakout --pdf --pdf-path aapl_report.pdf
```

## Output

- Breakout probability (0-100, LLM-estimated)
- Breakout confidence (0-100)
- Technical summary and signal list
- Financial score (0-100, LLM-estimated)
- Financial summary and signal list
- Risk flags and overall view
- Raw snapshot highlights for traceability
- Sector outlook in `market_research` mode
- Top 5 US + Top 5 India beneficiary stocks in `market_research` mode

## Notes

- Data source: Yahoo Finance via `requests` and `yfinance`.
- Analysis source: OpenAI Responses API via `openai`.
- If Yahoo or OpenAI rate-limits, retry after a short delay.
- This is not investment advice.
