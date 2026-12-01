# 📈 Multi-Agent Indian Stock Research System

An AI-powered stock research platform for the Indian stock market (NSE/BSE). It uses multiple specialized AI agents to analyze stocks from different perspectives, combining financial fundamentals, technical indicators, news sentiment, sector comparisons, and corporate actions into structured research reports.

The platform also supports stock comparison, portfolio analysis, and daily Indian market briefs through a Streamlit interface and FastAPI backend.

## 🚀 Key Features


### 1. Multi-Agent Stock Analysis

The system uses specialized agents to analyze different aspects of a stock:

- **News Agent:** Collects relevant financial news using Google News RSS and generates a news summary.
- **Financial Agent:** Evaluates financial fundamentals such as P/E, EPS, ROE, profit margin, debt-to-equity, and revenue growth.
- **Sentiment Agent:** Analyzes financial news sentiment using FinBERT.
- **Technical Agent:** Calculates RSI, MACD, SMA, EMA, and Bollinger Bands to identify market trends.
- **Sector Agent:** Compares a company with its industry peers.
- **Corporate Actions Agent:** Identifies dividends, stock splits, bonus issues, rights issues, board meetings, and shareholding changes.
- **Report Agent:** Combines specialist-agent outputs into a structured stock research report.

### 2. Stock Comparison

Compare multiple companies side by side using financial metrics, sector information, and AI-generated comparative reports.

### 3. Portfolio Analysis

Analyze a portfolio of stocks with:
- Stock allocation and portfolio weights.
- Sector-wise allocation.
- Portfolio concentration analysis.
- Diversification score.
- Risk assessment using beta and other available metrics.
- Portfolio improvement suggestions.

### 4. Daily Market Brief

Get a daily overview of the Indian stock market, including:
- NIFTY 50 performance.
- SENSEX performance.
- Top gainers and losers from a selected stock universe.
- Important market news headlines.
- AI-generated market commentary.

## 🏗️ System Architecture

The application uses **LangGraph** to orchestrate the multi-agent analysis workflow.

```text
                   User
                    |
                    v
             Streamlit Frontend
                    |
                    v
              FastAPI Backend
                    |
                    v
           LangGraph Orchestrator
                    |
          +---------+---------+
          |         |         |
          v         v         v
        News    Financial  Sentiment
        Agent     Agent      Agent
          |         |         |
          +---------+---------+
                    |
          +---------+---------+
          |         |         |
          v         v         v
      Technical   Sector   Corporate
       Agent      Agent    Actions Agent
          |         |         |
          +---------+---------+
                    |
                    v
                Report Agent
                    |
                    v
           Structured Research
                  Report
                    |
                    v
              User Interface
```

*The architecture represents the intended analysis workflow; actual execution and parallelism depend on the LangGraph implementation.*

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Multi-Agent Framework | LangGraph |
| LLM Integration | Groq, Google Gemini |
| NLP / Sentiment Analysis | FinBERT |
| Technical Analysis | Pandas, pandas-ta |
| Financial Data | IndianAPI |
| Historical Market Data | IndianAPI, Tigzig |
| News Collection | Google News RSS |
| Backend | FastAPI, Uvicorn |
| Frontend | Streamlit |
| Data Validation | Pydantic |
| Database | SQLite, SQLAlchemy |
| Containerization | Docker |

## 📂 Project Structure

```text
Multi-Agent-Trading-Research-System/
│
├── agents/
│   ├── news_agent.py
│   ├── financial_agent.py
│   ├── sentiment_agent.py
│   ├── technical_agent.py
│   ├── sector_agent.py
│   ├── corporate_agent.py
│   └── report_agent.py
│
├── api/
│   ├── dependencies.py
│   └── routes.py
│
├── frontend/
│   └── app.py
│
├── services/
│   ├── llm_service.py
│   ├── portfolio_service.py
│   ├── market_brief_service.py
│   └── ticker_resolver.py
│
├── tools/
│   ├── indianapi_tool.py
│   ├── technical_tool.py
│   └── news_rss_tool.py
│
├── schemas/
│   └── analysis_schemas.py
│
├── prompts/
│   └── sector_prompt.py
│
├── app.py
├── requirements.txt
├── .env.example
└── README.md
```

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.12
- Git
- API keys for the selected market-data and LLM providers

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Multi-Agent-Trading-Research-System.git

cd Multi-Agent-Trading-Research-System
```

### 2. Create a virtual environment

Using `uv`:

```bash
uv venv --python 3.12 venv312
```

Activate it on Windows PowerShell:

```powershell
.\venv312\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
uv pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root.

```env
# LLM Configuration
LLM_PROVIDER=groq

# Groq
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b

# Gemini (if using Gemini)
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash

# Indian Stock Market Data
INDIANAPI_KEY=your_indianapi_key
```

Keep your API keys private. Never commit your `.env` file to GitHub.

### 5. Run the Backend

Open a terminal and execute:

```powershell
python -m uvicorn frontend.app:create_app --factory --host 127.0.0.1 --port 8000 --reload
```

Backend URL:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### 6. Run the Frontend

Open a second terminal, activate the same virtual environment, and execute:

```powershell
python -m streamlit run app.py
```

Frontend URL:

```text
http://localhost:8501
```

## 🔌 API Endpoints

The FastAPI backend provides endpoints for the main platform operations.

| Method | Endpoint | Description |
|---|---|---|
| POST | `/analyze` | Performs stock analysis |
| POST | `/compare` | Compares multiple stocks |
| POST | `/portfolio` | Analyzes a stock portfolio |
| GET | `/market-brief` | Generates the daily market brief |
| GET | `/health` | Checks backend health |

Refer to the Swagger documentation at `/docs` for request parameters and response schemas.

## 📊 Data Sources

- **IndianAPI:** Stock information, financial metrics, historical stock prices, and corporate actions.
- **Tigzig:** Historical NIFTY 50 and SENSEX index data.
- **Google News RSS:** Financial and business news headlines.
- **Groq / Gemini:** AI-powered text generation and research summaries.
- **FinBERT:** Financial news sentiment analysis.

Data availability depends on the provider, API plan, rate limits, and market-data coverage.

## 🧠 How It Works

1. The user submits a stock ticker through the frontend.
2. FastAPI receives the request.
3. LangGraph orchestrates the stock-analysis workflow.
4. Specialized agents independently analyze available financial, technical, news, sentiment, sector, and corporate-action data.
5. The Report Agent combines the analysis results.
6. The backend returns a structured response.
7. Streamlit displays the research results.

## 🔮 Future Improvements

- Improve data-provider reliability and add fallback sources.
- Add historical backtesting and strategy evaluation.
- Introduce stock screening and watchlist functionality.
- Improve portfolio optimization.
- Add automated report scheduling.
- Deploy the application using Docker and a cloud platform.

## ⚠️ Disclaimer

This project is developed for educational and research purposes only.

The generated reports are not financial advice or recommendations to buy or sell securities. Market data may be delayed, incomplete, or unavailable. AI-generated commentary may contain inaccuracies. Always verify information independently before making investment decisions.

## 👨‍💻 Author

**Kuntal Kumar Mondal**

MCA Student | NIT Raipur

Interested in Artificial Intelligence, Machine Learning, Generative AI, and Agentic AI.

- GitHub: [Demodox](https://github.com/Demodox)

---

⭐ If you find this project interesting, consider giving it a star on GitHub!