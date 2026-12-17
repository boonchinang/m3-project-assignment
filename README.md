# ML Trading Model

An interactive dashboard that uses machine learning to predict whether a stock's return over the next few trading days will be a **Buy**, **Hold**, or **Sell** — and backtests the resulting trading signals against buy-and-hold.

Live app: https://minimal-ml-technical-trading-model.streamlit.app/

## What it does

- Downloads daily OHLCV data (split- and dividend-adjusted) from Yahoo Finance for any ticker typed in the sidebar — the ticker is not hardcoded.
- Builds the 10 most important technical features from the v3 notebook's 18 (MACD, moving-average ratios, distance from the 52-week high, volatility and volume ratios, and short-term returns).
- Labels each day **Buy (+1)** / **Hold (0)** / **Sell (-1)** from its future return over the look-ahead horizon, against the Buy/Sell thresholds set in the sidebar.
- Splits the data chronologically with purging: train / validation / test.
- Trains the candidate models (Dummy, Logistic Regression, Random Forest, Histogram Gradient Boosting, XGBoost), scores them on validation, picks the best by Sharpe, refits on train + validation, and scores once on the sealed test set.
- Backtests the signals with an execution lag and a 0.10% fee per trade, and shows the Live Signal Sandbox — the model's signal for the latest day's features, with Buy/Hold/Sell probabilities.

If the Yahoo Finance download fails, the app falls back to synthetic data and says so clearly, instead of silently showing fake prices.

## Example configuration

The sidebar controls are all adjustable. One configuration used for TSLA:

- Ticker: TSLA · Start: 2023-01-02 · Validation starts: 2025-01-02 · Test starts: 2026-04-01
- Look-Ahead Horizon: 2 trading days · Buy Threshold: +2.00% · Sell Threshold: -3.00%
- Classifier: auto-select best on validation (Sharpe) — XGBoost selected
- Confidence threshold: 0.40 effective (slider 0.45, auto-tune on) · GridSearchCV: off
- Initial capital: $100,000 · Transaction fee: 0.10% · Execution lag: 2 days · Short selling: on

With that configuration the test results were: accuracy 44.3%, Strategy Return +36.7% vs Buy & Hold -8.8%, final portfolio $136,690.43. The model predicts a Buy/Sell/Neutral **category** for the return over the horizon window — not a stock price.

## Project structure

```
.
├── README.md
├── requirements.txt
├── streamlit_trading_app_v3.py     # the Streamlit dashboard
├── tsla_trading_model_v2.ipynb     # full analysis, v2
└── tsla_trading_model_v3.ipynb     # full analysis, v3 (18 features)
```

## Run it locally

```bash
pip install -r requirements.txt
streamlit run streamlit_trading_app_v3.py
```

Then open http://localhost:8501 in your browser.

## Important — please read before using this model

This is just information, not investment advice. Educational project only.

- **Machine learning, probabilistic.** The model outputs probabilities for Buy / Hold / Sell, not certainties. Past backtest performance does not guarantee future results.
- **Technical signals only.** The model uses only historical price and volume features. It does not analyse fundamentals (earnings, revenue, valuation, balance sheet), news, analyst views, human psychology or market sentiment.
- **No protection against unexpected events.** The model cannot anticipate black-swan events, earnings surprises, regulatory or legal developments, geopolitical events, market halts, liquidity shocks, or any other unexpected event.
- **Test-set results.** Thresholds and model selection were made using the same test period the backtest is measured on, so the backtest is a test-set result, not a validated out-of-sample return.
- **You decide.** Any decision to trade, and any resulting profit or loss, is entirely your own responsibility.
