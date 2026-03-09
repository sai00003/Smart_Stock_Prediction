# 📈 Smart Stock Analyzer
### Final Year Project — ANN vs LSTM · Technical Indicators · Live Forecasting

---

## 🚀 Project Overview

A professional stock market analysis and prediction system that compares 
**Artificial Neural Networks (ANN)** vs **Long Short-Term Memory (LSTM)** deep learning 
models for predicting stock prices.

### Key Features
- **18 Technical Features** (vs 3 in basic versions): RSI, MACD, Bollinger Bands, EMA, ATR, OBV, Williams %R, Momentum, ROC
- **Live Data Support** via `yfinance` — just type any stock ticker (AAPL, RELIANCE, etc.)
- **Bidirectional LSTM** with EarlyStopping and ReduceLROnPlateau callbacks
- **Advanced ANN** with BatchNormalization + Dropout regularization
- **Future Price Forecasting** — iterative prediction for next N days
- **Smart Signal Engine** — combines 6 signals (RSI + MACD + EMA + BB + ANN + LSTM) 
  with weighted confidence scoring
- **Interactive Streamlit UI** with Plotly candlestick charts
- **Downloadable results**

---

## 📦 Installation

```bash
# 1. Clone / unzip the project
cd smart_stock_analyzer

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux / Mac
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

The app will open at `http://localhost:8501`

---

## 🗂️ Project Structure

```
smart_stock_analyzer/
│
├── app.py                  ← Main Streamlit application
├── requirements.txt
├── README.md
│
├── data/                   ← Sample datasets
│   ├── stock_data.csv      ← AAPL, MSFT, TSLA, FB (multi-stock)
│   └── NSE-Tata-Global-Beverages-Limited.csv
│
└── utils/
    ├── __init__.py
    ├── data_loader.py      ← CSV + yfinance data loading
    ├── indicators.py       ← 10 technical indicators (pure pandas/numpy)
    ├── models.py           ← ANN & LSTM training + forecasting
    ├── evaluation.py       ← RMSE, MAE, MAPE, R² metrics
    └── signals.py          ← Multi-factor BUY/SELL/HOLD engine
```

---

## 🧠 Model Architecture

### ANN (Artificial Neural Network)
```
Input (18 features)
  → Dense(256, ReLU) + BatchNorm + Dropout(0.3)
  → Dense(128, ReLU) + BatchNorm + Dropout(0.3)
  → Dense(64, ReLU)  + Dropout(0.2)
  → Dense(32, ReLU)
  → Dense(1)  ← Predicted Close Price
```

### LSTM (Long Short-Term Memory)
```
Input (30-day sequences × 18 features)
  → Bidirectional LSTM(128, return_sequences=True) + Dropout(0.3)
  → LSTM(64) + BatchNorm + Dropout(0.2)
  → Dense(64, ReLU)
  → Dense(32, ReLU)
  → Dense(1)  ← Predicted Close Price
```

---

## 📊 Technical Indicators Used

| Indicator | Purpose |
|-----------|---------|
| RSI (14)  | Momentum — overbought/oversold |
| MACD (12,26,9) | Trend — crossover signals |
| Bollinger Bands (20) | Volatility — price channels |
| EMA 20 / 50 | Trend direction — golden/death cross |
| ATR (14) | Volatility measurement |
| OBV | Volume trend confirmation |
| Williams %R | Momentum oscillator |
| Momentum (10) | Rate of price change |
| ROC (10) | % change over period |

---

## 🎯 BUY / SELL Signal System

The signal engine combines 6 individual indicators with weighted voting:

```
Final Signal Score = Σ (weight × signal_direction × confidence)

Weights:
  RSI   : 20%
  MACD  : 20%
  EMA   : 15%
  BB    : 15%
  ANN   : 15%
  LSTM  : 15%
```

Score > 0.10  → **BUY**  
Score < -0.10 → **SELL**  
Otherwise     → **HOLD**

---

## 📈 How to Use

1. **Open the sidebar** → Select a stock or upload your own CSV
2. **Configure** epochs, test split, and forecast days
3. Click **🚀 Run Analysis** to load data and compute indicators
4. Go to **Model Training** tab → Train ANN and/or LSTM
5. Go to **Forecast** tab → View future price prediction and trading signal
6. Use the **Data Table** tab to download results

---

## 📌 Notes

- For live data, you need internet access (`yfinance` will be used automatically)
- Without internet, the app uses the bundled CSV datasets
- Predictions are for **educational purposes only** — not financial advice

---

*Built with: Python · TensorFlow/Keras · Streamlit · Plotly · Scikit-learn*
