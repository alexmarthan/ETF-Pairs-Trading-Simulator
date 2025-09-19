# ETF Pairs Trading Strategy

A comprehensive statistical arbitrage strategy implementation for ETF pairs trading.

## 🎯 Project Overview

This project implements a complete ETF pairs trading strategy based on statistical arbitrage principles. It includes:

- **Data Collection**: Automated download of ETF price data from Yahoo Finance
- **Cointegration Testing**: Engle-Granger test to validate suitable pairs
- **Spread Calculation**: OLS regression for hedge ratio determination
- **Signal Generation**: Mean reversion trading signals with configurable thresholds
- **Backtesting**: Comprehensive performance analysis with key metrics
- **Visualization**: Rich plots and charts for analysis

## 📊 Features

### Core Strategy
- **Static Hedge Ratio**: Traditional approach using fixed hedge ratios
- **Multiple ETF Pairs**: Pre-configured analysis of popular ETF pairs
- **Configurable Parameters**: Adjustable entry/exit thresholds

### Performance Metrics
- Total Return
- Sharpe Ratio (annualized)
- Maximum Drawdown
- Win Rate
- Total Number of Trades
- Average Trade Return

### Visualization
- Spread analysis with standard deviation bands
- Trading signals overlay
- Cumulative PnL tracking
- Performance metrics comparison

### Basic Usage

Run the complete analysis on multiple ETF pairs:

```bash
python etf_pairs_trading.py
```

### Advanced Usage

#### Single Pair Analysis
```python
from etf_pairs_trading import ETFPairsTrader

# Create trader instance
trader = ETFPairsTrader("SPY", "IVV", start_date="2018-01-01")

# Run complete analysis
performance = trader.run_complete_analysis(entry_threshold=1.0, exit_threshold=0.0)
```

#### Step-by-Step Analysis
```python
from etf_pairs_trading import ETFPairsTrader

# Create trader
trader = ETFPairsTrader("SPY", "IVV", start_date="2018-01-01")

# Step 1: Download data
data = trader.download_data()

# Step 2: Test cointegration
pvalue = trader.test_cointegration()

# Step 3: Calculate spread
spread = trader.calculate_spread()

# Step 4: Plot spread
trader.plot_spread()

# Step 5: Generate signals
signals = trader.generate_signals(entry_threshold=1.0, exit_threshold=0.0)

# Step 6: Calculate performance
performance = trader.calculate_performance()

# Step 7: Plot performance
trader.plot_performance()
```

#### Multiple Pairs Analysis
```python
from etf_pairs_trading import ETFPairsTrader

# Define pairs to analyze
pairs = [("SPY", "IVV"), ("XLF", "VFH"), ("QQQ", "XLK")]

results = {}
for pair1, pair2 in pairs:
    trader = ETFPairsTrader(pair1, pair2, start_date="2018-01-01")
    performance = trader.run_complete_analysis()
    results[f"{pair1}_{pair2}"] = performance
```

## 📈 ETF Pairs Analyzed

The project includes analysis of these popular ETF pairs:

| Pair | Description | Category |
|------|-------------|----------|
| SPY/IVV | S&P 500 ETFs | Large Cap |
| XLF/VFH | Financial Sector ETFs | Sector |
| QQQ/XLK | Technology ETFs | Tech |
| IWM/VTWO | Small Cap ETFs | Small Cap |

## 🔧 Configuration

### Entry/Exit Thresholds
- **Entry Threshold**: Number of standard deviations for trade entry (default: 1.0)
- **Exit Threshold**: Number of standard deviations for trade exit (default: 0.0 = mean)

### Date Range
- **Start Date**: Beginning of data collection (default: "2018-01-01")
- **End Date**: End of data collection (default: today)

## 📊 Strategy Logic

### Entry Conditions
- **Long Spread**: When spread < -1 std (buy pair1, sell pair2)
- **Short Spread**: When spread > +1 std (sell pair1, buy pair2)

### Exit Conditions
- **Long Position**: Exit when spread >= mean (0 std)
- **Short Position**: Exit when spread <= mean (0 std)

### Hedge Ratio Calculation
- **Static**: OLS regression on entire dataset

## 📈 Performance Metrics Explained

### Sharpe Ratio
Annualized risk-adjusted return measure:
```
Sharpe = √252 × (Mean Daily Return) / (Std Daily Return)
```

### Maximum Drawdown
Largest peak-to-trough decline in cumulative returns.

### Win Rate
Percentage of profitable trades:
```
Win Rate = (Winning Trades) / (Total Trades)
```

## 🎨 Visualization Features

### Spread Analysis
- Spread time series with mean and standard deviation bands
- Entry/exit points marked on spread chart
- Multiple standard deviation levels (1σ, 2σ)

### Performance Tracking
- Cumulative PnL over time
- Trade entry/exit visualization
- Performance metrics summary

## 🔬 Technical Implementation

### Cointegration Testing
Uses Engle-Granger two-step method:
```python
from statsmodels.tsa.stattools import coint
score, pvalue, _ = coint(price1, price2)
```

### Hedge Ratio Calculation
OLS regression for optimal hedge ratio:
```python
import statsmodels.api as sm
X = sm.add_constant(price2)
model = sm.OLS(price1, X).fit()
hedge_ratio = model.params[1]
```

### Spread Calculation
```python
spread = price1 - hedge_ratio * price2
```

## 📋 Requirements

- Python 3.8+
- pandas
- numpy
- matplotlib
- seaborn
- statsmodels
- scipy
- yfinance

## 📝 License

This project is open source and available under the MIT License.