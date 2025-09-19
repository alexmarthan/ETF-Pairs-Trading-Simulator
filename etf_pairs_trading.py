"""
ETF Pairs Trading Strategy
A statistical arbitrage strategy based on cointegrated ETF pairs.

This implementation includes:
- Data collection from Yahoo Finance
- Cointegration testing
- Spread calculation and visualization
- Trading signal generation
- Backtesting and performance analysis
"""

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import coint
import statsmodels.api as sm
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class ETFPairsTrader:
    def __init__(self, pair1, pair2, start_date="2018-01-01", end_date=None):
        """
        Initialize the ETF pairs trader.
        
        Parameters:
        pair1, pair2: ETF ticker symbols
        start_date: Start date for data collection
        end_date: End date for data collection (defaults to today)
        """
        self.pair1 = pair1
        self.pair2 = pair2
        self.start_date = start_date
        self.end_date = end_date
        self.data = None
        self.spread = None
        self.hedge_ratio = None
        self.cointegration_pvalue = None
        self.trades = None
        self.performance = None
        
    def download_data(self):
        """Download historical price data for both ETFs."""
        print(f"Downloading data for {self.pair1} and {self.pair2}...")
        
        # Download data
        etf1 = yf.download(self.pair1, start=self.start_date, end=self.end_date)
        etf2 = yf.download(self.pair2, start=self.start_date, end=self.end_date)

        if etf1.empty or etf2.empty:
            raise ValueError(f"Failed to download data for {self.pair1} or {self.pair2}")

        # Align data by date
        self.data = pd.DataFrame({
            f'{self.pair1}_close': etf1['Close'].iloc[:, 0],
            f'{self.pair2}_close': etf2['Close'].iloc[:, 0]
        }).dropna()

        print(f"Downloaded {len(self.data)} days of data")
        return self.data
    
    def test_cointegration(self):
        """Test for cointegration between the two ETFs."""
        print("Testing for cointegration...")
        
        price1 = self.data[f'{self.pair1}_close']
        price2 = self.data[f'{self.pair2}_close']
        
        # Engle-Granger cointegration test
        score, pvalue, _ = coint(price1, price2)
        self.cointegration_pvalue = pvalue
        
        print(f"Cointegration p-value: {pvalue:.4f}")
        if pvalue < 0.05:
            print("✅ ETFs are cointegrated - suitable for pairs trading!")
        else:
            print("❌ ETFs are not cointegrated - consider different pairs")
            
        return pvalue
    
    def calculate_spread(self):
        """Calculate the spread between the two ETFs using OLS regression."""
        print("Calculating spread...")
        
        price1 = self.data[f'{self.pair1}_close']
        price2 = self.data[f'{self.pair2}_close']
        
        # OLS regression to find hedge ratio
        X = sm.add_constant(price2)
        model = sm.OLS(price1, X).fit()
        self.hedge_ratio = model.params[1]
        
        # Calculate spread
        self.spread = price1 - self.hedge_ratio * price2
        
        print(f"Hedge ratio: {self.hedge_ratio:.4f}")
        print(f"Spread mean: {self.spread.mean():.4f}")
        print(f"Spread std: {self.spread.std():.4f}")
        
        return self.spread
    
    def plot_spread(self):
        """Plot the spread with mean and standard deviation bands."""
        if self.spread is None:
            print("Please calculate spread first!")
            return
            
        plt.figure(figsize=(15, 8))
        
        spread_mean = self.spread.mean()
        spread_std = self.spread.std()
        
        plt.plot(self.spread.index, self.spread.values, label='Spread', linewidth=1.5)
        plt.axhline(spread_mean, color='black', linestyle='-', label='Mean', alpha=0.7)
        plt.axhline(spread_mean + spread_std, color='red', linestyle='--', 
                   label=f'+1 Std ({spread_mean + spread_std:.2f})', alpha=0.7)
        plt.axhline(spread_mean - spread_std, color='green', linestyle='--', 
                   label=f'-1 Std ({spread_mean - spread_std:.2f})', alpha=0.7)
        plt.axhline(spread_mean + 2*spread_std, color='red', linestyle=':', 
                   label=f'+2 Std ({spread_mean + 2*spread_std:.2f})', alpha=0.5)
        plt.axhline(spread_mean - 2*spread_std, color='green', linestyle=':', 
                   label=f'-2 Std ({spread_mean - 2*spread_std:.2f})', alpha=0.5)
        
        plt.title(f'Spread between {self.pair1} and {self.pair2}', fontsize=16)
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Spread', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def generate_signals(self, entry_threshold=1.0, exit_threshold=0.0):
        """
        Generate trading signals based on spread thresholds.
        
        Parameters:
        entry_threshold: Number of standard deviations for entry (default 1.0)
        exit_threshold: Number of standard deviations for exit (default 0.0 = mean)
        """
        print("Generating trading signals...")
        
        spread_mean = self.spread.mean()
        spread_std = self.spread.std()
        
        # Calculate thresholds
        upper_entry = spread_mean + entry_threshold * spread_std
        lower_entry = spread_mean - entry_threshold * spread_std
        upper_exit = spread_mean + exit_threshold * spread_std
        lower_exit = spread_mean - exit_threshold * spread_std
        
        # Initialize signals
        signals = pd.DataFrame(index=self.spread.index)
        signals['spread'] = self.spread
        signals['position'] = 0  # 1 for long spread, -1 for short spread
        signals['entry_price'] = np.nan
        signals['exit_price'] = np.nan
        signals['pnl'] = 0.0
        
        position = 0
        entry_price = 0
        
        for i in range(1, len(signals)):
            current_spread = signals.iloc[i]['spread']
            prev_spread = signals.iloc[i-1]['spread']
            
            # Entry conditions
            if position == 0:  # No position
                if current_spread > upper_entry:  # Short spread
                    position = -1
                    entry_price = current_spread
                    signals.iloc[i, signals.columns.get_loc('position')] = position
                    signals.iloc[i, signals.columns.get_loc('entry_price')] = entry_price
                elif current_spread < lower_entry:  # Long spread
                    position = 1
                    entry_price = current_spread
                    signals.iloc[i, signals.columns.get_loc('position')] = position
                    signals.iloc[i, signals.columns.get_loc('entry_price')] = entry_price
            
            # Exit conditions
            elif position == 1:  # Long position
                if current_spread >= upper_exit:
                    # Calculate PnL
                    exit_price = current_spread
                    pnl = (exit_price - entry_price) * position
                    signals.iloc[i, signals.columns.get_loc('pnl')] = pnl
                    signals.iloc[i, signals.columns.get_loc('exit_price')] = exit_price
                    position = 0
                    entry_price = 0
            elif position == -1:  # Short position
                if current_spread <= lower_exit:
                    # Calculate PnL
                    exit_price = current_spread
                    pnl = (entry_price - exit_price) * abs(position)
                    signals.iloc[i, signals.columns.get_loc('pnl')] = pnl
                    signals.iloc[i, signals.columns.get_loc('exit_price')] = exit_price
                    position = 0
                    entry_price = 0
        
        self.trades = signals
        print(f"Generated {len(signals[signals['position'] != 0])} trading signals")
        return signals
    
    def calculate_performance(self):
        """Calculate performance metrics for the strategy."""
        if self.trades is None:
            print("Please generate signals first!")
            return
            
        # Calculate cumulative returns
        self.trades['cumulative_pnl'] = self.trades['pnl'].cumsum()
        
        # Performance metrics
        total_return = self.trades['cumulative_pnl'].iloc[-1]
        total_trades = len(self.trades[self.trades['pnl'] != 0])
        winning_trades = len(self.trades[self.trades['pnl'] > 0])
        losing_trades = len(self.trades[self.trades['pnl'] < 0])
        
        win_rate = winning_trades / total_trades if total_trades > 0 else 0
        
        # Sharpe ratio (annualized)
        daily_returns = self.trades['pnl'].dropna()
        sharpe_ratio = np.sqrt(252) * daily_returns.mean() / daily_returns.std() if daily_returns.std() > 0 else 0
        
        # Maximum drawdown
        cumulative = self.trades['cumulative_pnl']
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min()
        
        # Store performance metrics
        self.performance = {
            'total_return': total_return,
            'total_trades': total_trades,
            'winning_trades': winning_trades,
            'losing_trades': losing_trades,
            'win_rate': win_rate,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'avg_trade_return': total_return / total_trades if total_trades > 0 else 0
        }
        
        # Print results
        print("\n" + "="*50)
        print("PERFORMANCE SUMMARY")
        print("="*50)
        print(f"Total Return: ${total_return:,.2f}")
        print(f"Total Trades: {total_trades}")
        print(f"Winning Trades: {winning_trades}")
        print(f"Losing Trades: {losing_trades}")
        print(f"Win Rate: {win_rate:.2%}")
        print(f"Sharpe Ratio: {sharpe_ratio:.2f}")
        print(f"Max Drawdown: {max_drawdown:.2%}")
        print(f"Average Trade Return: ${self.performance['avg_trade_return']:.2f}")
        print("="*50)
        
        return self.performance
    
    def plot_performance(self):
        """Plot the cumulative PnL and trading signals."""
        if self.trades is None:
            print("Please generate signals first!")
            return
            
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 12))
        
        # Plot 1: Spread with signals
        spread_mean = self.spread.mean()
        spread_std = self.spread.std()
        
        ax1.plot(self.spread.index, self.spread.values, label='Spread', linewidth=1)
        ax1.axhline(spread_mean, color='black', linestyle='-', label='Mean', alpha=0.7)
        ax1.axhline(spread_mean + spread_std, color='red', linestyle='--', 
                   label=f'+1 Std', alpha=0.7)
        ax1.axhline(spread_mean - spread_std, color='green', linestyle='--', 
                   label=f'-1 Std', alpha=0.7)
        
        # Mark entry and exit points
        entries = self.trades[self.trades['entry_price'].notna()]
        exits = self.trades[self.trades['exit_price'].notna()]
        
        ax1.scatter(entries.index, entries['entry_price'], 
                   color='blue', marker='^', s=100, label='Entry', alpha=0.7)
        ax1.scatter(exits.index, exits['exit_price'], 
                   color='red', marker='v', s=100, label='Exit', alpha=0.7)
        
        ax1.set_title(f'Trading Signals for {self.pair1}/{self.pair2}', fontsize=14)
        ax1.set_ylabel('Spread')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Cumulative PnL
        ax2.plot(self.trades.index, self.trades['cumulative_pnl'], 
                label='Cumulative PnL', linewidth=2, color='green')
        ax2.set_title('Cumulative Profit & Loss', fontsize=14)
        ax2.set_xlabel('Date')
        ax2.set_ylabel('Cumulative PnL ($)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def run_complete_analysis(self, entry_threshold=1.0, exit_threshold=0.0):
        """Run the complete analysis pipeline."""
        print(f"Starting ETF Pairs Trading Analysis: {self.pair1} vs {self.pair2}")
        print("="*60)

        # Step 1: Download data
        self.download_data()
        
        # Step 2: Test cointegration
        self.test_cointegration()

        if self.cointegration_pvalue > 0.05:
            print("Aborting analysis — ETFs not cointegrated.")
            return None
        # Step 3: Calculate spread
        self.calculate_spread()
        
        # Step 4: Plot spread
        self.plot_spread()
        
        # Step 5: Generate signals
        self.generate_signals(entry_threshold, exit_threshold)
        
        # Step 6: Calculate performance
        self.calculate_performance()
        
        # Step 7: Plot performance
        self.plot_performance()
        
        return self.performance

def main():
    """Main function to run the ETF pairs trading analysis."""
    
    # Define ETF pairs to analyze
    pairs = [
        ("SPY", "IVV"),  # S&P 500 ETFs
        ("XLF", "VFH"),  # Financial sector ETFs
        ("QQQ", "XLK"),  # Tech ETFs
        ("IWM", "VTWO")  # Small cap ETFs
    ]
    
    results = {}
    
    for pair1, pair2 in pairs:
        print(f"\n{'='*60}")
        print(f"ANALYZING PAIR: {pair1} vs {pair2}")
        print(f"{'='*60}")
        
        # Create trader instance
        trader = ETFPairsTrader(pair1, pair2, start_date="2022-01-01")
        
        # Run complete analysis
        try:
            performance = trader.run_complete_analysis(entry_threshold=1.0, exit_threshold=0.0)
            if isinstance(performance, dict):
                results[f"{pair1}_{pair2}"] = performance
            else:
                print(f"❌ Skipping {pair1}/{pair2} — no valid performance data.")
        except Exception as e:
            print(f"Error analyzing {pair1}/{pair2}: {e}")
            continue
    
    # Summary of all results
    if results:
        print(f"\n{'='*60}")
        print("SUMMARY OF ALL PAIRS")
        print(f"{'='*60}")
        
        summary_df = pd.DataFrame(results).T
        summary_df = summary_df[['total_return', 'sharpe_ratio', 'max_drawdown', 'win_rate', 'total_trades']]
        summary_df.columns = ['Total Return ($)', 'Sharpe Ratio', 'Max Drawdown', 'Win Rate', 'Total Trades']
        
        print(summary_df.round(4))
        
        # Find best performing pair
        best_pair = summary_df['Sharpe Ratio'].idxmax()
        print(f"\nBest performing pair: {best_pair} (Sharpe: {summary_df.loc[best_pair, 'Sharpe Ratio']:.2f})")

if __name__ == "__main__":
    main() 