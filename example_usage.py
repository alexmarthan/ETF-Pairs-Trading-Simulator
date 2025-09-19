"""
Example Usage of ETF Pairs Trading Strategy
This script demonstrates various ways to use the ETF pairs trading project.
"""

from etf_pairs_trading import ETFPairsTrader

def example_single_pair_analysis():
    """Example: Analyze a single ETF pair with custom parameters."""
    print("="*60)
    print("EXAMPLE 1: Single Pair Analysis")
    print("="*60)
    
    # Create trader for SPY vs IVV
    trader = ETFPairsTrader("SPY", "IVV", start_date="2020-01-01")
    
    # Run analysis with custom thresholds
    performance = trader.run_complete_analysis(
        entry_threshold=1.5,  # More conservative entry
        exit_threshold=0.0    # Exit at mean
    )
    
    return performance

def example_custom_analysis():
    """Example: Custom analysis with step-by-step approach."""
    print("\n" + "="*60)
    print("EXAMPLE 2: Custom Step-by-Step Analysis")
    print("="*60)
    
    # Create trader
    trader = ETFPairsTrader("XLF", "VFH", start_date="2021-01-01")
    
    # Step 1: Download data
    data = trader.download_data()
    print(f"Data shape: {data.shape}")
    
    # Step 2: Test cointegration
    pvalue = trader.test_cointegration()
    
    # Step 3: Calculate spread
    spread = trader.calculate_spread()
    
    # Step 4: Plot spread
    trader.plot_spread()
    
    # Step 5: Generate signals with custom parameters
    signals = trader.generate_signals(entry_threshold=2.0, exit_threshold=0.5)
    
    # Step 6: Calculate performance
    performance = trader.calculate_performance()
    
    # Step 7: Plot performance
    trader.plot_performance()
    
    return performance

def example_multiple_pairs():
    """Example: Analyze multiple pairs and find the best one."""
    print("\n" + "="*60)
    print("EXAMPLE 3: Multiple Pairs Analysis")
    print("="*60)
    
    # Define pairs to analyze
    pairs = [
        ("SPY", "IVV"),
        ("XLF", "VFH"),
        ("QQQ", "XLK"),
        ("IWM", "VTWO")
    ]
    
    results = {}
    
    for pair1, pair2 in pairs:
        print(f"\nAnalyzing {pair1} vs {pair2}...")
        
        try:
            # Quick analysis (shorter time period for demo)
            trader = ETFPairsTrader(pair1, pair2, start_date="2022-01-01")
            
            # Download data and test cointegration
            trader.download_data()
            pvalue = trader.test_cointegration()
            
            # Only proceed if cointegrated
            if pvalue < 0.05:
                trader.calculate_spread()
                trader.generate_signals()
                performance = trader.calculate_performance()
                results[f"{pair1}_{pair2}"] = performance
                print(f"✅ {pair1}/{pair2}: Sharpe = {performance['sharpe_ratio']:.2f}")
            else:
                print(f"❌ {pair1}/{pair2}: Not cointegrated")
                
        except Exception as e:
            print(f"❌ Error analyzing {pair1}/{pair2}: {e}")
            continue
    
    # Find best performing pair
    if results:
        best_pair = max(results.keys(), key=lambda x: results[x]['sharpe_ratio'])
        best_sharpe = results[best_pair]['sharpe_ratio']
        print(f"\n🏆 Best performing pair: {best_pair} (Sharpe: {best_sharpe:.2f})")
    
    return results

def main():
    """Run all examples."""
    print("ETF PAIRS TRADING STRATEGY - EXAMPLE USAGE")
    print("="*60)
    
    # Run examples
    try:
        # Example 1: Single pair analysis
        example_single_pair_analysis()
        
        # Example 2: Custom step-by-step analysis
        example_custom_analysis()
        
        # Example 3: Multiple pairs analysis
        example_multiple_pairs()
        
    except KeyboardInterrupt:
        print("\n\nAnalysis interrupted by user.")
    except Exception as e:
        print(f"\n\nError during analysis: {e}")
    
    print("\n" + "="*60)
    print("EXAMPLE USAGE COMPLETE")
    print("="*60)

if __name__ == "__main__":
    main() 