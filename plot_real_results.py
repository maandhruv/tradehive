from dotenv import load_dotenv
load_dotenv()
import os
import pandas as pd
import matplotlib.pyplot as plt
import re
from pathlib import Path

def find_real_results():
    """Find all real TradingAgents results"""
    results_dir = Path("results")
    
    all_results = {}
    
    for ticker_dir in results_dir.iterdir():
        if ticker_dir.is_dir():
            ticker = ticker_dir.name
            all_results[ticker] = {}
            
            for date_dir in ticker_dir.iterdir():
                if date_dir.is_dir():
                    date = date_dir.name
                    
                    # Look for reports
                    report_file = date_dir / "reports" / "market_report.md"
                    if report_file.exists():
                        decision = extract_decision(report_file)
                        all_results[ticker][date] = decision
    
    return all_results

def extract_decision(report_file):
    """Extract FINAL TRANSACTION PROPOSAL from report"""
    with open(report_file, 'r') as f:
        content = f.read()
    
    # Find the final decision
    match = re.search(r'FINAL TRANSACTION PROPOSAL:\s*\*\*([A-Z]+)\*\*', content)
    if match:
        return match.group(1)
    return "HOLD"

def simulate_portfolio_from_decisions(ticker, decisions, start_date="2025-08-19"):
    """Convert trading decisions to portfolio performance"""
    from tradingagents.dataflows.yfin_utils import YFinanceUtils
    
    # Get price data
    end_date = max(decisions.keys()) if decisions else "2024-09-02"
    price_data = YFinanceUtils.get_stock_data(ticker, start_date, end_date)
    
    # Find price column
    price_col = None
    for col in ['Adj Close', 'Close', 'Adj_Close']:
        if col in price_data.columns:
            price_col = col
            break
    
    if price_col is None:
        return None
    
    # Simulate portfolio based on decisions
    portfolio_value = [1.0]  # Start with $1
    position = 0  # 0 = no position, 1 = long, -1 = short
    
    for i in range(1, len(price_data)):
        date_str = price_data.index[i].strftime('%Y-%m-%d')
        
        # Check if we have a decision for this date
        if date_str in decisions:
            decision = decisions[date_str]
            if decision == "BUY":
                position = 1
            elif decision == "SELL":
                position = -1
            else:  # HOLD
                pass  # Keep current position
        
        # Calculate return based on position
        price_return = (price_data[price_col].iloc[i] / price_data[price_col].iloc[i-1]) - 1
        
        if position == 1:  # Long position
            portfolio_return = price_return
        elif position == -1:  # Short position  
            portfolio_return = -price_return
        else:  # No position
            portfolio_return = 0
        
        portfolio_value.append(portfolio_value[-1] * (1 + portfolio_return))
    
    return pd.Series(portfolio_value, index=price_data.index)

def plot_real_vs_mock():
    """Plot real TradingAgents results vs mock results"""
    
    # Find real results
    real_results = find_real_results()
    print("Found real results for:", list(real_results.keys()))
    
    for ticker in real_results.keys():
        if real_results[ticker]:  # If we have decisions for this ticker
            print(f"\nProcessing {ticker}...")
            print(f"Decisions found: {len(real_results[ticker])}")
            
            # Simulate portfolio performance
            real_portfolio = simulate_portfolio_from_decisions(ticker, real_results[ticker])
            
            if real_portfolio is not None:
                # Plot comparison
                plt.figure(figsize=(12, 8))
                
                # Real TradingAgents
                plt.plot(real_portfolio.index, real_portfolio.values, 
                        label='TradingAgents (Real)', color='red', linewidth=3)
                
                # Buy and Hold for comparison
                from tradingagents.dataflows.yfin_utils import YFinanceUtils
                price_data = YFinanceUtils.get_stock_data(ticker, "2025-08-19", "2025-09-07")
                price_col = 'Close' if 'Close' in price_data.columns else price_data.columns[-1]
                buy_hold = price_data[price_col] / price_data[price_col].iloc[0]
                
                plt.plot(buy_hold.index, buy_hold.values, 
                        label='Buy & Hold', color='blue', linewidth=2)
                
                plt.title(f'Real TradingAgents vs Buy & Hold - {ticker}')
                plt.xlabel('Date')
                plt.ylabel('Cumulative Return')
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                
                # Save plot
                os.makedirs('results/plots', exist_ok=True)
                plt.savefig(f'results/plots/real_vs_buyhold_{ticker}.png', dpi=300)
                plt.show()
                
                print(f"Final return for {ticker}: {real_portfolio.iloc[-1]:.2%}")

if __name__ == "__main__":
    plot_real_vs_mock()