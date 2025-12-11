import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
import os
import glob

def load_cached_data(ticker="AAPL", data_dir="tradingagents/dataflows/data_cache"):
    """Load data from cache directory"""
    # Look for files matching the ticker pattern
    pattern = os.path.join(data_dir, f"{ticker}*.csv")
    files = glob.glob(pattern)
    
    if not files:
        print(f"No data files found for {ticker} in {data_dir}")
        return None
    
    # Use the most recent file
    data_file = files[0]
    print(f"Loading data from: {data_file}")
    
    df = pd.read_csv(data_file)
    df['Date'] = pd.to_datetime(df['Date'])
    df.set_index('Date', inplace=True)
    
    return df

def load_real_trading_decisions(ticker="SPY", results_dir="results"):
    """Load real trading decisions from final_trade_decision.md files"""
    import re
    
    decisions = {}
    ticker_dir = os.path.join(results_dir, ticker)
    
    if not os.path.exists(ticker_dir):
        print(f"No results directory found for {ticker}")
        return decisions
    
    # Scan all date directories
    for date_dir in sorted(os.listdir(ticker_dir)):
        if os.path.isdir(os.path.join(ticker_dir, date_dir)):
            decision_file = os.path.join(ticker_dir, date_dir, "reports", "final_trade_decision.md")
            
            if os.path.exists(decision_file):
                try:
                    with open(decision_file, 'r', encoding='utf-8') as f:
                        content = f.read()
                    
                    # Extract decision using multiple patterns
                    decision = extract_decision_from_content(content)
                    decisions[date_dir] = decision
                    print(f"Found decision for {date_dir}: {decision}")
                    
                except Exception as e:
                    print(f"Error reading {decision_file}: {e}")
    
    return decisions

def extract_decision_from_content(content):
    """Extract trading decision from markdown content"""
    import re
    
    # Convert to uppercase for easier matching
    content_upper = content.upper()
    
    # Look for explicit recommendations with various patterns
    patterns = [
        r'\*\*RECOMMENDATION[:\s]*([A-Z]+)\*\*',
        r'\*\*I RECOMMEND[^*]*\*\*([A-Z]+)\*\*',
        r'\*\*([A-Z]+)\*\*[^*]*POSITION',
        r'RECOMMEND[^.]*\*\*([A-Z]+)\*\*',
        r'FINAL[^.]*:\s*\*\*([A-Z]+)\*\*',
        r'CONCLUSION[^.]*\*\*([A-Z]+)\*\*',
    ]
    
    for pattern in patterns:
        matches = re.findall(pattern, content_upper)
        for match in matches:
            if match in ['BUY', 'SELL', 'HOLD']:
                return match
    
    # Count keyword occurrences as fallback
    buy_count = content_upper.count('BUY')
    sell_count = content_upper.count('SELL') 
    hold_count = content_upper.count('HOLD')
    
    # Determine decision based on most frequent keyword
    if hold_count > buy_count and hold_count > sell_count:
        return 'HOLD'
    elif buy_count > sell_count:
        return 'BUY'
    elif sell_count > 0:
        return 'SELL'
    
    return 'HOLD'  # Default fallback

def generate_trading_signals_from_decisions(df, decisions):
    """Generate trading signals and portfolio values from real decisions"""
    
    portfolio_value = 100000  # Starting portfolio value
    position = 0  # 0 = no position, 1 = long, -1 = short
    trades = []
    portfolio_values = []
    
    for i in range(len(df)):
        date = df.index[i]
        date_str = date.strftime('%Y-%m-%d')
        price = df.iloc[i]['Close']
        
        # Check if we have a decision for this date
        if date_str in decisions:
            decision = decisions[date_str]
            
            # Convert decision to position
            if decision == 'BUY' and position != 1:
                trades.append({
                    'date': date,
                    'price': price,
                    'signal': 'BUY',
                    'position': 1
                })
                position = 1
            elif decision == 'SELL' and position != -1:
                trades.append({
                    'date': date,
                    'price': price,
                    'signal': 'SELL',
                    'position': -1
                })
                position = -1
            # HOLD doesn't change position
        
        # Calculate portfolio value based on current position
        if len(trades) > 0:
            last_trade = trades[-1]
            if last_trade['signal'] == 'BUY':
                # Long position: profit when price goes up
                portfolio_value = 100000 * (price / last_trade['price'])
            elif last_trade['signal'] == 'SELL':
                # Short position: profit when price goes down
                portfolio_value = 100000 * (2 - price / last_trade['price'])
        else:
            # No trades yet, maintain initial value
            portfolio_value = 100000
        
        portfolio_values.append(portfolio_value)
    
    return trades, portfolio_values
def plot_trading_chart(ticker="SPY", start_date="2025-08-19", end_date="2025-08-29"):  # Updated end date
    """Create a trading chart using real TradingAgents decisions"""
    
    # Load data
    df = load_cached_data(ticker)
    if df is None:
        return
    
    # Load real trading decisions first
    print(f"Loading real trading decisions for {ticker}...")
    decisions = load_real_trading_decisions(ticker)
    
    if not decisions:
        print(f"No trading decisions found for {ticker}")
        return
    
    # Find the actual date range where we have both price data and decisions
    available_dates = set(df.index.strftime('%Y-%m-%d'))
    decision_dates = set(decisions.keys())
    common_dates = available_dates.intersection(decision_dates)
    
    if not common_dates:
        print("No overlapping dates between price data and decisions")
        return
    
    # Adjust date range to available data
    min_common_date = min(common_dates)
    max_common_date = max(common_dates)
    
    print(f"Price data available from {df.index.min().strftime('%Y-%m-%d')} to {df.index.max().strftime('%Y-%m-%d')}")
    print(f"Decision data available from {min(decision_dates)} to {max(decision_dates)}")
    print(f"Common date range: {min_common_date} to {max_common_date}")
    
    # Use the intersection of requested dates and available data
    actual_start = max(start_date, min_common_date)
    actual_end = min(end_date, max_common_date)
    
    print(f"Using date range: {actual_start} to {actual_end}")
    
    # Filter date range
    df_filtered = df[actual_start:actual_end].copy()
    if df_filtered.empty:
        print(f"No data found for date range {actual_start} to {actual_end}")
        return
    
    # Generate trading signals from real decisions
    trades, portfolio_values = generate_trading_signals_from_decisions(df_filtered, decisions)
    
    # Rest of the plotting code remains the same...
    # Create the plot
    fig = plt.figure(figsize=(15, 12))
    
    # Define grid layout
    gs = fig.add_gridspec(4, 1, height_ratios=[1, 0.5, 2, 0.8], hspace=0.1)
    
    # 1. Portfolio Value and Broker Value (top panel)
    ax1 = fig.add_subplot(gs[0])
    
    # Portfolio value line
    ax1.plot(df_filtered.index, portfolio_values, 'r-', linewidth=2, label=f'TradingAgents Portfolio')
    
    # Calculate buy-and-hold comparison
    buy_hold_returns = df_filtered['Close'] / df_filtered['Close'].iloc[0] * 100000
    ax1.plot(df_filtered.index, buy_hold_returns, 'b-', linewidth=2, label='Buy & Hold', alpha=0.7)
    
    # Add portfolio value text
    final_value = portfolio_values[-1]
    buy_hold_final = buy_hold_returns.iloc[-1]
    ax1.text(0.98, 0.95, f'TA: ${final_value:.0f}\nB&H: ${buy_hold_final:.0f}', 
             transform=ax1.transAxes, ha='right', va='top', 
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white"))
    
    ax1.set_ylabel('Portfolio Value ($)')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    ax1.set_xticklabels([])
    
    # 2. P&L Dots (second panel)
    ax2 = fig.add_subplot(gs[1])
    
    # Calculate P&L for each trade
    pnl_data = []
    for i, trade in enumerate(trades[1:], 1):  # Skip first trade
        prev_trade = trades[i-1]
        if prev_trade['signal'] == 'BUY' and trade['signal'] == 'SELL':
            pnl = (trade['price'] - prev_trade['price']) / prev_trade['price'] * 100000
        elif prev_trade['signal'] == 'SELL' and trade['signal'] == 'BUY':
            pnl = (prev_trade['price'] - trade['price']) / prev_trade['price'] * 100000
        else:
            pnl = 0
        
        pnl_data.append({
            'date': trade['date'],
            'pnl': pnl,
            'positive': pnl > 0
        })
    
    # Plot P&L dots
    for pnl in pnl_data:
        color = 'blue' if pnl['positive'] else 'red'
        ax2.scatter(pnl['date'], 0, c=color, s=50, alpha=0.7)
    
    ax2.set_ylim(-1, 1)
    ax2.set_ylabel('Trade P&L')
    ax2.set_xticklabels([])
    ax2.grid(True, alpha=0.3)
    
    # Add legend for P&L
    from matplotlib.lines import Line2D
    legend_elements = [Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', 
                             markersize=8, label='Profitable'),
                      Line2D([0], [0], marker='o', color='w', markerfacecolor='red', 
                             markersize=8, label='Loss')]
    ax2.legend(handles=legend_elements, loc='upper left')
    
    # 3. Main candlestick chart with signals (main panel)
    ax3 = fig.add_subplot(gs[2])
    
    # Plot candlesticks
    for i, (date, row) in enumerate(df_filtered.iterrows()):
        open_price = row['Open']
        close_price = row['Close']
        high_price = row['High']
        low_price = row['Low']
        
        # Determine color
        color = 'red' if close_price < open_price else 'green'
        fill_color = 'red' if close_price < open_price else 'white'
        
        # Draw the high-low line
        ax3.plot([date, date], [low_price, high_price], color='gray', linewidth=0.8)
        
        # Draw the open-close rectangle
        height = abs(close_price - open_price)
        bottom = min(open_price, close_price)
        
        rect = plt.Rectangle((date - pd.Timedelta(hours=8), bottom), 
                           pd.Timedelta(hours=16), height, 
                           facecolor=fill_color, edgecolor=color, linewidth=0.8)
        ax3.add_patch(rect)
    
    # Add trading signals
    buy_signals = [t for t in trades if t['signal'] == 'BUY']
    sell_signals = [t for t in trades if t['signal'] == 'SELL']
    
    if buy_signals:
        buy_dates = [t['date'] for t in buy_signals]
        buy_prices = [t['price'] for t in buy_signals]
        ax3.scatter(buy_dates, buy_prices, marker='^', s=150, c='green', 
                   alpha=0.9, label=f'BUY ({len(buy_signals)})', zorder=5, edgecolors='black')
    
    if sell_signals:
        sell_dates = [t['date'] for t in sell_signals]
        sell_prices = [t['price'] for t in sell_signals]
        ax3.scatter(sell_dates, sell_prices, marker='v', s=150, c='red', 
                   alpha=0.9, label=f'SELL ({len(sell_signals)})', zorder=5, edgecolors='black')
    
    ax3.set_ylabel('Price ($)')
    ax3.legend(loc='upper left')
    ax3.grid(True, alpha=0.3)
    ax3.set_xticklabels([])
    
    # Add price info
    last_row = df_filtered.iloc[-1]
    info_text = f"{ticker} | O:{last_row['Open']:.2f} H:{last_row['High']:.2f} L:{last_row['Low']:.2f} C:{last_row['Close']:.2f}"
    ax3.text(0.02, 0.98, info_text, transform=ax3.transAxes, 
             ha='left', va='top', fontweight='bold',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))
    
    # 4. Volume chart (bottom panel)
    ax4 = fig.add_subplot(gs[3])
    
    # Plot volume bars
    for date, row in df_filtered.iterrows():
        open_price = row['Open']
        close_price = row['Close']
        volume = row['Volume']
        
        color = 'red' if close_price < open_price else 'lightgray'
        ax4.bar(date, volume, color=color, alpha=0.7, width=pd.Timedelta(hours=16))
    
    ax4.set_ylabel('Volume')
    ax4.set_xlabel('Date')
    ax4.grid(True, alpha=0.3)
    
    # Format x-axis
    ax4.tick_params(axis='x', rotation=45)
    
    # Add decision summary in the bottom panel
    filtered_decisions = {k: v for k, v in decisions.items() 
                         if actual_start <= k <= actual_end}
    
    buy_count = len([d for d in filtered_decisions.values() if d == 'BUY'])
    sell_count = len([d for d in filtered_decisions.values() if d == 'SELL'])
    hold_count = len([d for d in filtered_decisions.values() if d == 'HOLD'])
    
    legend_text = f"TradingAgents Decisions ({len(filtered_decisions)} days):\n"
    legend_text += f"BUY: {buy_count} | SELL: {sell_count} | HOLD: {hold_count}\n"
    legend_text += f"Executed Trades: {len(trades)}"
    
    ax4.text(0.02, 0.98, legend_text, transform=ax4.transAxes, 
             ha='left', va='top', fontsize=10, 
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.8))
    
    plt.tight_layout()
    plt.suptitle(f'TradingAgents Real Performance: ${ticker} ({actual_start} to {actual_end})', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    # Save the plot
    os.makedirs('results/plots', exist_ok=True)
    plt.savefig(f'results/plots/real_trading_chart_{ticker}_{actual_start}_{actual_end}.png', 
                dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print comprehensive summary
    print(f"\n=== TradingAgents Real Performance Analysis ===")
    print(f"Ticker: {ticker}")
    print(f"Analysis Period: {actual_start} to {actual_end}")
    print(f"Total Trading Days: {len(df_filtered)}")
    print(f"Days with Decisions: {len(filtered_decisions)}")
    print(f"\nDecision Breakdown:")
    print(f"  - BUY decisions: {buy_count}")
    print(f"  - SELL decisions: {sell_count}")  
    print(f"  - HOLD decisions: {hold_count}")
    print(f"\nExecution Summary:")
    print(f"  - Total Executed Trades: {len(trades)}")
    print(f"  - Starting Portfolio: $100,000.00")
    print(f"  - Final Portfolio: ${final_value:,.2f}")
    print(f"  - TradingAgents Return: {((final_value - 100000) / 100000 * 100):+.2f}%")
    print(f"  - Buy & Hold Return: {((buy_hold_final - 100000) / 100000 * 100):+.2f}%")
    print(f"  - Outperformance: {(((final_value - buy_hold_final) / buy_hold_final) * 100):+.2f}%")
    
    if len(trades) > 0:
        print(f"\nTrade History:")
        for i, trade in enumerate(trades):
            print(f"  {i+1}. {trade['signal']} on {trade['date'].strftime('%Y-%m-%d')} at ${trade['price']:.2f}")
    
    # Print all decisions for verification
    print(f"\n=== Daily Decision Log ===")
    for date_str in sorted(filtered_decisions.keys()):
        decision = filtered_decisions[date_str]
        marker = "📈" if decision == "BUY" else "📉" if decision == "SELL" else "➡️"
        print(f"{date_str}: {marker} {decision}")

if __name__ == "__main__":
    # Create the trading chart using real SPY decisions
    # Updated to use the actual available data range
    plot_trading_chart("MSFT", "2025-11-01", "2025-11-05")