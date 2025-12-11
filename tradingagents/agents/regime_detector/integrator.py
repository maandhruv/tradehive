from typing import Dict, Any, Optional
import os
import io
import json
import pandas as pd
import numpy as np
from .market_regime_analyst import MarketRegimeAnalyst
from .config import RegimeDetectorConfig, default_config
from tradingagents.dataflows.interface import (
    get_YFin_data_window,
    get_global_news_openai,
    get_fundamentals_openai,
)

class RegimeIntegrator:
    """Integrates market regime detection with the trading system."""
    
    def __init__(
        self,
        llm,
        toolkit,
        config: Optional[RegimeDetectorConfig] = None
    ):
        """Initialize the regime integrator.
        
        Args:
            llm: Language model interface
            toolkit: Trading toolkit instance
            config: Optional custom configuration
        """
        self.llm = llm
        self.toolkit = toolkit
        self.config = config or default_config
        self.regime_analyst = MarketRegimeAnalyst(llm, toolkit)
        self._current_regime = None
        self._regime_confidence = 0.0
        
    def _get_default_regime_state(self) -> Dict[str, Any]:
        """Return default regime state when analysis fails."""
        return {
            'regime_info': {
                'regime': 'unknown',
                'confidence': 0,
                'factors': ['Insufficient data or error during analysis'],
                'signals': []
            },
            'adjusted_weights': {
                'technical': 0.25,
                'fundamental': 0.25,
                'sentiment': 0.25,
                'news': 0.25
            }
        }
    
    def detect_market_regime(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze current market conditions and detect regime.
        
        Args:
            state: Current trading state containing date and symbol info
            
        Returns:
            Dict containing regime analysis and adjusted weights
        """
        try:
            print(f"\n=== Market Regime Detection ===")
            print(f"Company: {state.get('company_of_interest')}")
            print(f"Date: {state.get('trade_date')}")
            
            # Gather market data for analysis
            market_data = self._gather_market_data(state)
            if market_data.get('indicators'):
                print(f"✓ Market data gathered successfully")
                print(f"  - Available indicators: {', '.join(market_data.get('indicators', {}).keys())}")
            else:
                print("✗ Warning: No market indicators available")
                return self._get_default_regime_state()
            
            # Gather news data
            news_data = self._gather_news_data(state)
            print(f"✓ News data gathered successfully")
            print(f"  - News types: {', '.join(news_data.keys())}")
            
            # Get regime classification
            regime_info = self.regime_analyst.detect_regime(market_data, news_data)
            print(f"\n=== Regime Analysis ===")
            print(f"Detected Regime: {regime_info.get('regime', 'unknown').upper()}")
            print(f"Confidence: {regime_info.get('confidence', 0)}%")
            
            # Update internal state
            self._current_regime = regime_info.get('regime', 'unknown')
            self._regime_confidence = regime_info.get('confidence', 0)
            
            # Calculate weight adjustments
            adjusted_weights = self.regime_analyst.calculate_agent_weights(regime_info)
            print(f"\n=== Weight Adjustments ===")
            for agent, weight in adjusted_weights.items():
                print(f"  - {agent.capitalize()}: {weight:.2f}")
            
            # Create simplified market regime data
            simplified_regime = {
                "regime": self._current_regime,
                "confidence": self._regime_confidence,
                "adjusted_weights": adjusted_weights,
                "date": state["trade_date"],
                "symbol": state["company_of_interest"]
            }
            
            # Save regime data
            try:
                # Get absolute path to market_regimes directory
                base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
                regime_dir = os.path.join(base_dir, 'market_regimes')
                os.makedirs(regime_dir, exist_ok=True)
                
                # Create filename with date and symbol
                filename = f"regime_{state['company_of_interest']}_{state['trade_date'].replace('-', '')}.json"
                regime_file = os.path.join(regime_dir, filename)
                
                print(f"\n=== Saving Regime Data ===")
                print(f"Location: {regime_file}")
                
                with open(regime_file, 'w') as f:
                    json.dump(simplified_regime, f, indent=4)
                print(f"✓ Regime data saved successfully")
                
            except Exception as e:
                print(f"✗ Error saving regime data: {str(e)}")
                print(f"  - Attempted path: {regime_file}")
                print(f"  - Base directory: {base_dir}")
            
            # Update state with simplified data
            state["market_regime"] = simplified_regime
            print(f"\n=== Market Regime Detection Complete ===")
            
            return state
            
        except Exception as e:
            print(f"\n✗ Error in market regime detection: {str(e)}")
            return self._get_default_regime_state()
    
    def adjust_signals(self, signals: Dict[str, float], regime_info: Dict[str, Any]) -> Dict[str, float]:
        """Adjust trading signals based on current regime.
        
        Args:
            signals: Dictionary of trading signals from different agents
            regime_info: Current regime classification and confidence
            
        Returns:
            Adjusted trading signals
        """
        if regime_info['confidence'] < self.config.min_confidence_threshold:
            return signals  # Don't adjust if confidence is too low
            
        regime = regime_info['regime']
        adjustments = self.config.weight_adjustments[regime]
        
        adjusted_signals = {}
        for signal_type, value in signals.items():
            if signal_type in adjustments:
                adjustment_factor = adjustments[signal_type]
                adjusted_signals[signal_type] = value * adjustment_factor
            else:
                adjusted_signals[signal_type] = value
                
        return adjusted_signals
    
    def get_current_regime(self) -> str:
        """Get the current market regime classification."""
        return self._current_regime if self._current_regime else "unknown"
    
    def get_regime_confidence(self) -> float:
        """Get the confidence score for the current regime classification."""
        return self._regime_confidence
    
    def _gather_market_data(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Gather relevant market data for regime analysis.
        
        Args:
            state: Current trading state
            
        Returns:
            Dictionary containing market technical data
        """
        ticker = state['company_of_interest']
        curr_date = state['trade_date']
        
        # Get price history
        price_data = get_YFin_data_window(
            ticker,
            curr_date,
            self.config.lookback_days
        )
        
        print(f"Debug: First 200 chars of price_data: {price_data[:200]}")
        
        # Get technical indicators
        indicators = {}
        data_file = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 
                                'dataflows', 'data_cache', 
                                f'{ticker}-YFin-data-2010-11-01-{curr_date}.csv')
        
        # Use the get_YFin_data_window function since it handles data retrieval and caching
        price_data = get_YFin_data_window(
            ticker,
            curr_date,
            self.config.lookback_days
        )
        
        # Convert the string data back to DataFrame
        import io
        price_lines = price_data.split('\n')
        
        # Find where the actual data starts (after the header text)
        data_start = None
        data_lines = []
        header = None
        
        for line in price_lines:
            line = line.strip()
            if not line:  # Skip empty lines
                continue
            if line.startswith('##'):  # Skip comment lines
                continue
            if line.startswith('Date'):  # Found the header
                header = line
                continue
            if header and line:  # If we have a header and this is a data line
                data_lines.append(line)
                
        if not header:
            raise ValueError(f"Could not find data headers in price data for {ticker}")
            
        # Create DataFrame from the cleaned data
        df_data = []
        for line in data_lines:
            parts = line.split()
            if len(parts) >= 2:  # At least need an index and some data
                # Skip the index number at the start if present
                if parts[0].isdigit():
                    parts = parts[1:]
                
                # Check if we have a valid date
                if any(part.startswith('2025') for part in parts):
                    # Find the date field
                    date_idx = next(i for i, part in enumerate(parts) if part.startswith('2025'))
                    date = parts[date_idx]
                    
                    # Reconstruct the row with the correct fields
                    data_row = [date]  # Start with date
                    remaining_data = parts[date_idx + 1:]  # Get the data after date
                    if len(remaining_data) >= 7:  # Ensure we have all required fields
                        data_row.extend(remaining_data[:7])  # Add the next 7 fields
                        df_data.append(data_row)
        
        # Create DataFrame with proper columns
        columns = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume', 'Dividends', 'Stock_Splits']
        price_data_df = pd.DataFrame(df_data, columns=columns)
        
        print("Debug: Sample of parsed data:")
        print(df_data[:3])  # Print first 3 rows of raw data
        
        # Convert numeric columns
        numeric_columns = ['Open', 'High', 'Low', 'Close', 'Volume', 'Dividends', 'Stock_Splits']
        for col in numeric_columns:
            if col in price_data_df.columns:
                price_data_df[col] = pd.to_numeric(price_data_df[col], errors='coerce')
                
        # Convert Date to datetime
        price_data_df['Date'] = pd.to_datetime(price_data_df['Date'])
        
        print(f"Debug: DataFrame columns: {price_data_df.columns.tolist()}")
        print(f"Debug: First few rows:\n{price_data_df.head()}")
        
        # Ensure we have the correct column names and data
        price_col = 'Close' if 'Close' in price_data_df.columns else 'Adj Close'
        if price_col not in price_data_df.columns:
            raise ValueError(f"Could not find price column (Close or Adj Close) in data for {ticker}. Available columns: {price_data_df.columns.tolist()}")
            
        # Sort DataFrame by date to ensure correct calculation of indicators
        price_data_df = price_data_df.sort_values('Date')
        
        try:
            # Moving averages with minimum periods to handle initial NaN values
            price_data_df['ma_50'] = price_data_df[price_col].rolling(window=50, min_periods=1).mean()
            price_data_df['ma_200'] = price_data_df[price_col].rolling(window=200, min_periods=1).mean()
            
            # RSI calculation with error handling
            delta = price_data_df[price_col].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14, min_periods=1).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14, min_periods=1).mean()
            rs = gain / loss.replace(0, float('inf'))  # Handle division by zero
            price_data_df['rsi'] = 100 - (100 / (1 + rs))
            
            # MACD with minimum periods
            exp1 = price_data_df[price_col].ewm(span=12, adjust=False, min_periods=1).mean()
            exp2 = price_data_df[price_col].ewm(span=26, adjust=False, min_periods=1).mean()
            price_data_df['macd'] = exp1 - exp2
            
            # Bollinger Bands with minimum periods
            ma20 = price_data_df[price_col].rolling(window=20, min_periods=1).mean()
            std20 = price_data_df[price_col].rolling(window=20, min_periods=1).std()
            price_data_df['boll_upper'] = ma20 + (std20 * 2)
            price_data_df['boll_middle'] = ma20
            price_data_df['boll_lower'] = ma20 - (std20 * 2)
            
            # Handle any remaining NaN values
            for col in ['ma_50', 'ma_200', 'rsi', 'macd', 'boll_upper', 'boll_middle', 'boll_lower']:
                price_data_df[col] = price_data_df[col].ffill().bfill()  # Forward fill then backward fill
            
            # Create the indicators dictionary with cleaned data
            indicators = {
                'ma_50': price_data_df['ma_50'].tolist(),
                'ma_200': price_data_df['ma_200'].tolist(),
                'rsi': price_data_df['rsi'].clip(0, 100).tolist(),  # Ensure RSI is between 0 and 100
                'macd': price_data_df['macd'].tolist(),
                'bollinger': {
                    'upper': price_data_df['boll_upper'].tolist(),
                    'middle': price_data_df['boll_middle'].tolist(),
                    'lower': price_data_df['boll_lower'].tolist()
                }
            }
            
        except Exception as e:
            print(f"Warning: Error calculating indicators: {str(e)}")
            # Provide default values if calculation fails
            zeros = [0] * len(price_data_df)
            indicators = {
                'ma_50': zeros.copy(),
                'ma_200': zeros.copy(),
                'rsi': [50] * len(price_data_df),  # Neutral RSI
                'macd': zeros.copy(),
                'bollinger': {
                    'upper': zeros.copy(),
                    'middle': zeros.copy(),
                    'lower': zeros.copy()
                }
            }
        
        # Return both the market data and calculated indicators
        return {
            'price_data': price_data,
            'indicators': indicators
        }
    
    def _gather_news_data(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Gather relevant news and sentiment data for regime analysis.
        
        Args:
            state: Current trading state
            
        Returns:
            Dictionary containing news and sentiment data
        """
        ticker = state['company_of_interest']
        curr_date = state['trade_date']
        
        return {
            'global_news': get_global_news_openai(curr_date),
            'company_fundamentals': get_fundamentals_openai(ticker, curr_date)
        }