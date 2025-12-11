from typing import Dict, Any, List
from langchain.schema import HumanMessage, SystemMessage

class MarketRegimeAnalyst:
    """Analyzes market conditions to determine the current market regime."""

    def __init__(self, llm, toolkit):
        self.llm = llm
        self.toolkit = toolkit
        self.system_prompt = """You are a Market Regime Analyst specialized in identifying market conditions.
Your task is to analyze market data and classify the current market regime as either:
1. Bullish (trending upward with strong momentum)
2. Bearish (trending downward with negative sentiment)
3. Sideways (range-bound or consolidating)

Consider multiple timeframes and factors:
- Price trends and momentum
- Volatility patterns
- Volume analysis
- Market breadth
- Sector rotation
- Technical indicators
- Macroeconomic conditions

Provide a confidence score (0-100%) for your regime classification."""

    def detect_regime(self, market_data: Dict[str, Any], news_data: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze market conditions and determine the current regime.
        
        Args:
            market_data: Dictionary containing technical indicators and market stats
            news_data: Dictionary containing relevant market news and sentiment
            
        Returns:
            Dict containing regime classification and confidence score
        """
        # Format the input data for analysis
        analysis_prompt = self._format_analysis_prompt(market_data, news_data)
        
        # Get regime classification from LLM
        messages = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=analysis_prompt)
        ]
        
        response = self.llm.invoke(messages)
        
        # Parse the response
        regime_info = self._parse_regime_response(response.content)
        return regime_info
    
    def calculate_agent_weights(self, regime_info: Dict[str, Any]) -> Dict[str, float]:
        """Calculate agent weights based on the detected market regime.
        
        Args:
            regime_info: Dictionary containing regime classification and confidence
            
        Returns:
            Dictionary mapping agent types to their weights (0-1)
        """
        regime = regime_info['regime']
        confidence = regime_info['confidence']
        
        # Base weights
        weights = {
            'technical': 0.25,
            'fundamental': 0.25,
            'sentiment': 0.25,
            'news': 0.25
        }
        
        # Adjust weights based on regime
        if regime == 'bullish':
            weights.update({
                'technical': 0.35,  # Technical signals more reliable in uptrends
                'fundamental': 0.30,
                'sentiment': 0.20,
                'news': 0.15
            })
        elif regime == 'bearish':
            weights.update({
                'technical': 0.30,
                'fundamental': 0.20,
                'sentiment': 0.30,  # Sentiment more important in downtrends
                'news': 0.20
            })
        else:  # sideways
            weights.update({
                'technical': 0.40,  # Range-bound markets favor technical analysis
                'fundamental': 0.25,
                'sentiment': 0.20,
                'news': 0.15
            })
            
        # Adjust weights based on confidence
        confidence_factor = confidence / 100
        for agent_type in weights:
            # Higher confidence means more extreme weight adjustments
            weights[agent_type] = 0.25 + (weights[agent_type] - 0.25) * confidence_factor
            
        return weights

    def _format_analysis_prompt(self, market_data: Dict[str, Any], news_data: Dict[str, Any]) -> str:
        """Format the data into a prompt for regime analysis."""
        prompt = f"""Please analyze the current market regime based on the following data:

Market Technical Indicators:
{self._format_market_data(market_data)}

Recent Market News and Events:
{self._format_news_data(news_data)}

Based on this information:
1. Classify the current market regime as either Bullish, Bearish, or Sideways
2. Provide a confidence score (0-100%)
3. List the key factors supporting your classification
4. Note any potential regime change signals

Format your response as:
REGIME: [classification]
CONFIDENCE: [score]
FACTORS: [list key points]
SIGNALS: [potential changes]"""
        return prompt

    def _format_market_data(self, market_data: Dict[str, Any]) -> str:
        """Format market technical data for the prompt."""
        formatted_data = []
        
        # Process indicators if available
        if 'indicators' in market_data:
            indicators = market_data['indicators']
            
            # Format moving averages
            if 'ma_50' in indicators and 'ma_200' in indicators:
                ma_50 = indicators['ma_50'][-1] if indicators['ma_50'] else None
                ma_200 = indicators['ma_200'][-1] if indicators['ma_200'] else None
                if ma_50 and ma_200:
                    formatted_data.append(f"- 50-day MA: {ma_50:.2f}")
                    formatted_data.append(f"- 200-day MA: {ma_200:.2f}")
                    formatted_data.append(f"- MA Cross: {'Bullish' if ma_50 > ma_200 else 'Bearish'}")
            
            # Format RSI
            if 'rsi' in indicators:
                rsi = indicators['rsi'][-1] if indicators['rsi'] else None
                if rsi is not None:
                    formatted_data.append(f"- RSI: {rsi:.2f}")
                    if rsi > 70:
                        formatted_data.append("- RSI indicates overbought conditions")
                    elif rsi < 30:
                        formatted_data.append("- RSI indicates oversold conditions")
            
            # Format MACD
            if 'macd' in indicators:
                macd = indicators['macd'][-1] if indicators['macd'] else None
                if macd is not None:
                    formatted_data.append(f"- MACD: {macd:.2f}")
            
            # Format Bollinger Bands
            if 'bollinger' in indicators:
                boll = indicators['bollinger']
                if all(key in boll for key in ['upper', 'middle', 'lower']):
                    if boll['upper'] and boll['middle'] and boll['lower']:
                        formatted_data.append(f"- Bollinger Bands:")
                        formatted_data.append(f"  Upper: {boll['upper'][-1]:.2f}")
                        formatted_data.append(f"  Middle: {boll['middle'][-1]:.2f}")
                        formatted_data.append(f"  Lower: {boll['lower'][-1]:.2f}")
        
        if not formatted_data:
            formatted_data.append("Insufficient technical indicator data available")
            
        return "\n".join(formatted_data)

    def _format_news_data(self, news_data: Dict[str, Any]) -> str:
        """Format news data for the prompt."""
        formatted_news = []
        
        # Format global news
        if 'global_news' in news_data:
            formatted_news.append("Global Market News:")
            if isinstance(news_data['global_news'], str):
                formatted_news.append(f"- {news_data['global_news']}")
            elif isinstance(news_data['global_news'], dict):
                for key, value in news_data['global_news'].items():
                    formatted_news.append(f"- {key}: {value}")
            elif isinstance(news_data['global_news'], list):
                for item in news_data['global_news']:
                    if isinstance(item, dict) and 'title' in item:
                        formatted_news.append(f"- {item['title']}")
                    else:
                        formatted_news.append(f"- {str(item)}")
                        
        # Format company fundamentals
        if 'company_fundamentals' in news_data:
            formatted_news.append("\nCompany Fundamentals:")
            if isinstance(news_data['company_fundamentals'], str):
                formatted_news.append(f"- {news_data['company_fundamentals']}")
            elif isinstance(news_data['company_fundamentals'], dict):
                for key, value in news_data['company_fundamentals'].items():
                    formatted_news.append(f"- {key}: {value}")
        
        if not formatted_news:
            formatted_news.append("No relevant market news available")
            
        return "\n".join(formatted_news)

    def _parse_regime_response(self, response: str) -> Dict[str, Any]:
        """Parse the LLM response into structured regime information."""
        lines = response.split('\n')
        regime_info = {
            'regime': 'sideways',  # default
            'confidence': 50,      # default
            'factors': [],
            'signals': []
        }
        
        for line in lines:
            if line.startswith('REGIME:'):
                regime = line.split(':')[1].strip().lower()
                if regime in ['bullish', 'bearish', 'sideways']:
                    regime_info['regime'] = regime
            elif line.startswith('CONFIDENCE:'):
                try:
                    confidence = float(line.split(':')[1].strip().replace('%', ''))
                    regime_info['confidence'] = min(100, max(0, confidence))
                except ValueError:
                    pass
            elif line.startswith('FACTORS:'):
                factors = line.split(':')[1].strip().split(';')
                regime_info['factors'] = [f.strip() for f in factors if f.strip()]
            elif line.startswith('SIGNALS:'):
                signals = line.split(':')[1].strip().split(';')
                regime_info['signals'] = [s.strip() for s in signals if s.strip()]
                
        return regime_info