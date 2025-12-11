import unittest
from unittest.mock import Mock, patch
from tradingagents.agents.regime_detector.market_regime_analyst import MarketRegimeAnalyst
from tradingagents.agents.regime_detector.integrator import RegimeIntegrator
from tradingagents.agents.regime_detector.config import RegimeDetectorConfig

class TestMarketRegimeAnalyst(unittest.TestCase):
    def setUp(self):
        self.llm = Mock()
        self.toolkit = Mock()
        self.analyst = MarketRegimeAnalyst(self.llm, self.toolkit)
        
    def test_detect_regime_bullish(self):
        # Mock LLM response for bullish market
        mock_response = Mock()
        mock_response.content = """REGIME: BULLISH
CONFIDENCE: 85
FACTORS: Strong upward trend; High volume; Positive momentum
SIGNALS: None"""
        self.llm.invoke.return_value = mock_response
        
        # Test data
        market_data = {
            "price_data": "Sample price data",
            "indicators": {
                "ma_50": "50 SMA data",
                "rsi": "RSI data"
            }
        }
        news_data = {
            "global_news": "Sample news",
            "sentiment": "Positive"
        }
        
        # Get regime detection
        result = self.analyst.detect_regime(market_data, news_data)
        
        # Verify results
        self.assertEqual(result['regime'], 'bullish')
        self.assertEqual(result['confidence'], 85)
        self.assertListEqual(
            result['factors'],
            ['Strong upward trend', 'High volume', 'Positive momentum']
        )
        
    def test_calculate_agent_weights_bullish(self):
        # Test bullish regime weight calculations
        regime_info = {
            'regime': 'bullish',
            'confidence': 90
        }
        
        weights = self.analyst.calculate_agent_weights(regime_info)
        
        # Verify weight adjustments
        self.assertGreater(weights['technical'], weights['news'])
        self.assertGreater(weights['fundamental'], weights['sentiment'])
        self.assertTrue(all(0 <= w <= 1 for w in weights.values()))
        
    def test_low_confidence_regime(self):
        # Test behavior with low confidence regime detection
        mock_response = Mock()
        mock_response.content = """REGIME: SIDEWAYS
CONFIDENCE: 30
FACTORS: Mixed signals
SIGNALS: Potential trend forming"""
        self.llm.invoke.return_value = mock_response
        
        market_data = {"price_data": "data"}
        news_data = {"news": "data"}
        
        result = self.analyst.detect_regime(market_data, news_data)
        
        # Verify results show low confidence
        self.assertEqual(result['confidence'], 30)
        self.assertEqual(result['regime'], 'sideways')

class TestRegimeIntegrator(unittest.TestCase):
    def setUp(self):
        self.llm = Mock()
        self.toolkit = Mock()
        self.config = RegimeDetectorConfig(
            lookback_days=30,
            min_confidence_threshold=0.7
        )
        self.integrator = RegimeIntegrator(self.llm, self.toolkit, self.config)
        
    @patch('tradingagents.agents.regime_detector.integrator.get_YFin_data_window')
    @patch('tradingagents.agents.regime_detector.integrator.get_stock_stats_indicators_window')
    def test_gather_market_data(self, mock_indicators, mock_price_data):
        # Mock return values
        mock_price_data.return_value = "Sample price data"
        mock_indicators.return_value = "Sample indicator data"
        
        state = {
            'company_of_interest': 'AAPL',
            'trade_date': '2025-11-01'
        }
        
        result = self.integrator._gather_market_data(state)
        
        # Verify data gathering
        self.assertIn('price_data', result)
        self.assertIn('indicators', result)
        self.assertTrue(mock_price_data.called)
        self.assertTrue(mock_indicators.called)
        
    def test_adjust_signals_low_confidence(self):
        # Test that signals aren't adjusted when confidence is low
        signals = {
            'technical': 0.8,
            'fundamental': 0.6,
            'sentiment': 0.4
        }
        
        regime_info = {
            'regime': 'bullish',
            'confidence': 50  # Below threshold
        }
        
        adjusted = self.integrator.adjust_signals(signals, regime_info)
        
        # Verify no adjustments made
        self.assertEqual(signals, adjusted)
        
    def test_adjust_signals_high_confidence(self):
        # Test signal adjustment with high confidence
        signals = {
            'technical': 0.8,
            'fundamental': 0.6,
            'sentiment': 0.4
        }
        
        regime_info = {
            'regime': 'bullish',
            'confidence': 90
        }
        
        adjusted = self.integrator.adjust_signals(signals, regime_info)
        
        # Verify adjustments made according to regime
        self.assertNotEqual(signals, adjusted)
        self.assertGreater(adjusted['technical'], signals['technical'])
        
if __name__ == '__main__':
    unittest.main()