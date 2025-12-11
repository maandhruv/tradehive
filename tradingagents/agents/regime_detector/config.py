from dataclasses import dataclass
from typing import Dict

@dataclass
class RegimeDetectorConfig:
    """Configuration for market regime detection."""
    
    # Historical lookback period for regime analysis
    lookback_days: int = 90
    
    # Minimum confidence score required to adjust weights
    min_confidence_threshold: float = 0.6
    
    # Relative weight adjustment factors for different regimes
    weight_adjustments: Dict[str, Dict[str, float]] = None
    
    def __post_init__(self):
        if self.weight_adjustments is None:
            self.weight_adjustments = {
                "bullish": {
                    "technical": 1.4,    # Technical signals more reliable in uptrends
                    "fundamental": 1.2,   # Fundamentals support momentum
                    "sentiment": 0.8,     # Less focus on sentiment
                    "news": 0.6          # News less impactful in strong trends
                },
                "bearish": {
                    "technical": 1.2,    # Technical signals still important
                    "fundamental": 0.8,   # Fundamentals may lag
                    "sentiment": 1.4,     # Sentiment crucial in downtrends
                    "news": 1.2          # News more impactful
                },
                "sideways": {
                    "technical": 1.6,    # Technical analysis crucial for range trading
                    "fundamental": 1.0,   # Neutral fundamentals weight
                    "sentiment": 0.8,     # Less emphasis on sentiment
                    "news": 0.6          # Reduced news impact
                }
            }

# Default configuration instance
default_config = RegimeDetectorConfig()