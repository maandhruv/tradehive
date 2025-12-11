import json
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional
import numpy as np # pyright: ignore[reportMissingImports]

class PerformanceMetrics:
    def __init__(self):
        self.start_time = None
        self.end_time = None
        self.agent_communications = 0
        self.data_sources_used = set()
        self.total_data_sources = {
            'market': ['yahoo_finance', 'finnhub', 'stockstats'],
            'news': ['google_news', 'reuters', 'bloomberg'],
            'social': ['reddit', 'twitter'],
            'fundamentals': ['company_profile', 'financial_statements', 'insider_trades']
        }

    def start_analysis(self):
        """Start timing the analysis"""
        self.start_time = time.time()

    def end_analysis(self):
        """End timing the analysis"""
        self.end_time = time.time()

    def log_data_source_usage(self, source: str):
        """Log when a data source is used"""
        self.data_sources_used.add(source)

    def log_agent_communication(self):
        """Increment agent communication counter"""
        self.agent_communications += 1

    def calculate_response_time(self) -> float:
        """Calculate total analysis time in seconds"""
        if self.start_time and self.end_time:
            return self.end_time - self.start_time
        return 0.0

    def calculate_information_coverage(self) -> float:
        """Calculate percentage of available data sources utilized"""
        total_sources = sum(len(sources) for sources in self.total_data_sources.values())
        return (len(self.data_sources_used) / total_sources) * 100

    def calculate_consensus_score(self, bull_report: str, bear_report: str) -> float:
        """Calculate agreement level between bull and bear researchers based on key points analysis
        
        Args:
            bull_report: String containing bull researcher's analysis
            bear_report: String containing bear researcher's analysis
            
        Returns:
            float: Consensus score (0-100)
        """
        def extract_key_points(text):
            key_points = set()
            # Look for bullet points, numbered lists, and key phrases
            indicators = ['•', '-', '1.', '2.', '3.', 'key', 'important', 'significant', 'notable']
            lines = text.lower().split('\n')
            for line in lines:
                if any(ind in line for ind in indicators):
                    # Clean and add the point
                    point = ' '.join(line.split()[1:])  # Remove the indicator
                    key_points.add(point.strip())
            return key_points
        
        # Extract key points from both reports
        bull_points = extract_key_points(bull_report)
        bear_points = extract_key_points(bear_report)
        
        if not bull_points or not bear_points:
            # Fallback to sentiment if no key points found
            bull_sentiment = self._extract_sentiment_from_text(bull_report)
            bear_sentiment = self._extract_sentiment_from_text(bear_report)
            sentiment_diff = abs(bull_sentiment - bear_sentiment)
            return max(50 - (sentiment_diff * 25), 0)  # Base consensus with sentiment adjustment
        
        # Calculate similarity based on shared points
        total_points = len(bull_points.union(bear_points))
        shared_points = len(bull_points.intersection(bear_points))
        
        return (shared_points / total_points * 100) if total_points > 0 else 50

    def calculate_risk_score(self, risk_reports: List[str]) -> float:
        """Calculate risk assessment score from risk management team reports
        
        Args:
            risk_reports: List of risk assessment reports (text) from different risk analysts
            
        Returns:
            float: Risk score (0-100)
        """
        risk_words = {
            'high': 100,
            'significant': 90,
            'elevated': 80,
            'moderate': 50,
            'manageable': 40,
            'low': 20,
            'minimal': 10
        }
        
        total_score = 0
        count = 0
        
        for report in risk_reports:
            if isinstance(report, str):
                report_lower = report.lower()
                for word, score in risk_words.items():
                    if word in report_lower:
                        total_score += score
                        count += 1
                        break
        
        return total_score / count if count > 0 else 50  # Default to moderate risk

    def calculate_decision_accuracy(self, 
                                 decisions: List[str], 
                                 actual_returns: List[float]) -> float:
        """Calculate percentage of profitable trade recommendations
        
        Args:
            decisions: List of trading decisions (text reports)
            actual_returns: List of actual returns for each decision
            
        Returns:
            float: Accuracy percentage (0-100)
        """
        if not actual_returns:
            # If no returns data available yet, return None or a default
            return None
            
        correct = 0
        total = 0
        
        for decision, actual_return in zip(decisions, actual_returns):
            if not isinstance(decision, str):
                continue
                
            # Extract decision from text (looking for "BUY", "SELL", or "HOLD")
            decision_lower = decision.lower()
            final_proposal = None
            
            # Look for the final transaction proposal
            lines = decision_lower.split('\n')
            for line in lines:
                if 'final transaction proposal' in line:
                    if 'buy' in line:
                        final_proposal = 'buy'
                    elif 'sell' in line:
                        final_proposal = 'sell'
                    elif 'hold' in line:
                        final_proposal = 'hold'
                    break
            
            # If no final proposal found, look for any buy/sell/hold mention
            if not final_proposal:
                if "buy" in decision_lower:
                    final_proposal = "buy"
                elif "sell" in decision_lower:
                    final_proposal = "sell"
                else:
                    final_proposal = "hold"
            
            # Skip if we couldn't determine the decision
            if not final_proposal:
                continue
                
            total += 1
            
            # Check if prediction matches actual return
            if (final_proposal == 'buy' and actual_return > 0) or \
               (final_proposal == 'sell' and actual_return < 0) or \
               (final_proposal == 'hold' and abs(actual_return) < 0.02):  # 2% threshold for hold
                correct += 1
        
        return (correct / total * 100) if total > 0 else None

    def calculate_confidence_level(self, decisions: List[str]) -> float:
        """Calculate average confidence in final decisions from text reports
        
        Args:
            decisions: List of trading decision reports (text)
            
        Returns:
            float: Average confidence level (0-100)
        """
        def analyze_decision_strength(text):
            # Pattern matching for confidence indicators
            strong_indicators = {
                'strong buy': 100,
                'strong sell': 100,
                'highly recommend': 95,
                'confident': 90,
                'clear indication': 85,
                'significant': 80,
                'recommend': 75,
                'suggest': 70,
                'potential': 65,
                'consider': 60,
                'monitor': 55
            }
            
            # Evidence strength indicators
            evidence_indicators = {
                'technical analysis confirms': 20,
                'multiple indicators': 15,
                'data shows': 15,
                'research indicates': 10,
                'trends suggest': 10,
                'market conditions': 5
            }
            
            text = text.lower()
            
            # Base confidence from decision strength
            confidence = 50  # Default moderate confidence
            for indicator, score in strong_indicators.items():
                if indicator in text:
                    confidence = max(confidence, score)
                    break
            
            # Add confidence based on evidence
            for evidence, bonus in evidence_indicators.items():
                if evidence in text:
                    confidence += bonus
            
            return min(100, confidence)  # Cap at 100
        
        if not decisions:
            return 50  # Default moderate confidence
        
        # Calculate confidence for each decision
        confidences = []
        for decision in decisions:
            if isinstance(decision, str):
                confidence = analyze_decision_strength(decision)
                confidences.append(confidence)
        
        return np.mean(confidences) if confidences else 50

    def get_agent_collaboration_score(self) -> int:
        """Get total number of inter-agent communications"""
        return self.agent_communications

    def _extract_sentiment_from_text(self, report: str) -> float:
        """Extract sentiment score from report text.
        Returns a value between -1 (very bearish) and 1 (very bullish)
        """
        # Keywords to look for
        bullish_words = ['bullish', 'positive', 'growth', 'increase', 'upward', 'strong', 'buy', 'opportunity']
        bearish_words = ['bearish', 'negative', 'decline', 'decrease', 'downward', 'weak', 'sell', 'risk']
        
        report = report.lower()
        
        # Count occurrences
        bull_count = sum(report.count(word) for word in bullish_words)
        bear_count = sum(report.count(word) for word in bearish_words)
        
        total_count = bull_count + bear_count
        if total_count == 0:
            return 0
            
        # Calculate sentiment score between -1 and 1
        return (bull_count - bear_count) / (bull_count + bear_count)

    def _extract_metrics(self, report: str) -> Dict[str, float]:
        """Helper method to extract numerical values from report text"""
        metrics = {}
        
        # If report is a string (markdown text)
        if isinstance(report, str):
            # Try to find numerical values in the text
            # This is a simple implementation - could be enhanced with regex
            lines = report.split('\n')
            for line in lines:
                # Look for lines with numbers
                if ':' in line:
                    key, value = line.split(':', 1)
                    try:
                        # Try to extract a number
                        value = float(''.join(c for c in value if c.isdigit() or c == '.'))
                        metrics[key.strip()] = value
                    except ValueError:
                        continue
        # If report is already a dictionary
        elif isinstance(report, dict):
            for key, value in report.items():
                if isinstance(value, (int, float)):
                    metrics[key] = float(value)
                    
        return metrics

    def calculate_regime_accuracy(self, 
                               regime_prediction: str, 
                               actual_returns: List[float], 
                               volatility: float) -> float:
        """Calculate accuracy of market regime prediction.
        
        Args:
            regime_prediction: Predicted regime (bullish, bearish, sideways)
            actual_returns: List of actual returns during the period
            volatility: Actual market volatility during the period
            
        Returns:
            float: Accuracy score (0-100)
        """
        if not actual_returns:
            return None
            
        # Calculate trend and volatility characteristics
        avg_return = np.mean(actual_returns)
        actual_volatility = np.std(actual_returns)
        
        # Determine actual regime
        actual_regime = 'sideways'
        if abs(avg_return) > 0.01:  # 1% threshold for trend
            actual_regime = 'bullish' if avg_return > 0 else 'bearish'
        if actual_volatility > volatility * 1.5:  # High volatility period
            actual_regime = 'sideways'
            
        # Score the prediction
        if regime_prediction.lower() == actual_regime:
            return 100
        elif regime_prediction.lower() == 'sideways' and abs(avg_return) < 0.02:
            return 70  # Partial credit for conservative prediction
        else:
            return 0

    def generate_metrics_report(self, 
                              bull_report: dict,
                              bear_report: dict,
                              risk_reports: List[dict],
                              decisions: List[dict],
                              actual_returns: List[float],
                              regime_info: Optional[Dict] = None) -> dict:
        """Generate comprehensive metrics report
        
        Returns:
            dict: All calculated metrics
        """
        metrics = {
            'timestamp': datetime.now().isoformat(),
            'response_time': self.calculate_response_time(),
            'decision_accuracy': self.calculate_decision_accuracy(decisions, actual_returns),
            'consensus_score': self.calculate_consensus_score(bull_report, bear_report),
            'risk_assessment_score': self.calculate_risk_score(risk_reports),
            'information_coverage': self.calculate_information_coverage(),
            'confidence_level': self.calculate_confidence_level(decisions),
            'agent_collaboration_score': self.get_agent_collaboration_score(),
            'data_sources_used': list(self.data_sources_used)
        }
        
        # Add regime detection metrics if available
        if regime_info:
            metrics['market_regime'] = {
                'predicted_regime': regime_info.get('regime', 'unknown'),
                'confidence': regime_info.get('confidence', 0),
                'key_factors': regime_info.get('factors', []),
                'change_signals': regime_info.get('signals', []),
                'weight_adjustments': regime_info.get('adjusted_weights', {}),
            }
            
            # Calculate regime prediction accuracy if we have returns data
            if actual_returns:
                metrics['regime_accuracy'] = self.calculate_regime_accuracy(
                    regime_info['regime'],
                    actual_returns,
                    np.std(actual_returns) if actual_returns else 0
                )
        
        return metrics

    def save_metrics(self, metrics: dict, output_path: str):
        """Save metrics to JSON file
        
        Args:
            metrics: Dictionary of calculated metrics
            output_path: Path to save the metrics file
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(metrics, f, indent=4)