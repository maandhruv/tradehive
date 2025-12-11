from tradingagents.metrics.performance_metrics import PerformanceMetrics

def example_usage():
    # Initialize metrics collector
    metrics = PerformanceMetrics()
    
    # Start timing the analysis
    metrics.start_analysis()
    
    # Log data source usage throughout the analysis
    metrics.log_data_source_usage('yahoo_finance')
    metrics.log_data_source_usage('google_news')
    metrics.log_data_source_usage('reddit')
    
    # Log agent communications
    metrics.log_agent_communication()  # Call this whenever agents communicate
    
    # Example data
    bull_report = {
        'market_sentiment': 0.8,
        'technical_score': 75,
        'fundamental_score': 65,
        'risk_level': 40
    }
    
    bear_report = {
        'market_sentiment': 0.7,
        'technical_score': 70,
        'fundamental_score': 60,
        'risk_level': 45
    }
    
    risk_reports = [
        {'risk_score': 65, 'volatility': 0.15},
        {'risk_score': 70, 'volatility': 0.17},
        {'risk_score': 60, 'volatility': 0.14}
    ]
    
    decisions = [
        {'direction': 'buy', 'confidence': 80},
        {'direction': 'sell', 'confidence': 75},
        {'direction': 'buy', 'confidence': 85}
    ]
    
    actual_returns = [0.05, -0.03, 0.02]  # Corresponding returns for each decision
    
    # End timing
    metrics.end_analysis()
    
    # Generate comprehensive metrics report
    report = metrics.generate_metrics_report(
        bull_report=bull_report,
        bear_report=bear_report,
        risk_reports=risk_reports,
        decisions=decisions,
        actual_returns=actual_returns
    )
    
    # Save metrics to file
    metrics.save_metrics(report, 'results/metrics/baseline_metrics.json')
    
    return report

if __name__ == "__main__":
    metrics_report = example_usage()
    print("Metrics Report:")
    import json
    print(json.dumps(metrics_report, indent=4))