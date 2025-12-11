from tradingagents.agents.regime_detector.integrator import RegimeIntegrator
from tradingagents.agents.regime_detector.config import default_config

# Create a minimal state dictionary
state = {
    'company_of_interest': 'NVDA',
    'trade_date': '2025-10-31'
}

# Create a dummy LLM and toolkit (since we're just testing data gathering)
class DummyLLM:
    def __init__(self):
        pass

class DummyToolkit:
    def __init__(self):
        pass

# Initialize the regime integrator
regime_integrator = RegimeIntegrator(
    llm=DummyLLM(),
    toolkit=DummyToolkit(),
    config=default_config
)

# Test just the market data gathering
try:
    market_data = regime_integrator._gather_market_data(state)
    print("\nSuccessfully gathered market data:")
    print("Price data sample:", market_data['price_data'][:500] if market_data['price_data'] else "No price data")
    print("\nIndicators available:", list(market_data['indicators'].keys()) if market_data['indicators'] else "No indicators")
except Exception as e:
    print(f"Error gathering market data: {str(e)}")
    import traceback
    traceback.print_exc()