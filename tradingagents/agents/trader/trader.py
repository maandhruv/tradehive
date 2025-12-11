import functools
import time
import json
from tradingagents.agents.regime_detector.integrator import RegimeIntegrator


def create_trader(llm, memory, toolkit):
    """Create a trader agent node with regime detection capabilities."""
    
    # Initialize regime integrator
    regime_integrator = RegimeIntegrator(llm, toolkit)
    
    def trader_node(state, name):
        # Get basic state info
        company_name = state["company_of_interest"]
        investment_plan = state["investment_plan"]
        market_research_report = state["market_report"]
        sentiment_report = state["sentiment_report"]
        news_report = state["news_report"]
        fundamentals_report = state["fundamentals_report"]

        # Detect market regime
        regime_analysis = regime_integrator.detect_market_regime(state)
        
        # Get the regime info from market_regime field (new structure)
        market_regime = regime_analysis.get("market_regime", {})
        regime = market_regime.get("regime", "unknown")
        confidence = market_regime.get("confidence", 0)
        adjusted_weights = market_regime.get("adjusted_weights", {
            "technical": 0.25,
            "fundamental": 0.25,
            "sentiment": 0.25,
            "news": 0.25
        })

        # Get relevant past memories
        curr_situation = f"{market_research_report}\n\n{sentiment_report}\n\n{news_report}\n\n{fundamentals_report}"
        past_memories = memory.get_memories(curr_situation, n_matches=2)

        past_memory_str = ""
        if past_memories:
            for i, rec in enumerate(past_memories, 1):
                past_memory_str += rec["recommendation"] + "\n\n"
        else:
            past_memory_str = "No past memories found."

        # Create enhanced context with regime information
        regime_context = f"""
Current Market Regime: {regime.upper()}
Confidence: {confidence}%

Agent Weight Adjustments:
{chr(10).join([f"- {agent.capitalize()}: {weight:.2f}" for agent, weight in adjusted_weights.items()])}
"""

        context = {
            "role": "user",
            "content": f"""Based on a comprehensive analysis by a team of analysts, here is an investment plan tailored for {company_name}. 
This plan incorporates insights from current technical market trends, macroeconomic indicators, and social media sentiment, 
adjusted for the current market regime.

Market Regime Analysis:
{regime_context}

Proposed Investment Plan: {investment_plan}

Use these insights, particularly the market regime context, to make an informed and strategic decision that aligns with 
current market conditions.""",
        }

        messages = [
            {
                "role": "system",
                "content": f"""You are a trading agent analyzing market data to make investment decisions. Based on your analysis and the current market regime, 
provide a specific recommendation to buy, sell, or hold. Your decision should carefully consider how the current market regime affects your strategy.

Consider these market regime implications:
1. In BULLISH regimes: Look for momentum continuation and strong technical setups
2. In BEARISH regimes: Focus on defensive positions and risk management
3. In SIDEWAYS regimes: Emphasize range-bound trading and technical levels

End with a firm decision and always conclude your response with 'FINAL TRANSACTION PROPOSAL: **BUY/HOLD/SELL**' to confirm your recommendation.

Past Trading Context:
{past_memory_str}""",
            },
            context,
        ]

        result = llm.invoke(messages)

        return {
            "messages": [result],
            "trader_investment_plan": result.content,
            "sender": name,
        }

    return functools.partial(trader_node, name="Trader")
