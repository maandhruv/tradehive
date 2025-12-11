# TradingAgents/graph/trading_graph.py

import os
from pathlib import Path
import json
from datetime import date
from typing import Dict, Any, Tuple, List, Optional

from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI

from tradingagents.metrics.performance_metrics import PerformanceMetrics

from langgraph.prebuilt import ToolNode

from tradingagents.agents import *
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.agents.utils.memory import FinancialSituationMemory
from tradingagents.agents.utils.agent_states import (
    AgentState,
    InvestDebateState,
    RiskDebateState,
)
from tradingagents.dataflows.interface import set_config

from .conditional_logic import ConditionalLogic
from .setup import GraphSetup
from .propagation import Propagator
from .reflection import Reflector
from .signal_processing import SignalProcessor


class TradingAgentsGraph:
    """Main class that orchestrates the trading agents framework."""

    def __init__(
        self,
        selected_analysts=["market", "social", "news", "fundamentals"],
        debug=False,
        config: Dict[str, Any] = None,
    ):
        """Initialize the trading agents graph and components.

        Args:
            selected_analysts: List of analyst types to include
            debug: Whether to run in debug mode
            config: Configuration dictionary. If None, uses default config
        """
        self.debug = debug
        self.config = config or DEFAULT_CONFIG

        # Update the interface's config
        set_config(self.config)

        # Create necessary directories
        os.makedirs(
            os.path.join(self.config["project_dir"], "dataflows/data_cache"),
            exist_ok=True,
        )

        # Initialize LLMs
        if self.config["llm_provider"].lower() == "openai" or self.config["llm_provider"] == "ollama" or self.config["llm_provider"] == "openrouter":
            self.deep_thinking_llm = ChatOpenAI(model=self.config["deep_think_llm"], base_url=self.config["backend_url"])
            self.quick_thinking_llm = ChatOpenAI(model=self.config["quick_think_llm"], base_url=self.config["backend_url"])
        elif self.config["llm_provider"].lower() == "anthropic":
            self.deep_thinking_llm = ChatAnthropic(model=self.config["deep_think_llm"], base_url=self.config["backend_url"])
            self.quick_thinking_llm = ChatAnthropic(model=self.config["quick_think_llm"], base_url=self.config["backend_url"])
        elif self.config["llm_provider"].lower() == "google":
            self.deep_thinking_llm = ChatGoogleGenerativeAI(model=self.config["deep_think_llm"])
            self.quick_thinking_llm = ChatGoogleGenerativeAI(model=self.config["quick_think_llm"])
        else:
            raise ValueError(f"Unsupported LLM provider: {self.config['llm_provider']}")
        
        self.toolkit = Toolkit(config=self.config)

        # Initialize memories
        self.bull_memory = FinancialSituationMemory("bull_memory", self.config)
        self.bear_memory = FinancialSituationMemory("bear_memory", self.config)
        self.trader_memory = FinancialSituationMemory("trader_memory", self.config)
        self.invest_judge_memory = FinancialSituationMemory("invest_judge_memory", self.config)
        self.risk_manager_memory = FinancialSituationMemory("risk_manager_memory", self.config)

        # Create tool nodes
        self.tool_nodes = self._create_tool_nodes()

        # Initialize components
        self.conditional_logic = ConditionalLogic()
        self.graph_setup = GraphSetup(
            self.quick_thinking_llm,
            self.deep_thinking_llm,
            self.toolkit,
            self.tool_nodes,
            self.bull_memory,
            self.bear_memory,
            self.trader_memory,
            self.invest_judge_memory,
            self.risk_manager_memory,
            self.conditional_logic,
        )

        self.propagator = Propagator()
        self.reflector = Reflector(self.quick_thinking_llm)
        self.signal_processor = SignalProcessor(self.quick_thinking_llm)

        # State tracking
        self.curr_state = None
        self.ticker = None
        self.log_states_dict = {}  # date to full state dict
        
        # Initialize metrics tracking
        self.metrics = PerformanceMetrics()

        # Set up the graph
        self.graph = self.graph_setup.setup_graph(selected_analysts)

    def _create_tool_nodes(self) -> Dict[str, ToolNode]:
        """Create tool nodes for different data sources."""
        def wrap_with_metrics(tool, source_name):
            if hasattr(tool, 'func'):  # If it's a StructuredTool
                original_func = tool.func
                
                def wrapped_func(*args, **kwargs):
                    """Wrapped function that logs data source usage before execution."""
                    self.metrics.log_data_source_usage(source_name)
                    return original_func(*args, **kwargs)
                
                # Create a new StructuredTool with the wrapped function
                wrapped_func.__name__ = original_func.__name__
                wrapped_func.__doc__ = original_func.__doc__
                tool.func = wrapped_func
                return tool
            else:  # If it's a regular function
                def wrapper(*args, **kwargs):
                    """Wrapped function that logs data source usage before execution."""
                    self.metrics.log_data_source_usage(source_name)
                    return tool(*args, **kwargs)
                
                wrapper.__name__ = getattr(tool, '__name__', f'fetch_{source_name}')
                wrapper.__doc__ = getattr(tool, '__doc__', f"Fetch data from {source_name}")
                return wrapper

        return {
            "market": ToolNode(
                [
                    # online tools
                    wrap_with_metrics(self.toolkit.get_YFin_data_online, 'yahoo_finance'),
                    wrap_with_metrics(self.toolkit.get_stockstats_indicators_report_online, 'stockstats'),
                    # offline tools
                    wrap_with_metrics(self.toolkit.get_YFin_data, 'yahoo_finance'),
                    wrap_with_metrics(self.toolkit.get_stockstats_indicators_report, 'stockstats'),
                ]
            ),
            "social": ToolNode(
                [
                    # online tools
                    wrap_with_metrics(self.toolkit.get_stock_news_openai, 'openai'),
                    # offline tools
                    wrap_with_metrics(self.toolkit.get_reddit_stock_info, 'reddit'),
                ]
            ),
            "news": ToolNode(
                [
                    # online tools
                    wrap_with_metrics(self.toolkit.get_global_news_openai, 'openai'),
                    wrap_with_metrics(self.toolkit.get_google_news, 'google_news'),
                    # offline tools
                    wrap_with_metrics(self.toolkit.get_finnhub_news, 'finnhub'),
                    wrap_with_metrics(self.toolkit.get_reddit_news, 'reddit'),
                ]
            ),
            "fundamentals": ToolNode(
                [
                    # online tools
                    wrap_with_metrics(self.toolkit.get_fundamentals_openai, 'openai'),
                    # offline tools
                    wrap_with_metrics(self.toolkit.get_finnhub_company_insider_sentiment, 'finnhub'),
                    wrap_with_metrics(self.toolkit.get_finnhub_company_insider_transactions, 'finnhub'),
                    wrap_with_metrics(self.toolkit.get_simfin_balance_sheet, 'simfin'),
                    wrap_with_metrics(self.toolkit.get_simfin_cashflow, 'simfin'),
                    wrap_with_metrics(self.toolkit.get_simfin_income_stmt, 'simfin'),
                ]
            ),
        }

    def propagate(self, company_name, trade_date):
        """Run the trading agents graph for a company on a specific date."""
        
        # Start metrics tracking
        self.metrics.start_analysis()

        self.ticker = company_name

        # Initialize state
        init_agent_state = self.propagator.create_initial_state(
            company_name, trade_date
        )
        args = self.propagator.get_graph_args()

        if self.debug:
            # Debug mode with tracing
            trace = []
            for chunk in self.graph.stream(init_agent_state, **args):
                if len(chunk["messages"]) == 0:
                    pass
                else:
                    chunk["messages"][-1].pretty_print()
                    trace.append(chunk)

            final_state = trace[-1]
        else:
            # Standard mode without tracing
            final_state = self.graph.invoke(init_agent_state, **args)

        # Store current state for reflection
        self.curr_state = final_state

        # Ensure market regime info is correctly set in the state
        if "market_regime" in final_state:
            market_regime = final_state["market_regime"]
            # Verify it has all required fields
            if not isinstance(market_regime.get("regime_info", {}), dict):
                market_regime["regime_info"] = {
                    "regime": "unknown",
                    "confidence": 0,
                    "factors": [],
                    "signals": []
                }
            if not isinstance(market_regime.get("adjusted_weights", {}), dict):
                market_regime["adjusted_weights"] = {}

        # Log state
        self._log_state(trade_date, final_state)

        # End metrics tracking and collect metrics
        self.metrics.end_analysis()
        
        # Calculate metrics
        metrics_report = self.metrics.generate_metrics_report(
            bull_report=final_state["investment_debate_state"]["bull_history"][-1] if final_state["investment_debate_state"]["bull_history"] else {},
            bear_report=final_state["investment_debate_state"]["bear_history"][-1] if final_state["investment_debate_state"]["bear_history"] else {},
            risk_reports=[
                final_state["risk_debate_state"]["risky_history"][-1] if final_state["risk_debate_state"]["risky_history"] else {},
                final_state["risk_debate_state"]["neutral_history"][-1] if final_state["risk_debate_state"]["neutral_history"] else {},
                final_state["risk_debate_state"]["safe_history"][-1] if final_state["risk_debate_state"]["safe_history"] else {}
            ],
            decisions=[final_state["final_trade_decision"]],
            actual_returns=[]  # Will be updated in reflect_and_remember
        )
        
        # Save metrics
        self.metrics.save_metrics(
            metrics_report,
            f"eval_results/{self.ticker}/TradingAgentsStrategy_logs/metrics_{trade_date}.json"
        )

        # Return decision and processed signal
        return final_state, self.process_signal(final_state["final_trade_decision"])

    def _log_state(self, trade_date, final_state):
        """Log the final state to a JSON file."""
        self.log_states_dict[str(trade_date)] = {
            "company_of_interest": final_state["company_of_interest"],
            "trade_date": final_state["trade_date"],
            "market_report": final_state["market_report"],
            "sentiment_report": final_state["sentiment_report"],
            "news_report": final_state["news_report"],
            "fundamentals_report": final_state["fundamentals_report"],
            "market_regime": {
                "regime": final_state.get("market_regime", {}).get("regime", "unknown"),
                "confidence": final_state.get("market_regime", {}).get("confidence", 0),
                "adjusted_weights": final_state.get("market_regime", {}).get("adjusted_weights", {}),
            },
            "investment_debate_state": {
                "bull_history": final_state["investment_debate_state"]["bull_history"],
                "bear_history": final_state["investment_debate_state"]["bear_history"],
                "history": final_state["investment_debate_state"]["history"],
                "current_response": final_state["investment_debate_state"][
                    "current_response"
                ],
                "judge_decision": final_state["investment_debate_state"][
                    "judge_decision"
                ],
            },
            "trader_investment_decision": final_state["trader_investment_plan"],
            "risk_debate_state": {
                "risky_history": final_state["risk_debate_state"]["risky_history"],
                "safe_history": final_state["risk_debate_state"]["safe_history"],
                "neutral_history": final_state["risk_debate_state"]["neutral_history"],
                "history": final_state["risk_debate_state"]["history"],
                "judge_decision": final_state["risk_debate_state"]["judge_decision"],
            },
            "investment_plan": final_state["investment_plan"],
            "final_trade_decision": final_state["final_trade_decision"],
        }

        # Save to file
        directory = Path(f"eval_results/{self.ticker}/TradingAgentsStrategy_logs/")
        directory.mkdir(parents=True, exist_ok=True)

        with open(
            f"eval_results/{self.ticker}/TradingAgentsStrategy_logs/full_states_log_{trade_date}.json",
            "w",
        ) as f:
            json.dump(self.log_states_dict, f, indent=4)

    def reflect_and_remember(self, returns_losses):
        """Reflect on decisions and update memory based on returns."""
        self.reflector.reflect_bull_researcher(
            self.curr_state, returns_losses, self.bull_memory
        )
        self.reflector.reflect_bear_researcher(
            self.curr_state, returns_losses, self.bear_memory
        )
        self.reflector.reflect_trader(
            self.curr_state, returns_losses, self.trader_memory
        )
        self.reflector.reflect_invest_judge(
            self.curr_state, returns_losses, self.invest_judge_memory
        )
        self.reflector.reflect_risk_manager(
            self.curr_state, returns_losses, self.risk_manager_memory
        )
        
        # Update metrics with actual returns
        trade_date = self.curr_state["trade_date"]
        
        # Load the previous metrics
        metrics_file = f"eval_results/{self.ticker}/TradingAgentsStrategy_logs/metrics_{trade_date}.json"
        if os.path.exists(metrics_file):
            with open(metrics_file, 'r') as f:
                metrics = json.load(f)
                
            # Update with actual returns
            metrics_report = self.metrics.generate_metrics_report(
                bull_report=self.curr_state["investment_debate_state"]["bull_history"][-1] if self.curr_state["investment_debate_state"]["bull_history"] else {},
                bear_report=self.curr_state["investment_debate_state"]["bear_history"][-1] if self.curr_state["investment_debate_state"]["bear_history"] else {},
                risk_reports=[
                    self.curr_state["risk_debate_state"]["risky_history"][-1] if self.curr_state["risk_debate_state"]["risky_history"] else {},
                    self.curr_state["risk_debate_state"]["neutral_history"][-1] if self.curr_state["risk_debate_state"]["neutral_history"] else {},
                    self.curr_state["risk_debate_state"]["safe_history"][-1] if self.curr_state["risk_debate_state"]["safe_history"] else {}
                ],
                decisions=[self.curr_state["final_trade_decision"]],
                actual_returns=[returns_losses]
            )
            
            # Save updated metrics
            self.metrics.save_metrics(metrics_report, metrics_file)

    def process_signal(self, full_signal):
        """Process a signal to extract the core decision."""
        return self.signal_processor.process_signal(full_signal)
