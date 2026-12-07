"""Wire the investment workflow to its AWS dependencies."""

from langchain_aws import ChatBedrockConverse
from langgraph.graph.state import CompiledStateGraph

from agentops_lab.bedrock import build_agent_reasoner, load_bedrock_model
from agentops_lab.models.workflow import InvestmentRequest, WorkflowLimits
from agentops_lab.retrieval.filing_store import load_filing_store
from agentops_lab.retrieval.sec import COMPANY, TICKER
from agentops_lab.workflows.investment_analysis import build_investment_graph

DEFAULT_MODEL = "eu.amazon.nova-pro-v1:0"


def build_request(ticker: str, question: str | None) -> InvestmentRequest:
    if ticker != TICKER:
        raise ValueError(f"The SEC pilot supports {TICKER} only.")
    if question is None:
        return InvestmentRequest(company=COMPANY, ticker=ticker)
    return InvestmentRequest(company=COMPANY, ticker=ticker, question=question)


def load_analysis(limits: WorkflowLimits) -> tuple[ChatBedrockConverse, CompiledStateGraph]:
    model = load_bedrock_model(max_tokens=limits.max_output_tokens, default_model_id=DEFAULT_MODEL)
    store = load_filing_store(embedding_attempts=1)
    reasoner = build_agent_reasoner(model)
    graph = build_investment_graph(reasoner, store, limits=limits)
    return model, graph
