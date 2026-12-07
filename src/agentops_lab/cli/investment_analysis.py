"""Run the five-agent investment analysis on the indexed SEC filing."""

import argparse
import sys

from agentops_lab.analysis import build_request, load_analysis
from agentops_lab.models.workflow import ExecutionEvent, WorkflowLimits
from agentops_lab.retrieval.sec import TICKER


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticker", required=True, type=str.upper, choices=[TICKER])
    parser.add_argument("--question", help="Focus the analysis on a question about the SEC filing.")
    defaults = WorkflowLimits()
    parser.add_argument("--max-model-calls", type=int, default=defaults.max_model_calls)
    parser.add_argument("--max-research-rounds", type=int, default=defaults.max_research_rounds)
    parser.add_argument("--max-queries", type=int, default=defaults.max_queries)
    parser.add_argument("--max-chunks", type=int, default=defaults.max_chunks)
    parser.add_argument("--top-k", type=int, default=defaults.top_k)
    parser.add_argument("--max-output-tokens", type=int, default=defaults.max_output_tokens)
    args = vars(parser.parse_args())
    ticker = args.pop("ticker")
    question = args.pop("question")
    try:
        limits = WorkflowLimits.model_validate(args)
        request = build_request(ticker, question)
        model, graph = load_analysis(limits)
    except Exception as error:
        print(
            f"Investment analysis configuration failed ({type(error).__name__}).", file=sys.stderr
        )
        return 1

    print(f"Model {model.model_id} in {model.region_name}", file=sys.stderr)
    report = None
    try:
        for chunk in graph.stream(
            {"request": request}, stream_mode=["custom", "values"], version="v2"
        ):
            if chunk["type"] == "custom":
                event = ExecutionEvent.model_validate(chunk["data"])
                print(f"[{event.agent}] {event.summary}", file=sys.stderr, flush=True)
            elif "final_report" in chunk["data"]:
                report = chunk["data"]["final_report"]
    except Exception as error:
        print(f"Investment analysis failed ({type(error).__name__}).", file=sys.stderr)
        return 1
    if report is None:
        print("Investment analysis ended without a report.", file=sys.stderr)
        return 1
    print(report.model_dump_json(indent=2))
    return int(report.status == "failed")
