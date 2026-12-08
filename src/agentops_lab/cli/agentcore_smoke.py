"""Run the two live NVDA smoke scenarios against a deployed AgentCore Runtime."""

import argparse
import json
import sys
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import boto3
from botocore.client import BaseClient
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from pydantic import ValidationError

from agentops_lab.models.workflow import InvestmentReport
from agentops_lab.retrieval.sec import TICKER

SCENARIOS = {
    "default": None,
    "export-controls": "What export-control risks does NVIDIA disclose?",
}


def invoke(client: BaseClient, runtime_arn: str, question: str | None) -> InvestmentReport:
    session = {"agentRuntimeArn": runtime_arn, "runtimeSessionId": str(uuid4())}
    payload = {"ticker": TICKER}
    if question is not None:
        payload["question"] = question
    response = client.invoke_agent_runtime(
        **session, contentType="application/json", payload=json.dumps(payload).encode()
    )
    try:
        with closing(response["response"]) as body:
            if response["statusCode"] != 200:
                raise ValueError(f"Unexpected HTTP status {response['statusCode']}.")
            return InvestmentReport.model_validate_json(body.read())
    finally:
        client.stop_runtime_session(**session)


def check_report(report: InvestmentReport, question: str | None) -> str | None:
    if report.status != "completed" or report.errors:
        details = "; ".join(f"{issue.agent}: {issue.message}" for issue in report.errors)
        return f"Report status {report.status}." + (f" {details}" if details else "")
    if report.ticker != TICKER or (question is not None and report.question != question):
        return "The report does not match the requested ticker or question."
    accepted = (
        report.key_findings
        + report.material_risks
        + report.bullish_arguments
        + report.bearish_arguments
    )
    if not accepted:
        return "The completed report has no accepted claims."
    source_ids = {source.source_id for source in report.sources}
    for item in accepted:
        claim_ids = set(item.claim.source_ids)
        quote_ids = {quote.source_id for quote in item.claim.quotes}
        if not quote_ids <= claim_ids <= source_ids:
            return f"Accepted claim {item.claim.claim_id} has an unresolved citation."
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runtime-arn", required=True, help="ARN from Terraform agent_runtime_arn."
    )
    parser.add_argument(
        "--output-dir", type=Path, help="Optional directory for the two JSON reports."
    )
    args = parser.parse_args()
    client = boto3.client(
        "bedrock-agentcore",
        region_name="eu-central-1",
        config=Config(read_timeout=180, retries={"mode": "standard", "total_max_attempts": 1}),
    )
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    failed = False
    for name, question in SCENARIOS.items():
        try:
            report = invoke(client, args.runtime_arn, question)
        except ValidationError:
            issue = "AgentCore returned an invalid report."
        except (BotoCoreError, ClientError, ValueError) as error:
            issue = f"AgentCore call or session stop failed ({type(error).__name__})."
        else:
            if args.output_dir is not None:
                (args.output_dir / f"{name}.json").write_text(
                    report.model_dump_json(indent=2) + "\n", encoding="utf-8"
                )
            print(
                f"{name}: {report.status}, {report.elapsed_ms / 1000:.1f} s, "
                f"{report.research_rounds} research rounds, {len(report.sources)} sources, "
                f"{len(report.model_calls)} model calls"
            )
            issue = check_report(report, question)
        if issue:
            failed = True
            print(f"{name}: {issue}", file=sys.stderr)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
