"""Run the two live NVDA smoke scenarios against a deployed AgentCore Runtime."""

import argparse
import json
import sys
from contextlib import closing
from pathlib import Path
from time import monotonic, sleep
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


def wait_for_image(client: BaseClient, runtime_arn: str, image_uri: str) -> None:
    runtime_id = runtime_arn.rsplit("/", 1)[-1]
    deadline = monotonic() + 300
    while monotonic() < deadline:
        runtime = client.get_agent_runtime(agentRuntimeId=runtime_id)
        endpoint = client.get_agent_runtime_endpoint(
            agentRuntimeId=runtime_id, endpointName="DEFAULT"
        )
        if runtime["status"].endswith("_FAILED") or endpoint["status"].endswith("_FAILED"):
            raise ValueError("AgentCore reported a runtime or endpoint failure.")
        deployed_image = runtime["agentRuntimeArtifact"]["containerConfiguration"]["containerUri"]
        if (
            deployed_image == image_uri
            and runtime["status"] == endpoint["status"] == "READY"
            and runtime["agentRuntimeVersion"] == endpoint.get("liveVersion")
        ):
            return
        sleep(5)
    raise ValueError("The DEFAULT endpoint did not become ready for the approved image.")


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


def check_report(
    report: InvestmentReport, question: str | None, expected_commit_sha: str | None = None
) -> tuple[str | None, str | None]:
    if report.status == "failed" or report.errors:
        details = "; ".join(f"{issue.agent}: {issue.message}" for issue in report.errors)
        return f"Report status {report.status}." + (f" {details}" if details else ""), None
    if report.ticker != TICKER or (question is not None and report.question != question):
        return "The report does not match the requested ticker or question.", None
    if (
        expected_commit_sha
        and report.metadata
        and report.metadata.commit_sha != expected_commit_sha
    ):
        return "The report commit does not match the selected image tag.", None
    accepted = (
        report.key_findings
        + report.material_risks
        + report.bullish_arguments
        + report.bearish_arguments
    )
    source_ids = {source.source_id for source in report.sources}
    for item in accepted:
        claim_ids = set(item.claim.source_ids)
        quote_ids = {quote.source_id for quote in item.claim.quotes}
        if not quote_ids <= claim_ids <= source_ids:
            return f"Accepted claim {item.claim.claim_id} has an unresolved citation.", None
    if report.status == "insufficient_evidence":
        return None, "Insufficient evidence."
    if not accepted:
        return "The completed report has no accepted claims.", None
    return None, None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runtime-arn", required=True, help="ARN from Terraform agent_runtime_arn."
    )
    parser.add_argument(
        "--output-dir", type=Path, help="Optional directory for the two JSON reports."
    )
    parser.add_argument(
        "--deployment", action="store_true", help="Report insufficient evidence separately."
    )
    parser.add_argument(
        "--expected-commit-sha", help="Verify the commit when the deployed report includes it."
    )
    parser.add_argument("--wait-for-image", help="Wait for this ECR URI on the DEFAULT endpoint.")
    args = parser.parse_args()
    if args.wait_for_image:
        control = boto3.client(
            "bedrock-agentcore-control",
            region_name="eu-central-1",
            config=Config(connect_timeout=5, read_timeout=10),
        )
        try:
            wait_for_image(control, args.runtime_arn, args.wait_for_image)
        except (BotoCoreError, ClientError, ValueError) as error:
            detail = str(error) if isinstance(error, ValueError) else type(error).__name__
            print(f"Endpoint readiness failed: {detail}", file=sys.stderr)
            return 1
    client = boto3.client(
        "bedrock-agentcore",
        region_name="eu-central-1",
        config=Config(read_timeout=180, retries={"mode": "standard", "total_max_attempts": 1}),
    )
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    technical_failed = False
    quality_failed = False
    for name, question in SCENARIOS.items():
        quality_issue = None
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
            issue, quality_issue = check_report(report, question, args.expected_commit_sha)
        if issue:
            technical_failed = True
            print(f"{name}: {issue}", file=sys.stderr)
        if quality_issue:
            quality_failed = True
        technical_result = "failed" if issue else "passed"
        quality_result = (
            "unavailable" if issue else "insufficient evidence" if quality_issue else "sufficient"
        )
        print(f"{name}: technical smoke {technical_result}, research evidence {quality_result}")
    return int(technical_failed or (quality_failed and not args.deployment))


if __name__ == "__main__":
    raise SystemExit(main())
