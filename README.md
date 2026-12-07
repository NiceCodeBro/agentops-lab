# AgentOps Lab

AgentOps Lab is a portfolio project for evidence-based investment research on AWS. Five LangGraph agents search SEC filings, develop bullish and bearish arguments, and produce a cited report with the Judge’s decisions and open questions.

## Quick start

Install Python 3.12+ and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```sh
uv sync --locked
uv run --locked pytest
```

The tests use stubbed AWS APIs and run offline.

### Run the NVDA analysis

Use `.env.example` to configure `.env` with your AWS Region and SEC index settings. If you use SSO, set `AWS_PROFILE` and sign in first. [AWS setup and ingestion](docs/aws-setup.md)

```sh
BEDROCK_MODEL_ID=eu.amazon.nova-pro-v1:0 uv run --locked --env-file .env \
  agentops-analyze --ticker NVDA > nvda-report.json
```

Agent progress streams to stderr. The JSON report records the filing citations, Judge decisions, unresolved gaps, and model usage.

### Run the HTTP adapter locally

The HTTP adapter runs the same investment workflow through the [AgentCore Runtime HTTP contract](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-http-protocol-contract.html). With the same `.env` and AWS access as the CLI, start the server on localhost:

```sh
uv run --locked --env-file .env uvicorn agentops_lab.server:app --host 127.0.0.1 --port 8080
```

```sh
curl -sS http://127.0.0.1:8080/ping
curl -sS --max-time 180 http://127.0.0.1:8080/invocations \
  -H 'Content-Type: application/json' \
  -d '{"ticker":"NVDA","question":"What export-control risks does NVIDIA disclose?"}'
```

At startup the server validates the required configuration and builds the AWS clients and graph once per worker. A configuration error stops startup. Once ready, `GET /ping` reports `Healthy` or `HealthyBusy` without making AWS calls.

`POST /invocations` starts a fresh analysis using the pilot's default research limits. The question is optional. When the workflow produces a report, the response is HTTP 200. Check the report's `status` for `completed`, `insufficient_evidence`, or `failed`. Failed reports include partial results and execution events. An unexpected execution error that prevents report generation returns HTTP 500.

Build the ARM64 image with `docker build --platform linux/arm64 -t agentops-lab:local .`. The image serves port 8080. A future AgentCore deployment supplies AWS access through its execution role and the SEC index identifiers through environment variables. The local adapter is intended for loopback use.

## How it works

```mermaid
flowchart LR
    Planner --> Research
    Research --> Bull
    Research --> Bear
    Bull --> Judge
    Bear --> Judge
    Judge --> Report
    Judge -. "At most one follow-up" .-> Research
```

Planner turns research questions into S3 Vectors queries. Research retrieves filing excerpts and preserves their SEC provenance. Bull and Bear run in parallel on the same evidence. Judge checks whether that evidence supports each argument and can request one targeted follow-up.

LangGraph coordinates the workflow, Amazon Bedrock runs Nova Pro and Titan embeddings, and Pydantic validates the report and execution events. Terraform manages the AWS sandbox. The CLI and the local AgentCore-compatible HTTP adapter call the same workflow.

## Supervised pilot

The NVIDIA FY2026 Form 10-K yielded **96 indexed excerpts**. A supervised run used **eight excerpts in two research rounds** and completed in **34.7 seconds**. Estimated Bedrock inference cost was **$0.049**. The citation audit found material details the report missed. [Pilot results and limitations](docs/research.md#supervised-investment-run)

## Documentation

- [AWS sandbox setup](docs/aws-setup.md) covers SSO, Bedrock smoke tests, SEC ingestion, and Terraform.
- [Research workflows](docs/research.md) covers the detailed graph, report schema and limits, standalone CLI, and synthetic evaluation.
- [Application source](src/agentops_lab/) contains agent logic, workflow graphs, retrieval, and CLI entry points.
