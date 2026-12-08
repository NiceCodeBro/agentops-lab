# AgentOps Lab

AgentOps Lab is a portfolio project for evidence-based investment research on AWS. Five LangGraph agents search SEC filings, develop bullish and bearish arguments, and produce a cited report with the Judge’s decisions and open questions.

## Quick start

Install Python 3.12+ and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```sh
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest
```

The tests use stubbed AWS APIs and run offline. The `Python CI` check runs lint, formatting, and tests on pull requests targeting `main` and pushes to `main`. On the same events, `Terraform CI` checks formatting and validates both the bootstrap and dev configurations when Terraform files, the CI workflow, or the shared Terraform installer change. See the results in the repository's [Actions tab](https://github.com/NiceCodeBro/agentops-lab/actions).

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
BEDROCK_MODEL_ID=eu.amazon.nova-pro-v1:0 uv run --locked --env-file .env \
  uvicorn agentops_lab.server:app --host 127.0.0.1 --port 8080
```

```sh
curl -sS http://127.0.0.1:8080/ping
curl -sS --max-time 180 http://127.0.0.1:8080/invocations \
  -H 'Content-Type: application/json' \
  -d '{"ticker":"NVDA","question":"What export-control risks does NVIDIA disclose?"}'
```

At startup the server validates the required configuration and builds the AWS clients and graph once per worker. A configuration error stops startup. Once ready, `GET /ping` reports `Healthy` or `HealthyBusy` without making AWS calls.

`POST /invocations` starts a fresh analysis using the pilot's default research limits. The question is optional. When the workflow produces a report, the response is HTTP 200. Check the report's `status` for `completed`, `insufficient_evidence`, or `failed`. Failed reports include partial results and execution events. An unexpected execution error that prevents report generation returns HTTP 500.

Build the ARM64 image with `docker build --platform linux/arm64 -t agentops-lab:local .`. The image serves port 8080. To deploy dev, manually publish a tested image to ECR, then run **Deploy Dev** with its tag and approve the Terraform plan. [AgentCore release and rollback](docs/aws-setup.md#agentcore-dev-release)

## How it works

```mermaid
flowchart LR
    CLI["Local CLI"] --> Planner
    HTTP["FastAPI on AgentCore"] --> Planner
    Planner --> Research
    Research --> Bull
    Research --> Bear
    Bull --> Judge
    Bear --> Judge
    Judge --> Report["Cited JSON report"]
    Judge -. "Evidence gap" .-> FollowUp["Follow-up research"]
    FollowUp -. "New evidence" .-> Judge
```

Planner turns research questions into S3 Vectors queries. Research retrieves filing excerpts and preserves their SEC provenance. Bull and Bear run in parallel on the same evidence. Judge checks whether that evidence supports each argument and can request one targeted follow-up.

LangGraph coordinates the workflow. LangChain calls Nova Pro through Bedrock Converse, and Pydantic validates agent replies and reports. Titan Text Embeddings V2 encodes the queries, S3 Vectors finds matching chunks, and S3 holds the original extracted text. The CLI and the FastAPI adapter run the same graph.

## Supervised pilot

The pilot covers NVIDIA's FY2026 Form 10-K, with **96 indexed excerpts**. In the AgentCore version 2 smoke test in `eu-central-1`, the default NVDA analysis completed in **27.8 seconds** using eight excerpts across two research rounds. The focused export-control test reproduced a Judge validation error and identified the fields that exceeded their limits. [AgentCore smoke tests](docs/research.md#agentcore-smoke-tests) · [Invoke the deployed runtime](docs/aws-setup.md#invoke-the-deployed-runtime)

## Documentation

- [AWS sandbox setup](docs/aws-setup.md) covers SSO, Bedrock smoke tests, SEC ingestion, and Terraform.
- [Research workflows](docs/research.md) covers the detailed graph, report schema and limits, standalone CLI, and synthetic evaluation.
- [Application source](src/agentops_lab/) contains agent logic, workflow graphs, retrieval, and CLI entry points.
