# Research workflows and pilot results

Use this guide for the investment workflow, standalone research commands, and the supervised run results. [Back to the project overview](../README.md) · [AWS sandbox setup](aws-setup.md)

## Investment analysis

Point `.env` at the existing SEC pilot resources and use an AWS identity with the [retrieval permissions](aws-setup.md#nvidia-sec-retrieval-pilot). The investment command defaults to the Nova Pro EU inference profile. An explicit `BEDROCK_MODEL_ID` in the environment or `.env` overrides it, so set it for this invocation if your smoke configuration uses Nova Micro.

```sh
BEDROCK_MODEL_ID=eu.amazon.nova-pro-v1:0 uv run --locked --env-file .env \
  agentops-analyze --ticker NVDA > nvda-report.json
```

The CLI accepts `--question` to focus the analysis on a question about the indexed filing. It writes progress to stderr and a structured report to stdout. A failed graph run returns a report with `status: failed` and exit code 1. A run with no accepted claims returns `status: insufficient_evidence`. Unresolved gaps can also appear in a completed report.

[Report and event schemas](../src/agentops_lab/models/workflow.py)

```mermaid
flowchart TD
    Start([START]) --> Planner
    Planner -. ready .-> Research
    Planner -. failure .-> Report
    Research -. evidence .-> Bull
    Research -. evidence .-> Bear
    Research -. empty or failed .-> Report
    Bull --> Judge
    Bear --> Judge
    Judge -. actionable gap within budget .-> FollowUp[Research follow-up]
    FollowUp -. new evidence .-> Judge
    FollowUp -. empty or failed .-> Report
    Judge -. review finished .-> Report
    Report --> End([END])
```

- **Planner** ranks research questions and supplies the exact queries used to embed and search in S3 Vectors.
- **Research** selects distinct filing excerpts across query ranks, preserves original SEC provenance, and produces findings and material risks. The standalone research command still uses its fixed pilot topics.
- **Bull and Bear** run in parallel on the same evidence and research findings. Bull develops the positive case when the excerpts support it. Bear challenges the assumptions a positive case would need and distinguishes documented risks from conditional scenarios.
- **Judge** receives both branches at the LangGraph join. It checks whether each claim's wording, numbers, time period, and direction follow from the cited evidence. The application separately checks source IDs and verbatim quotes. The Judge can mark a claim `risk_as_upside` when cited downside is presented as upside without affirmative evidence.
- **Follow-up** can run once. A request names the question, its materiality, and the specific evidence needed. For each gap, the Judge can list any subset of the claim IDs it received in that round, including an empty list. Each ID must be unique within the gap. The schema allows up to 18 IDs, accounting for three findings and three risks per research round plus three arguments from each side. Research searches distinct queries and excludes previously selected chunks. The second review reassesses the claims affected by pending gaps and evaluates new claims. Other claims retain their earlier decisions.

Defaults allow up to 13 model invocations in total, including Titan embeddings, two research rounds, six retrieval queries, eight distinct excerpts admitted to evidence, three candidate hits per query, and 1,600 output tokens per reasoning call. Use `agentops-analyze --help` to adjust these budgets. The report includes the actual queries, source references, call counts, available token counts, and observed latencies. The Judge is a fallible model reviewer. Quote checks establish that a passage exists. Semantic support and filing coverage still require human review.

`build_investment_graph()` accepts a reasoning callable and a filing store. Its typed state combines parallel agent outputs with reducers for append-only events, call metrics, and errors. The CLI reads progress from LangGraph's `custom` stream. The FastAPI adapter on AgentCore invokes the same graph and returns the finished report, including its events. The graph can be reused by other hosting adapters. [LangGraph streaming](https://docs.langchain.com/oss/python/langgraph/streaming)

The investment workflow asks for one JSON object per reasoning call. Pydantic validates it against the agent's schema. The report's `errors` and `agent_failed` events identify the agent and validation rule. Judge failures also identify the research round. For example, `follow_ups[0].affected_claim_ids: duplicate_claim_id` identifies a repeated ID in the first follow-up. The workflow rejects IDs outside the current Judge input before scheduling any follow-up. Diagnostics omit raw model output. A response that reaches the output token limit is reported separately. [Validator](../src/agentops_lab/bedrock.py) · [Workflow diagnostics](../src/agentops_lab/workflows/activity.py)

### AgentCore smoke tests

The deployed smoke tests ran in `eu-central-1`. AgentCore version 1 used ARM64 image `git-1f53bd7-r1` and version 2 used `git-074b004`. The local retest used the same AWS index and Nova Pro profile.

| Where | NVDA request | Report status | Time | Research rounds | SEC excerpts | Accepted claims |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| AgentCore version 1 | Default investment analysis | `completed` | 22.4 s | 2 | 8 | 14 |
| AgentCore version 1 | Export-control risks | `failed` | 14.2 s | 1 | 3 | 0 |
| Local CLI with updated validator | Same export-control question | `completed` | 27.1 s | 2 | 5 | 14 |
| AgentCore version 2 | Default investment analysis | `completed` | 27.8 s | 2 | 8 | 10 |
| AgentCore version 2 | Same export-control question | `failed` | 14.9 s | 1 | 3 | 0 |

All deployed calls returned HTTP 200. Both focused deployed runs failed Judge schema validation with `too_long`. Version 2 identified `follow_ups[0].affected_claim_ids` and `follow_ups[1].affected_claim_ids`, each limited to six IDs. The successful default reports' citation IDs matched their retrieved sources. Assessing whether each excerpt supports its claim requires reading the cited text. [Invoke the deployed runtime](aws-setup.md#invoke-the-deployed-runtime)

### Supervised investment run

On November 23, 2026, the Nova Pro EU profile ran the workflow against the existing Frankfurt SEC index. Planner queries admitted six excerpts across revenue growth, supply, customer concentration, and export controls. Bull and Bear started about 5 ms apart. Judge requested two follow-up queries in one additional round, which admitted two export-control excerpts. The report accepted 10 claims, including 65% annual revenue growth, 68% Data Center growth, and supply and export risks. All three Bear proposals and five other claims failed quote validation. The audited filing included customer concentration and H20 charge details the report missed. The audit led to tests for exact quote fragments with added sentence punctuation and for repeated evidence gaps.

The completed run took 34.7 seconds. Seven Nova Pro calls used 27,589 input and 4,806 output tokens, and six Titan calls used 67 input tokens. Estimated inference cost was $0.0492 at Frankfurt on-demand rates, excluding S3 charges. An earlier attempt stopped after Bear failed schema validation. The completed retry used single-object JSON output, validated by Pydantic. [Frankfurt Bedrock price list](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrock/current/eu-central-1/index.json)

## Local research

From the repository root, run the bundled NVDA demo after [configuring Bedrock](aws-setup.md#bedrock-connectivity).

```sh
uv run --locked --env-file .env agentops-research --ticker NVDA
```

The bundled excerpts are fictional and the output is marked `"synthetic": true`. To supply your own excerpts, use `--input path/to/request.json`. The JSON file contains `company`, `ticker`, and `excerpts`. Each excerpt needs a unique `source_id`, `title`, ISO `document_date`, and `text`. Set `url` when available and `synthetic` on the request when using fictional data. If you pass `--ticker`, it must match the input ticker. The command writes the validated brief as JSON to stdout.

The workflow runs `START → research → END`. The research node receives a typed request, passes the supplied text to the model, and validates a structured analysis. `build_research_brief()` then checks citations and assembles the final report from the request and analysis. Each finding, opportunity, and risk must cite at least one existing source ID. The application copies the cited source metadata from the request and preserves the given company and ticker. If there are no excerpts, the node returns an insufficient-evidence brief without model inference. Citation checks verify that each ID exists in the input. Whether the excerpt supports the wording of a claim still requires review. [LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)

The default output mode uses LangChain's tool-based structured output, which works with Nova Micro through Converse. Nova Micro does not support Bedrock's native JSON-schema output. For models without compatible tool calling, add `--output-mode json` to request a plain JSON object and validate it with Pydantic. Both modes use the configured model, make at most one inference call, and cap the output at 768 tokens. Invalid output fails the command. [Nova Micro capabilities](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-nova-micro.html) · [Nova tool choice](https://docs.aws.amazon.com/nova/latest/userguide/tool-choice.html)

## Research quality evaluation

The five cases in `examples/evaluation.synthetic.json` are fictional. Each records expected findings, risks, opportunities, and the source IDs that support them. Some cases also record facts that the agent could incorrectly report as missing, and gaps it should surface.

Run `uv run --locked pytest` for deterministic offline checks. To run the evaluation with Bedrock, use the same AWS configuration as the research CLI. The evaluator makes one model call per selected case and runs all five cases by default.

```sh
uv run --locked --env-file .env agentops-evaluate --case nvda-supplier-risk --case margin-guidance
```

The report shows which expected topics matched, the actual claims and citations, citation ID errors, and gaps or claims to review. Coverage uses case-specific phrase matching. A fact listed as missing is flagged when it matches a topic the fixture marks as disclosed. Numbers absent from cited text, unexpected topics, and unexpected sources also generate review flags. Paraphrases, qualifications, and misleading claims containing the expected words can evade these checks. Read claims against their cited excerpts to judge factual support. The command returns a nonzero exit status for agent failures or citation ID errors. Coverage misses and review flags are diagnostic.

In a three-case comparison using the same synthetic inputs and prompt, Nova Micro covered 4/4 expected findings, 1/3 risks, and 0/3 opportunities. Nova Pro covered 3/4 findings, 3/3 risks, and 2/3 opportunities. Both returned valid citation IDs. These results informed the choice of Nova Pro for supervised SEC research.

## Standalone SEC retrieval

Ingestion extracts narrative from Business, Risk Factors, and MD&A. It strips HTML layout, hidden XBRL, and tables. The source bucket holds complete extracted chunks and their provenance. The index holds embeddings, stable keys, and small filterable metadata fields. Reingesting an identical corpus upserts the same keys. A changed corpus at the same accession is rejected so it cannot mix with previously indexed chunks.

Both the standalone SEC command and the investment graph use the same filing store. The diagram shows how document ingestion and query-time retrieval use the two S3 stores.

```mermaid
flowchart LR
    Filing["SEC 10-K"] --> Chunks["Extracted chunks"]
    Chunks --> Source["S3: text and provenance"]
    Chunks --> EmbedChunks["Titan V2: embed chunks"]
    EmbedChunks --> Vectors["S3 Vectors: embeddings and chunk IDs"]
    Query["Research query"] --> EmbedQuery["Titan V2: embed query"]
    EmbedQuery -->|"Search filtered by ticker"| Vectors
    Vectors -->|"Matching IDs and source keys"| Read["Load matching chunks"]
    Source --> Read
    Read --> Evidence["Evidence for the reasoning model"]
```

The research command makes four fixed semantic queries filtered to NVDA, covering business growth, supply, customer concentration, and export risks. It checks the section and topic of the nearest hits and interleaves their per-query ranks. It passes at most six distinct chunks to LangGraph. Within one research request, it validates the index once and reads each source JSON object at most once. Lower cosine distance means a closer vector match. `SEC_MAX_DISTANCE` optionally adds a maximum distance, and rank and topical checks apply when it is unset. If retrieval supplies no usable evidence, the graph returns an insufficient-evidence brief. [S3 Vectors query ranking](https://docs.aws.amazon.com/AmazonS3/latest/API/API_S3VectorBuckets_QueryVectors.html)

The brief preserves the filing date, original SEC URL, accession number, section, and chunk number. The agent reports opportunities as inferences and drops any without a matching quote in a cited excerpt. Quote matching makes evidence easier to inspect. Verify that the passage supports the full claim before relying on the brief.

### Observed pilot results

The Frankfurt sandbox indexed **96 chunks** from the filing: 23 Business, 58 Risk Factors, and 15 MD&A. The S3 Vectors index and source corpus contained the same chunk IDs. The Python research command ran locally and called Bedrock for reasoning.

The original three-query smoke test matched two topics at the `0.70` cutoff. The combined supply and customer query ranked an off-topic result ahead of two relevant excerpts just above the cutoff. The revised flow returned topical evidence for all four queries with the cutoff unset. It passed six distinct excerpts to Nova Pro. `agentops-sec-smoke --show-text` displays the sections, distances, and excerpt text so a reviewer can repeat the retrieval check independently.

A subsequent live retrieval check confirmed six distinct excerpts from four vector queries, with one index validation and one S3 source read.

The supervised brief cited four chunks and reported customer concentration, supply constraints, and export controls separately. Review found that a networking-sales opportunity inferred upside from a passage about downside risk. A missing-information entry about the H20 charge also needed to specify the detail that was absent. These gaps matter when later agents consume the brief. Preserve the cited evidence and keep human review in the loop.

## NVIDIA 10-K benchmark

The [24-question rubric](../examples/evaluation.nvda-fy2026.json) covers direct disclosures,
financial figures, multiple evidence sources, risks, false premises, and unanswerable questions.
It pins the FY2026 filing and its existing 96-chunk narrative extraction by SHA-256. The
downloaded SEC HTML and the HTML used for the AWS index have different byte hashes. The
96 normalized chunks, including their text, IDs, and provenance, are identical. The rubric
records both HTML hashes and the common chunk hash. Answerable cases use evidence available
in the index. Absence annotations document which parts of the full filing, including its
tables and notes, were checked. The original `agentops-evaluate` command still runs the
separate synthetic research cases.

### Offline validation

```sh
uv run --locked agentops-benchmark
uv run --locked agentops-benchmark --case annual-revenue --workflow single-rag
uv run --locked agentops-benchmark --filing-html /path/to/nvda-20260125.htm
uv run --locked pytest -q
```

The first three commands do not initialize AWS clients. The third verifies the saved SEC HTML,
rebuilds the existing chunks in memory and checks the hash and every annotated quote. It does not
ingest or upload anything. With no selections, the CLI lists the full matrix of 72 runs. Repeat
`--case` or `--workflow` to narrow it down.

### Live benchmark

Run only with authorization for paid AWS calls. Use the existing SEC index and retrieval
permissions. The CLI checks the corpus and index before inference and filters every search by the
pinned filing accession. Choose a fresh output directory for each run.

```sh
uv run --locked --env-file .env agentops-benchmark --live \
  --case annual-revenue --case customer-legal-name \
  --workflow single-rag --workflow multi-one-round --workflow multi-feedback \
  --output-dir .cache/benchmark/run-01
```

All modes use the configured `BEDROCK_MODEL_ID` or the investment default Nova Pro profile,
with temperature zero, the same Titan embedding configuration, and 1,600 output tokens per
reasoning call. `single-rag` embeds the question, selects up to three hits, and calls the existing
Research prompt once when evidence is available. Both multi-agent modes use the existing graph
and its Judge. `multi-feedback` permits one additional research round when Judge identifies an
actionable gap and has budget. It can reserve initial passage slots for that round. Treat the
results as a comparison of complete configurations, including differences in retrieval budgets.
The benchmark uses local entry points and does not call the deployed runtime.

`benchmark.json` includes per-case outputs, retrieval traces, scoring inputs, observed usage and
failures. `benchmark.md` summarizes the comparison and shows planned and measured denominators.
An atomic `benchmark.checkpoint.json` records completed cases and grading calls. A run continues
after case-level errors and returns a nonzero exit code for technical or grading failures. A valid
research abstention is eligible for quality scoring. Missing or partial token metadata is identified
by its observed-call coverage, and tokens from reasoning, embeddings, and grading are separate.

### Scoring and manual audit

- Retrieval recall counts required evidence groups found. Equivalent passages within a group are
  alternatives. Candidate and selected recall use separate denominators per case. Unanswerable
  questions have no recall target, and the aggregate excludes incomplete retrieval traces.
- Citation validity checks the final claims' distinct source references and verbatim quotes against
  passages returned to that run. It does not establish whether the passage entails the claim.
- Closed-answer checks use rubric patterns for fields such as value, unit, direction and year. The
  checks are diagnostics. A narrow full-claim match can score a closed answer directly. Semantic
  accuracy, coverage of the required points, claim groundedness and abstention require an
  independent verdict when the code cannot establish them. A missing verdict is shown as `N/A`.
- Accuracy checks factual correctness and the required behavior. Completeness scores required
  points independently. Groundedness assesses each claim only against its own cited passages.
  Abstention scoring distinguishes withholding from omission. A response with no claims after
  retrieval is eligible for implicit abstention on a question with no answer in the filing.

Add `--grader-model <bedrock-model-id>` to an authorized `--live` command to request independent
LLM scoring. The grader gets the question, rubric, final claims and relevant passages. Workflow
names, Judge verdicts and Judge rationales are withheld. The grader makes up to one additional paid
call per completed or insufficient-evidence result and is tracked separately.

Give the reviewer only `review.json`. It samples one case per available question type with a
fixed seed and includes that case's successful variants. Each item has an opaque ID. Fill the
matching entries in `reviews` using `review_schema`; items left `null` remain pending. Save it as
`reviewed.json` and render the audit offline. Pass the exact `--dataset` used for the run if it
was overridden. The checkpoint can be used in place of the final JSON after an interruption.

```sh
uv run --locked agentops-benchmark \
  --report .cache/benchmark/run-01/benchmark.json \
  --human-review .cache/benchmark/run-01/reviewed.json \
  --output-dir .cache/benchmark/run-01-reviewed
```

The audit shows LLM–human agreement on accuracy, behavior, completeness and grounding, along
with disagreements. Human labels remain available separately and fill in scores where an LLM
verdict is unavailable. Missing pairs and unsuccessful or unreviewed cases remain visible when
comparing variants.

For the December 8 live run, see the [P1.1 benchmark review](p1.1-benchmark-review.md) for
failure categories, the matched comparison, and the blinded human review procedure.
