"""Run and score research workflows against a pinned SEC filing."""

import re
from collections import Counter
from collections.abc import Callable, Sequence
from time import perf_counter
from typing import Literal, Self

from pydantic import Field, model_validator

from agentops_lab.agents.judge import match_quote
from agentops_lab.agents.research import investment_research_messages
from agentops_lab.analysis import build_request
from agentops_lab.models.research import DocumentExcerpt, NonEmptyText
from agentops_lab.models.workflow import (
    Claim,
    InvestmentReport,
    InvestmentRequest,
    ModelCall,
    Reasoner,
    ResearchFindings,
    ResearchTask,
    RetrievalTrace,
    WorkflowLimits,
    WorkflowModel,
)
from agentops_lab.retrieval.filing_store import EMBEDDING_MODEL_ID, FilingStore
from agentops_lab.retrieval.sec import FilingCorpus
from agentops_lab.workflows.activity import elapsed_ms
from agentops_lab.workflows.investment_analysis import build_investment_graph

type Variant = Literal["single-rag", "multi-one-round", "multi-feedback"]
type Category = Literal[
    "direct", "financial", "multi_evidence", "risk", "false_premise", "unanswerable"
]
type Behavior = Literal["answer", "correct_premise", "abstain"]
VARIANTS: tuple[Variant, ...] = ("single-rag", "multi-one-round", "multi-feedback")
CATEGORIES: tuple[Category, ...] = (
    "direct",
    "financial",
    "multi_evidence",
    "risk",
    "false_premise",
    "unanswerable",
)
RUBRIC_VERSION = "1"


class FilingVersion(WorkflowModel):
    ticker: Literal["NVDA"]
    accession: str = Field(pattern=r"^\d{10}-\d{2}-\d{6}$")
    filed: str
    period_end: str
    url: str
    html_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    indexed_html_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    corpus_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")

    @property
    def key(self) -> str:
        return f"sec/{self.ticker}/{self.accession}.json"


class ExcerptReference(WorkflowModel):
    source_id: NonEmptyText
    section: NonEmptyText
    quote: NonEmptyText


class AnswerPoint(WorkflowModel):
    expected: NonEmptyText
    evidence: list[NonEmptyText] = Field(min_length=1)
    checks: list[NonEmptyText] = Field(default_factory=list)


class Question(WorkflowModel):
    id: NonEmptyText
    category: Category
    behavior: Behavior
    question: NonEmptyText = Field(max_length=400)
    reference: NonEmptyText
    critical_errors: list[NonEmptyText] = Field(min_length=1)
    points: dict[str, AnswerPoint]
    exact_answers: list[NonEmptyText] = Field(default_factory=list)
    context: list[NonEmptyText] = Field(default_factory=list)
    absence_review: NonEmptyText | None = None


class Dataset(WorkflowModel):
    version: NonEmptyText
    filing: FilingVersion
    evidence: dict[str, list[ExcerptReference]]
    cases: list[Question] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_rubric(self) -> Self:
        if len({case.id for case in self.cases}) != len(self.cases):
            raise ValueError("Dataset contains duplicate question IDs.")
        prefix = f"nvda-{self.filing.accession}-"
        for group, refs in self.evidence.items():
            ids = {ref.source_id for ref in refs}
            if not ids or len(ids) != len(refs) or not all(id.startswith(prefix) for id in ids):
                raise ValueError(
                    f"Invalid or duplicate filing references in evidence group {group}."
                )
        for case in self.cases:
            expected = {"unanswerable": "abstain", "false_premise": "correct_premise"}
            if case.behavior != expected.get(case.category, "answer"):
                raise ValueError(f"Question {case.id} has an invalid expected behavior.")
            if case.behavior == "abstain":
                if case.points or not case.context or not case.absence_review:
                    raise ValueError(f"Question {case.id} needs context and a full-filing audit.")
            elif not case.points or case.absence_review:
                raise ValueError(f"Question {case.id} needs at least one expected answer point.")
            if case.exact_answers and (len(case.points) != 1 or case.behavior != "answer"):
                raise ValueError(f"Exact answers require one direct answer point in {case.id}.")
            keys = {
                *case.context,
                *(key for point in case.points.values() for key in point.evidence),
            }
            if keys - self.evidence.keys():
                raise ValueError(f"Question {case.id} references unknown evidence groups.")
            for point in case.points.values():
                for pattern in point.checks:
                    re.compile(pattern)
        return self


def verify_corpus(dataset: Dataset, corpus: FilingCorpus) -> dict[str, DocumentExcerpt]:
    """Check the pinned extraction and every reference, independent of retrieval."""
    html_hashes = {dataset.filing.html_sha256, dataset.filing.indexed_html_sha256}
    if (
        corpus.chunks_sha256() != dataset.filing.corpus_sha256
        or corpus.html_sha256 not in html_hashes
    ):
        raise ValueError("The filing corpus or HTML does not match the dataset SHA-256.")
    chunks = {excerpt.source_id: excerpt for excerpt in corpus.chunks}
    if len(chunks) != len(corpus.chunks) or any(
        not excerpt.filing
        or excerpt.filing.accession_number != dataset.filing.accession
        or excerpt.filing.ticker != dataset.filing.ticker
        or excerpt.document_date.isoformat() != dataset.filing.filed
        or str(excerpt.url) != dataset.filing.url
        for excerpt in corpus.chunks
    ):
        raise ValueError("Corpus has duplicate sources or does not match the filing identity.")
    for refs in dataset.evidence.values():
        for ref in refs:
            excerpt = chunks.get(ref.source_id)
            if (
                excerpt is None
                or excerpt.filing is None
                or ref.section != excerpt.filing.section
                or ref.quote not in " ".join(excerpt.text.split())
            ):
                raise ValueError(
                    f"Reference from {ref.source_id} does not match its filing excerpt."
                )
    return chunks


class Budget(WorkflowModel):
    max_research_rounds: int
    max_model_calls: int
    max_reasoning_calls: int
    max_queries: int
    max_chunks: int
    top_k: int
    max_output_tokens: int

    @property
    def total_output_tokens(self) -> int:
        return self.max_reasoning_calls * self.max_output_tokens


def budget_for(variant: Variant) -> Budget:
    common = WorkflowLimits()
    if variant == "single-rag":
        return Budget(
            max_research_rounds=1,
            max_model_calls=2,
            max_reasoning_calls=1,
            max_queries=1,
            max_chunks=3,
            top_k=common.top_k,
            max_output_tokens=common.max_output_tokens,
        )
    if variant == "multi-one-round":
        return Budget(
            max_reasoning_calls=5,
            **common.model_copy(
                update={
                    "max_research_rounds": 1,
                    "max_model_calls": 9,
                    "max_queries": 4,
                }
            ).model_dump(),
        )
    return Budget(max_reasoning_calls=7, **common.model_dump())


class RunOutput(WorkflowModel):
    status: Literal["completed", "insufficient_evidence", "failed"]
    claims: list[Claim] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    retrieval: list[RetrievalTrace] = Field(default_factory=list)
    model_calls: list[ModelCall] = Field(default_factory=list)
    research_rounds: int = 0
    errors: list[str] = Field(default_factory=list)
    failure_stage: str | None = None
    trace_complete: bool = True


def run_single(
    request: InvestmentRequest,
    store: FilingStore,
    reasoner: Reasoner,
    budget: Budget,
) -> RunOutput:
    output = RunOutput(status="insufficient_evidence", research_rounds=1)

    def observe(duration: int, tokens: int | None, succeeded: bool) -> None:
        output.model_calls.append(
            ModelCall(
                agent="research",
                service="embedding",
                elapsed_ms=duration,
                input_tokens=tokens,
                output_tokens=0,
                succeeded=succeeded,
            )
        )

    try:
        (hits,) = store.search_filings_batch(
            [request.question],
            request.ticker,
            budget.top_k,
            on_embedding=observe,
        )
    except Exception as error:
        output.status = "failed"
        output.failure_stage = "retrieval"
        output.errors = [type(error).__name__]
        return output
    candidates = [hit.excerpt for hit in hits]
    evidence = list({excerpt.source_id: excerpt for excerpt in candidates}.values())[
        : budget.max_chunks
    ]
    output.retrieval.append(
        RetrievalTrace(
            research_round=1,
            query=request.question,
            candidate_source_ids=[excerpt.source_id for excerpt in candidates],
            selected_source_ids=[excerpt.source_id for excerpt in evidence],
        )
    )
    if not evidence:
        return output
    task = ResearchTask(question=request.question, query=request.question, reason="User question.")
    messages = investment_research_messages(request=request, assignments=[task], evidence=evidence)
    started = perf_counter()
    reply = None
    findings = None
    try:
        reply = reasoner(ResearchFindings, messages)
        if reply.stop_reason == "max_tokens":
            output.errors = ["Output token limit reached."]
        elif reply.validation_issues:
            output.errors = list(reply.validation_issues)
        else:
            findings = ResearchFindings.model_validate(reply.output)
    except Exception as error:
        output.errors = [type(error).__name__]
    output.model_calls.append(
        ModelCall(
            agent="research",
            service="reasoning",
            elapsed_ms=elapsed_ms(started),
            input_tokens=reply.input_tokens if reply else None,
            output_tokens=reply.output_tokens if reply else None,
            succeeded=findings is not None,
        )
    )
    if findings is None:
        output.status = "failed"
        output.failure_stage = "research"
    else:
        output.claims = [*findings.findings, *findings.risks]
        if output.claims:
            output.status = "completed"
    return output


def normalize_report(report: InvestmentReport) -> RunOutput:
    return RunOutput(
        status=report.status,
        claims=[
            Claim.model_validate(item.claim.model_dump(include=set(Claim.model_fields)))
            for item in [
                *report.key_findings,
                *report.material_risks,
                *report.bullish_arguments,
                *report.bearish_arguments,
            ]
        ],
        open_questions=[gap.question for gap in report.evidence_gaps if gap.status != "resolved"],
        retrieval=report.retrieval,
        model_calls=report.model_calls,
        research_rounds=report.research_rounds,
        errors=[f"{issue.agent}: {issue.message}" for issue in report.errors],
        failure_stage=report.errors[0].agent if report.errors else None,
    )


class Ratio(WorkflowModel):
    numerator: int
    denominator: int
    reason: str | None = None

    @property
    def value(self) -> float | None:
        return self.numerator / self.denominator if self.denominator else None


class TokenCount(WorkflowModel):
    tokens: int | None
    observed_calls: int
    total_calls: int


class Usage(WorkflowModel):
    calls: int | None
    succeeded: int | None
    input: TokenCount
    output: TokenCount


def usage(calls: Sequence[ModelCall], *, complete: bool = True) -> Usage:
    def tokens(values: list[int | None]) -> TokenCount:
        known = [value for value in values if value is not None]
        return TokenCount(
            tokens=sum(known) if known or (complete and not values) else None,
            observed_calls=len(known),
            total_calls=len(values),
        )

    return Usage(
        calls=len(calls) if complete else None,
        succeeded=sum(call.succeeded for call in calls) if complete else None,
        input=tokens([call.input_tokens for call in calls]),
        output=tokens([call.output_tokens for call in calls]),
    )


class Measurements(WorkflowModel):
    recall_candidates: Ratio
    recall_selected: Ratio
    citation_validity: Ratio
    uncited_claims: int | None
    explicit_checks: dict[str, bool]
    exact_answer_match: bool | None = None
    reasoning: Usage
    embedding: Usage


def measure(
    dataset: Dataset,
    case: Question,
    output: RunOutput,
    corpus: dict[str, DocumentExcerpt],
) -> Measurements:
    candidates = {id for trace in output.retrieval for id in trace.candidate_source_ids}
    selected = {id for trace in output.retrieval for id in trace.selected_source_ids}
    groups = {key for point in case.points.values() for key in point.evidence}

    def recall(source_ids: set[str]) -> Ratio:
        if not output.trace_complete or (output.status == "failed" and not output.retrieval):
            return Ratio(numerator=0, denominator=0, reason="No retrieval trace after failure.")
        if not groups:
            return Ratio(numerator=0, denominator=0, reason="No gold evidence required.")
        retrieved = sum(
            any(ref.source_id in source_ids for ref in dataset.evidence[group]) for group in groups
        )
        incomplete = any("SEC evidence retrieval failed" in error for error in output.errors)
        return Ratio(
            numerator=retrieved,
            denominator=len(groups),
            reason="Partial retrieval trace before failure." if incomplete else None,
        )

    sources = {id: corpus[id] for id in selected if id in corpus}
    citations = 0
    valid = 0
    uncited = 0
    checks: dict[str, bool] = {}
    exact_answer_match = None
    if output.status != "failed":
        for claim in output.claims:
            ids = set(claim.source_ids) | {quote.source_id for quote in claim.quotes}
            citations += len(ids)
            uncited += int(not ids)
            for id in ids:
                quotes = [quote for quote in claim.quotes if quote.source_id == id]
                valid += int(
                    id in claim.source_ids
                    and id in sources
                    and bool(quotes)
                    and all(match_quote(quote, sources) for quote in quotes)
                )
        for key, point in case.points.items():
            if point.checks:
                checks[key] = any(
                    all(re.search(pattern, claim.text, re.IGNORECASE) for pattern in point.checks)
                    for claim in output.claims
                )
        if case.exact_answers and len(output.claims) == 1:
            text = " ".join(output.claims[0].text.casefold().split()).rstrip(".")
            exact_answer_match = text in case.exact_answers
    return Measurements(
        recall_candidates=recall(candidates),
        recall_selected=recall(selected),
        citation_validity=Ratio(
            numerator=valid,
            denominator=citations,
            reason=(
                None
                if citations
                else "Execution failed."
                if output.status == "failed"
                else "No citations."
            ),
        ),
        uncited_claims=None if output.status == "failed" else uncited,
        explicit_checks=checks,
        exact_answer_match=exact_answer_match,
        reasoning=usage(
            [call for call in output.model_calls if call.service == "reasoning"],
            complete=output.trace_complete,
        ),
        embedding=usage(
            [call for call in output.model_calls if call.service == "embedding"],
            complete=output.trace_complete,
        ),
    )


class Execution(WorkflowModel):
    case_id: str
    workflow: Variant
    elapsed_ms: int
    output: RunOutput
    measurements: Measurements


class RunSettings(WorkflowModel):
    model_id: str
    region: str
    temperature: Literal[0] = 0
    embedding_model: str = EMBEDDING_MODEL_ID
    embedding_dimensions: int
    max_distance: float | None
    index_name: str


def run_benchmark(
    dataset: Dataset,
    questions: Sequence[Question],
    variants: Sequence[Variant],
    store: FilingStore,
    reasoner: Reasoner,
    corpus: dict[str, DocumentExcerpt],
    *,
    record: Callable[[Execution], None],
) -> None:
    runners = {}
    for variant in variants:
        budget = budget_for(variant)
        if variant != "single-rag":
            limits = WorkflowLimits.model_validate(
                budget.model_dump(exclude={"max_reasoning_calls"})
            )
            runners[variant] = build_investment_graph(reasoner, store, limits=limits)
    for case in questions:
        request = build_request(dataset.filing.ticker, case.question)
        for variant in variants:
            started = perf_counter()
            try:
                if variant == "single-rag":
                    output = run_single(request, store, reasoner, budget_for(variant))
                else:
                    report = runners[variant].invoke({"request": request})["final_report"]
                    output = normalize_report(report)
            except Exception as error:
                output = RunOutput(
                    status="failed",
                    failure_stage="workflow",
                    trace_complete=False,
                    errors=[type(error).__name__],
                )
            record(
                Execution(
                    case_id=case.id,
                    workflow=variant,
                    elapsed_ms=elapsed_ms(started),
                    output=output,
                    measurements=measure(dataset, case, output, corpus),
                )
            )


def category_counts(dataset: Dataset) -> dict[str, int]:
    return dict(Counter(case.category for case in dataset.cases))
