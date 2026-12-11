import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agentops_lab.cli.benchmark import main
from agentops_lab.evaluation.benchmark import (
    VARIANTS,
    Dataset,
    RunOutput,
    category_counts,
    measure,
    run_benchmark,
    verify_corpus,
)
from agentops_lab.evaluation.benchmark_review import Verdict, grade
from agentops_lab.models.workflow import (
    Arguments,
    Claim,
    JudgeReview,
    ModelCall,
    ReasoningReply,
    ResearchFindings,
    ResearchPlan,
    RetrievalTrace,
)
from agentops_lab.retrieval.filing_store import FilingHit
from agentops_lab.retrieval.sec import PILOT_FILING, FilingCorpus, create_chunks

DATASET_PATH = Path("examples/evaluation.nvda-fy2026.json")
REVENUE = "Revenue for fiscal year 2026 was $215.9 billion, up 65% from a year ago."
EXTRA = "The new evidence confirms the full fiscal year reporting period."


@pytest.fixture
def dataset():
    return Dataset.model_validate_json(DATASET_PATH.read_bytes())


@pytest.fixture
def pilot(dataset):
    growth, extra = create_chunks(PILOT_FILING, {"1": [], "1A": [], "7": [REVENUE] * 150})[:2]
    growth = growth.model_copy(
        update={"text": REVENUE, "source_id": f"nvda-{dataset.filing.accession}-7-004"}
    )
    extra = extra.model_copy(update={"text": EXTRA})
    corpus = FilingCorpus(html_sha256="a" * 64, chunks=[growth, extra])
    data = dataset.model_dump()
    data["cases"] = [next(case for case in data["cases"] if case["id"] == "annual-revenue")]
    data["evidence"] = {"7-004:revenue": data["evidence"]["7-004:revenue"]}
    data["filing"]["html_sha256"] = corpus.html_sha256
    data["filing"]["corpus_sha256"] = corpus.chunks_sha256()
    return Dataset.model_validate(data), corpus


def sample_claim(text, id, quote=None):
    return {
        "text": text,
        "classification": "fact",
        "source_ids": [id],
        "quotes": [{"source_id": id, "excerpt": quote or text}],
    }


def stub_store(corpus):
    growth, extra = corpus.chunks
    store = Mock()
    store.read_corpus.return_value = corpus
    store.settings = SimpleNamespace(dimensions=256, max_distance=None, index_name="offline")

    def search(queries, ticker, top_k, *, on_embedding):
        assert (ticker, top_k) == ("NVDA", 3)
        hits = []
        for query in queries:
            on_embedding(1, 4, True)
            hits.append([FilingHit(extra if query == "second search" else growth, 0.5)])
        return hits

    store.search_filings_batch.side_effect = search
    return store


def stub_reasoner(corpus, *, fail_judge=False):
    def reason(schema, messages):
        payload = json.loads(messages[-1].text)
        if schema is ResearchPlan:
            output = {
                "tasks": [{"question": "How much?", "query": "first search", "reason": "total"}]
            }
        elif schema is ResearchFindings:
            source = corpus.chunks[int(payload["evidence"][0]["text"] == EXTRA)]
            output = {"findings": [sample_claim(source.text, source.source_id)], "risks": []}
        elif schema is Arguments:
            output = {"arguments": []}
        elif schema is JudgeReview:
            if fail_judge:
                return ReasoningReply(
                    output=None, validation_issues=("affected_claim_ids: too_long",)
                )
            output = {
                "reviews": [
                    {"claim_id": claim["claim_id"], "support": "supported", "reason": "Fixture"}
                    for claim in payload["claims"]
                ],
                "follow_ups": []
                if payload["prior_gaps"]
                else [
                    {
                        "question": "What period?",
                        "query": "second search",
                        "reason": "Coverage",
                        "evidence_needed": "Period",
                        "affected_claim_ids": [],
                    }
                ],
            }
        else:
            raise AssertionError(schema)
        return ReasoningReply(output=output, input_tokens=100, output_tokens=20)

    return reason


def test_dataset_has_four_cases_per_type_and_true_multi_source_questions(dataset):
    assert len(dataset.cases) == 24
    assert set(category_counts(dataset).values()) == {4}
    for case in dataset.cases:
        if case.category == "multi_evidence":
            alternatives = [
                {ref.source_id for ref in dataset.evidence[key]}
                for point in case.points.values()
                for key in point.evidence
            ]
            assert not set.intersection(*alternatives)


def test_pinned_corpus_requires_hash_and_verbatim_quotes(pilot):
    dataset, corpus = pilot
    assert set(verify_corpus(dataset, corpus)) == {chunk.source_id for chunk in corpus.chunks}
    with pytest.raises(ValueError, match="SHA-256"):
        verify_corpus(dataset, corpus.model_copy(update={"html_sha256": "b" * 64}))
    dataset.filing.indexed_html_sha256 = "b" * 64
    indexed_corpus = corpus.model_copy(update={"html_sha256": "b" * 64})
    assert verify_corpus(dataset, indexed_corpus) == verify_corpus(dataset, corpus)
    different = corpus.chunks[0].model_copy(update={"text": "Different extracted text."})
    with pytest.raises(ValueError, match="SHA-256"):
        verify_corpus(dataset, indexed_corpus.model_copy(update={"chunks": [different]}))
    dataset.evidence["7-004:revenue"][0].quote = "This passage does not exist."
    with pytest.raises(ValueError, match="does not match its filing excerpt"):
        verify_corpus(dataset, corpus)


def test_same_questions_run_through_all_three_workflows(pilot):
    dataset, corpus = pilot
    results = []
    store = stub_store(corpus)
    run_benchmark(
        dataset,
        dataset.cases,
        VARIANTS,
        store,
        stub_reasoner(corpus),
        verify_corpus(dataset, corpus),
        record=results.append,
    )
    assert [item.workflow for item in results] == list(VARIANTS)
    assert [item.output.research_rounds for item in results] == [1, 1, 2]
    assert [item.measurements.reasoning.calls for item in results] == [1, 5, 7]
    assert [item.measurements.embedding.calls for item in results] == [1, 1, 2]
    assert [item.measurements.citation_validity.value for item in results] == [1, 1, 1]
    assert results[0].output.retrieval[0].query == dataset.cases[0].question
    assert results[0].measurements.explicit_checks == {"p1": True, "p2": True}
    assert all(item.measurements.recall_selected.value == 1 for item in results)


def test_alternative_evidence_recall_and_candidate_selected_denominators(dataset):
    case = next(case for case in dataset.cases if case.id == "h20-charge-and-sales")
    h20 = next(
        ref.source_id for ref in dataset.evidence["1-017:h20"] if ref.source_id.endswith("7-002")
    )
    risk = dataset.evidence["1a-046:export"][0].source_id
    output = RunOutput(
        status="completed",
        retrieval=[
            RetrievalTrace(
                research_round=1,
                query="search",
                candidate_source_ids=[h20, risk, h20],
                selected_source_ids=[h20],
            )
        ],
    )
    result = measure(dataset, case, output, {})
    assert result.recall_candidates.value == 1
    assert result.recall_selected.numerator == 2
    assert result.recall_selected.denominator == 3


@pytest.mark.parametrize("wrong", ["$215.9 million", "EUR 215.9 billion", "FY2025"])
def test_closed_checks_reject_wrong_unit_currency_or_year(pilot, wrong):
    dataset, corpus = pilot
    source = corpus.chunks[0].source_id
    amount, year = ("$215.9 billion", wrong) if wrong.startswith("FY") else (wrong, "FY2026")
    output = RunOutput(
        status="completed",
        claims=[
            Claim.model_validate(sample_claim(f"Revenue for {year} was {amount}.", source, REVENUE))
        ],
        retrieval=[
            RetrievalTrace(
                research_round=1,
                query="revenue",
                candidate_source_ids=[source],
                selected_source_ids=[source],
            )
        ],
        model_calls=[
            ModelCall(
                agent="research",
                service="reasoning",
                elapsed_ms=5,
                succeeded=True,
                input_tokens=None,
                output_tokens=8,
            )
        ],
    )
    result = measure(dataset, dataset.cases[0], output, verify_corpus(dataset, corpus))
    # Citation identity and quote validity do not imply that a claim is correct.
    assert result.citation_validity.value == 1
    assert not result.explicit_checks["p1"]
    assert result.reasoning.input.tokens is None
    assert result.reasoning.input.observed_calls == 0


def test_cli_rejects_paid_grader_without_live_and_dry_run_has_no_clients(monkeypatch, capsys):
    monkeypatch.setattr(
        "agentops_lab.cli.benchmark.load_filing_store", Mock(side_effect=AssertionError)
    )
    monkeypatch.setattr(
        "agentops_lab.cli.benchmark.load_bedrock_model", Mock(side_effect=AssertionError)
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["agentops-benchmark", "--case", "customer-legal-name", "--workflow", "single-rag"],
    )
    assert main() == 0
    assert "1 planned pairs" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["agentops-benchmark", "--grader-model", "test-model"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2


def test_cli_reports_failures_and_imports_blind_human_review(pilot, tmp_path, monkeypatch):
    dataset, corpus = pilot
    fixture = tmp_path / "dataset.json"
    fixture.write_text(dataset.model_dump_json())
    monkeypatch.setattr(
        "agentops_lab.cli.benchmark.load_filing_store", lambda **kwargs: stub_store(corpus)
    )
    monkeypatch.setattr(
        "agentops_lab.cli.benchmark.load_bedrock_model",
        lambda **kwargs: SimpleNamespace(
            model_id=kwargs.get("model_id", "test-reasoner"), region_name="test-region"
        ),
    )

    def grader(schema, messages):
        assert schema is Verdict
        packet = json.loads(messages[-1].text)
        assert {"workflow", "judge_assessment", "case_id", "status"}.isdisjoint(packet)
        return ReasoningReply(
            output={
                "behavior": "answer",
                "answer_correct": False,
                "covered_points": dict.fromkeys(packet["expected_points"], False),
                "grounding": dict.fromkeys(packet["claims"], "partial"),
                "rationale": "Fixture review.",
            },
            input_tokens=10,
            output_tokens=4,
        )

    monkeypatch.setattr(
        "agentops_lab.cli.benchmark.build_agent_reasoner",
        lambda model: (
            grader if model.model_id == "test-grader" else stub_reasoner(corpus, fail_judge=True)
        ),
    )
    output = tmp_path / "first"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "agentops-benchmark",
            "--dataset",
            str(fixture),
            "--live",
            "--grader-model",
            "test-grader",
            "--output-dir",
            str(output),
        ],
    )
    assert main() == 1
    data = json.loads((output / "benchmark.json").read_bytes())
    assert [item["output"]["status"] for item in data["run"]["executions"]] == [
        "completed",
        "failed",
        "failed",
    ]
    assert data["grader_usage"]["calls"] == 1
    assert data["summary"][0]["claim_groundedness"]["mean"] == 0
    markdown = (output / "benchmark.md").read_text()
    assert "affected_claim_ids: too_long" in markdown
    assert "| single-rag | all | 1/1 | 0 |" in markdown

    review = json.loads((output / "review.json").read_bytes())
    (item,) = review["items"]
    review["reviews"][item["review_id"]] = {
        "behavior": "answer",
        "answer_correct": True,
        "covered_points": dict.fromkeys(item["expected_points"], True),
        "grounding": dict.fromkeys(item["claims"], "supported"),
        "rationale": "Human fixture.",
    }
    reviewed = tmp_path / "reviewed.json"
    reviewed.write_text(json.dumps(review))
    offline = tmp_path / "offline"
    monkeypatch.setattr(
        "agentops_lab.cli.benchmark.load_filing_store", Mock(side_effect=AssertionError)
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "agentops-benchmark",
            "--dataset",
            str(fixture),
            "--report",
            str(output / "benchmark.checkpoint.json"),
            "--human-review",
            str(reviewed),
            "--output-dir",
            str(offline),
        ],
    )
    assert main() == 1  # The two workflow errors still appear in an offline re-render.
    data = json.loads((offline / "benchmark.json").read_bytes())
    assert data["review_agreement"]["grounding"]["denominator"] == 1
    assert data["review_agreement"]["grounding"]["numerator"] == 0
    assert "Human fixture." in (offline / "benchmark.md").read_text()


def test_grader_failure_is_reported_separately(pilot):
    from agentops_lab.evaluation.benchmark_review import BenchmarkRun, build_review

    dataset, corpus = pilot
    results = []
    chunks = verify_corpus(dataset, corpus)
    run_benchmark(
        dataset,
        dataset.cases,
        ["single-rag"],
        stub_store(corpus),
        stub_reasoner(corpus),
        chunks,
        record=results.append,
    )
    run = BenchmarkRun(
        run_id="test",
        dataset_version=dataset.version,
        dataset_sha256="test",
        case_ids=[dataset.cases[0].id],
        variants=["single-rag"],
    )
    review = build_review(run, dataset, results[0], chunks)
    reply = ReasoningReply(
        output={
            "behavior": "answer",
            "answer_correct": True,
            "covered_points": {},
            "grounding": {},
            "rationale": "Test.",
        }
    )
    result = grade(review, lambda schema, messages: reply)
    assert result.verdict is None
    assert result.error == "Review must score each expected point exactly once."
    assert not result.model_call.succeeded


def test_abstention_and_omission_are_scored_separately(dataset):
    from agentops_lab.evaluation.benchmark import Execution
    from agentops_lab.evaluation.benchmark_review import BenchmarkRun, summarize

    case_ids = ["customer-legal-name", "openai-closing-date", "annual-revenue"]
    run = BenchmarkRun(
        run_id="test",
        dataset_version=dataset.version,
        dataset_sha256="test",
        case_ids=case_ids,
        variants=["multi-feedback"],
    )
    for case_id, behavior in zip(case_ids, ["abstain", "omitted", "abstain"], strict=True):
        case = next(case for case in dataset.cases if case.id == case_id)
        output = RunOutput(status="insufficient_evidence")
        run.executions.append(
            Execution(
                case_id=case.id,
                workflow="multi-feedback",
                elapsed_ms=10,
                output=output,
                measurements=measure(dataset, case, output, {}),
            )
        )
        run.human_reviews[run.review_id(run.executions[-1])] = Verdict(
            behavior=behavior,
            answer_correct=(case_id == "customer-legal-name"),
            covered_points=dict.fromkeys(case.points, False),
            grounding={},
            rationale="Fixture.",
        )
    row = summarize(run, dataset)[0]
    assert row["abstention_accuracy"].numerator == 1
    assert row["abstention_accuracy"].denominator == 3
    assert row["behavior_counts"]["omitted"] == 1
    assert row["behavior_counts"]["unnecessary_abstentions"] == 1
    assert run.executions[0].measurements.recall_selected.value is None
