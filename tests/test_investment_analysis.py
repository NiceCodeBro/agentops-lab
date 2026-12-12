import json
import sys
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Barrier, Event
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from agentops_lab import analysis, server
from agentops_lab.agents.judge import match_quote
from agentops_lab.bedrock import build_agent_reasoner
from agentops_lab.cli import agentcore_smoke
from agentops_lab.cli import investment_analysis as cli
from agentops_lab.models.workflow import (
    MAX_AFFECTED_CLAIMS,
    Arguments,
    EvidenceQuote,
    ExecutionEvent,
    InvestmentReport,
    InvestmentRequest,
    JudgeReview,
    ReasoningReply,
    ResearchFindings,
    ResearchPlan,
    WorkflowLimits,
)
from agentops_lab.retrieval.filing_store import FilingHit
from agentops_lab.retrieval.sec import PILOT_FILING, create_chunks
from agentops_lab.workflows.investment_analysis import build_investment_graph

GROWTH = "Data Center revenue grew 55 percent year over year in fiscal 2026."
EXPORT = "Export restrictions reduced sales of the affected products in China."
LICENSE = "The filing reports a charge of $4.5 billion related to H20 export controls."
TASKS = [
    {
        "question": "How did Data Center perform?",
        "query": "Data Center fiscal 2026 revenue year over year growth",
        "reason": "Data Center is material to operating performance.",
    },
    {
        "question": "How did export controls affect sales?",
        "query": "China export restrictions reduced product sales",
        "reason": "Licensing changes can constrain addressable markets.",
    },
]
FOLLOW_UP = {
    "question": "Did export controls create an H20 inventory charge?",
    "query": "H20 export licensing inventory purchase obligation charge",
    "reason": "Quantifies the operating impact of export controls.",
    "evidence_needed": "The charge and amount disclosed in the filing.",
    "affected_claim_ids": ["bear-1-argument-1"],
}
REQUEST = InvestmentRequest(company="NVIDIA Corporation", ticker="NVDA")


def claim(text, source, quote, *, classification="fact"):
    return {
        "text": text,
        "classification": classification,
        "source_ids": [source],
        "quotes": [{"source_id": source, "excerpt": quote}],
        "assumptions": [],
    }


class Scenario:
    def __init__(self):
        self.license, self.export, self.growth = create_chunks(
            PILOT_FILING,
            {"1": [LICENSE], "1A": [EXPORT], "7": [GROWTH]},
        )
        self.store = Mock()
        self.store.search_filings_batch.side_effect = self.search
        self.tasks = TASKS
        self.follow_ups = []
        self.second_follow_ups = []
        self.new_evidence = True
        self.bad_citation = None
        self.include_reversed_claim = True
        self.fail_schema = None
        self.missing_review = False
        self.resolve = True
        self.barrier = None
        self.payloads = {}

    def search(self, queries, ticker, top_k, *, on_embedding):
        assert ticker == "NVDA"
        assert top_k == 3
        indexed = {
            TASKS[0]["query"]: [self.growth, self.growth],
            TASKS[1]["query"]: [self.export],
            FOLLOW_UP["query"]: [self.export, self.license] if self.new_evidence else [self.export],
        }
        results = []
        for query in queries:
            on_embedding(12, 10, True)
            results.append([FilingHit(excerpt, 0.4) for excerpt in indexed[query]])
        return results

    def reasoner(self, schema, messages):
        payload = json.loads(messages[-1].text)
        name = schema.__name__
        if schema is Arguments:
            name = "bull" if "distinct bullish" in messages[0].text else "bear"
        self.payloads.setdefault(name, []).append(payload)
        if schema is self.fail_schema:
            raise RuntimeError("private request data")
        growth_id = self.growth.source_id
        export_id = self.export.source_id
        license_id = self.license.source_id
        match schema:
            case _ if schema is ResearchPlan:
                output = {"tasks": self.tasks}
            case _ if schema is ResearchFindings:
                if len(self.payloads[name]) == 1:
                    output = {
                        "findings": [claim(GROWTH, growth_id, GROWTH)],
                        "risks": [claim(EXPORT, export_id, EXPORT)],
                    }
                else:
                    output = {"findings": [], "risks": [claim(LICENSE, license_id, LICENSE)]}
            case _ if schema is Arguments:
                if self.barrier:
                    self.barrier.wait(timeout=5)
                if name == "bull":
                    claims = [claim(GROWTH, growth_id, GROWTH)]
                    if self.include_reversed_claim:
                        claims += [
                            claim(
                                "Export restrictions create a sales growth opportunity in China.",
                                export_id,
                                EXPORT,
                                classification="interpretation",
                            ),
                            claim("Annual revenue doubled.", growth_id, GROWTH),
                        ]
                    if self.bad_citation == "id":
                        claims[0]["source_ids"] = ["unknown"]
                    if self.bad_citation == "quote":
                        claims[0]["quotes"][0]["excerpt"] = (
                            "Made up financial language for testing."
                        )
                else:
                    claims = [claim(EXPORT, export_id, EXPORT)]
                output = {"arguments": claims}
            case _ if schema is JudgeReview:
                reviews = []
                for item in payload["claims"]:
                    text = item["text"]
                    if text.startswith("Export restrictions create"):
                        support = "risk_as_upside"
                        reason = "The cited restriction reduced sales and supplies no upside."
                    elif text == "Annual revenue doubled.":
                        support = "unsupported"
                        reason = "The excerpt gives segment growth, not companywide revenue growth."
                    else:
                        support = "supported"
                        reason = "The filing excerpt directly documents the claim."
                    reviews.append(
                        {"claim_id": item["claim_id"], "support": support, "reason": reason}
                    )
                if self.missing_review:
                    reviews.pop()
                second = bool(payload["prior_gaps"])
                resolutions = (
                    [
                        {
                            "gap_id": payload["prior_gaps"][0]["gap_id"],
                            "resolved": self.resolve,
                            "reason": (
                                "The filing identifies the size of the H20 charge."
                                if self.resolve
                                else "The excerpt did not resolve the question."
                            ),
                            "quotes": [{"source_id": license_id, "excerpt": LICENSE}],
                        }
                    ]
                    if second
                    else []
                )
                output = {
                    "reviews": reviews,
                    "follow_ups": self.second_follow_ups if second else self.follow_ups,
                    "resolutions": resolutions,
                }
            case _:
                raise AssertionError(schema)
        return ReasoningReply(output=output, input_tokens=100, output_tokens=25)

    def graph(self, limits=None):
        return build_investment_graph(self.reasoner, self.store, limits=limits)

    def run(self, limits=None):
        return self.graph(limits).invoke({"request": REQUEST})["final_report"]


@pytest.fixture
def scenario():
    return Scenario()


def test_prioritized_planner_queries_drive_vector_search_and_preserve_provenance(scenario):
    scenario.tasks = [
        TASKS[1],
        {**TASKS[1], "query": f"{TASKS[1]['query'].upper()}?"},
        TASKS[0],
    ]
    report = scenario.run()
    queries = [task["query"] for task in reversed(TASKS)]
    assert [task.query for task in report.plan.tasks] == queries
    assert all(task.question and task.reason for task in report.plan.tasks)
    assert scenario.store.search_filings_batch.call_args.args == (queries, "NVDA", 3)
    assert [trace.query for trace in report.retrieval] == queries
    assert [source.source_id for source in report.sources] == [
        scenario.export.source_id,
        scenario.growth.source_id,
    ]
    for source in report.sources:
        assert source.document_date == PILOT_FILING.filing_date
        assert "sec.gov" in str(source.url)
        assert source.filing.accession_number == PILOT_FILING.accession_number
        assert source.filing.section in {"MD&A", "Risk Factors"}
    evidence = scenario.payloads["ResearchFindings"][0]["evidence"]
    assert [item["source_id"] for item in evidence] == [
        source.source_id for source in report.sources
    ]


def test_parallel_branches_wait_at_fan_in_and_merge_report_and_stream_events(scenario):
    scenario.barrier = Barrier(2)
    events = []
    for part in scenario.graph().stream(
        {"request": REQUEST}, stream_mode=["custom", "values"], version="v2"
    ):
        if part["type"] == "custom":
            events.append(ExecutionEvent.model_validate(part["data"]))
        elif "final_report" in part["data"]:
            report = part["data"]["final_report"]
    assert report.status == "completed"
    assert report.bullish_arguments and report.bearish_arguments
    assert report.material_risks and report.key_findings
    assert events[0].event_type == "workflow_started"
    assert events[-1].event_type == "workflow_completed"
    assert {event.run_id for event in events} == {report.run_id}
    assert set(event.model_dump_json() for event in events) == set(
        event.model_dump_json() for event in report.events
    )
    completed = [event.agent for event in events if event.event_type == "agent_completed"]
    assert completed[:2] == ["planner", "research"]
    assert set(completed[2:4]) == {"bull", "bear"}
    assert completed[-1] == "judge"
    judge_started = next(
        index
        for index, event in enumerate(events)
        if event.agent == "judge" and event.event_type == "agent_started"
    )
    assert {
        event.agent for event in events[:judge_started] if event.event_type == "agent_completed"
    }
    assert all(event.agent != "judge" for event in events[:judge_started])
    assert scenario.payloads["bull"][0]["evidence"] == scenario.payloads["bear"][0]["evidence"]
    assert InvestmentReport.model_validate_json(report.model_dump_json()) == report


def test_judge_accepts_sourced_claims_and_rejects_unsupported_and_reversed_claims(scenario):
    report = scenario.run()
    assert report.bullish_arguments[0].decision.support == "supported"
    rejected = {item.decision.support: item for item in report.rejected_or_uncertain_claims}
    assert set(rejected) == {"risk_as_upside", "unsupported"}
    reversal = rejected["risk_as_upside"]
    assert reversal.decision.status == "rejected"
    assert reversal.claim.source_ids == [scenario.export.source_id]
    assert reversal.claim.quotes[0].excerpt == EXPORT
    assert any(event.event_type == "claim_rejected" for event in report.events)
    assert report.research_rounds == 1
    assert len(report.model_calls) == 7
    assert scenario.store.search_filings_batch.call_count == 1


@pytest.mark.parametrize("invalid", ["id", "quote"])
def test_invalid_ids_and_fabricated_quotes_are_rejected_before_semantic_review(scenario, invalid):
    scenario.bad_citation = invalid
    report = scenario.run()
    assert not report.bullish_arguments
    rejected = report.rejected_or_uncertain_claims
    assert rejected[0].decision.support == "invalid_citation"
    assert all(
        claim["claim_id"] != rejected[0].claim.claim_id
        for claim in scenario.payloads["JudgeReview"][0]["claims"]
    )


def test_judge_follow_up_searches_targeted_query_and_reassesses_only_affected_claims(scenario):
    scenario.reasoner = Mock(wraps=scenario.reasoner)
    scenario.follow_ups = [FOLLOW_UP]
    report = scenario.run()
    assert report.status == "completed"
    assert report.research_rounds == 2
    follow_up_call = scenario.store.search_filings_batch.call_args_list[1]
    assert follow_up_call.args[0] == [FOLLOW_UP["query"]]
    assert report.retrieval[-1].selected_source_ids == [scenario.license.source_id]
    assert report.evidence_gaps[0].status == "resolved"
    assert report.evidence_gaps[0].resolution_quotes[0].source_id == scenario.license.source_id
    assert {"bear-1-argument-1", "research-2-risk-1"} == {
        claim["claim_id"] for claim in scenario.payloads["JudgeReview"][1]["claims"]
    }
    assert report.material_risks[-1].claim.text == LICENSE
    assert report.bullish_arguments[0].decision.status == "accepted"
    assert len(scenario.payloads["bull"]) == len(scenario.payloads["bear"]) == 1
    assert len(report.model_calls) == 10
    assert sum(event.event_type == "evidence_requested" for event in report.events) == 1
    judge_prompts = [
        messages[0].text
        for schema, messages in (call.args for call in scenario.reasoner.call_args_list)
        if schema is JudgeReview
    ]
    assert len(judge_prompts) == 2
    for prompt, payload in zip(judge_prompts, scenario.payloads["JudgeReview"], strict=True):
        assert f"at most {len(payload['claims'])} distinct supplied claim IDs" in prompt


@pytest.mark.parametrize("count", [0, 6, 7, 12])
def test_judge_reassesses_every_affected_claim_and_keeps_other_decisions(scenario, count):
    original = scenario.reasoner
    model = Mock()
    parse_reply = build_agent_reasoner(model)

    def reasoner(schema, messages):
        reply = original(schema, messages)
        # Reuse valid citations to exercise the full capacity of both rounds.
        if schema is ResearchFindings:
            reply.output["findings"] = (reply.output["findings"] or reply.output["risks"]) * 3
            reply.output["risks"] *= 3
        if schema is Arguments and len(reply.output["arguments"]) == 1:
            reply.output["arguments"] *= 3
        if schema is not JudgeReview:
            return reply
        reviews = reply.output["reviews"]
        if len(scenario.payloads["JudgeReview"]) == 1:
            affected = [item["claim_id"] for item in reviews[:count]]
            reply.output["follow_ups"] = [{**FOLLOW_UP, "affected_claim_ids": affected}]
        else:
            for item in reviews:
                item["reason"] = "Reassessed with new evidence."
            reply.output["follow_ups"] = [
                {
                    **FOLLOW_UP,
                    "question": "What evidence is still missing?",
                    "affected_claim_ids": [item["claim_id"] for item in reviews],
                }
            ]
        model.invoke.return_value = AIMessage(content=json.dumps(reply.output))
        return parse_reply(schema, messages)

    scenario.reasoner = reasoner
    decisions = []
    for part in scenario.graph().stream({"request": REQUEST}, stream_mode="updates", version="v2"):
        update = part["data"]
        if "judge" in update:
            decisions.append(update["judge"]["decisions"])
        if "report" in update:
            report = update["report"]["final_report"]
    assert report.status == "completed"
    first, second = scenario.payloads["JudgeReview"]
    before, after = decisions
    initial_ids = [item["claim_id"] for item in first["claims"]]
    assert len(set(initial_ids)) == 12
    affected = initial_ids[:count]
    new_ids = [
        f"research-2-{category}-{i}" for category in ("finding", "risk") for i in range(1, 4)
    ]
    assert report.evidence_gaps[0].affected_claim_ids == affected
    assert sorted(item["claim_id"] for item in second["claims"]) == sorted(affected + new_ids)
    assert sorted(report.evidence_gaps[1].affected_claim_ids) == sorted(affected + new_ids)
    for key in affected + new_ids:
        assert after[key].reason == "Reassessed with new evidence."
    for key in initial_ids[count:]:
        assert after[key] == before[key]


@pytest.mark.parametrize(
    ("round_number", "ids", "rule"),
    [
        (1, ["bear-1-argument-1"] * 2, "duplicate_claim_id"),
        (1, ["private unknown ID"], "not supplied"),
        (1, ["bull-1-argument-1"], "not supplied"),
        (2, ["research-1-risk-1"], "not supplied"),
        (2, ["bear-1-argument-1"] * 2, "duplicate_claim_id"),
        (2, [f"private ID {i}" for i in range(MAX_AFFECTED_CLAIMS + 1)], "too_long"),
    ],
)
def test_invalid_follow_up_fails_with_round_and_rule(scenario, round_number, ids, rule):
    invalid = {**FOLLOW_UP, "affected_claim_ids": ids}
    if round_number == 1:
        scenario.bad_citation = "quote"
        scenario.follow_ups = [invalid]
    else:
        scenario.follow_ups = [FOLLOW_UP]
        # A repeated gap and exhausted follow-up budget must still validate its IDs.
        scenario.second_follow_ups = [invalid]
    report = scenario.run()
    assert report.status == "failed"
    assert report.research_rounds == round_number
    (issue,) = report.errors
    assert issue.agent == "judge"
    assert f"research round {round_number}" in issue.message
    assert "follow_ups[0].affected_claim_ids" in issue.message
    assert rule in issue.message
    assert "private" not in report.model_dump_json()
    assert any(
        event.agent == issue.agent and event.summary == issue.message
        for event in report.events
        if event.event_type == "agent_failed"
    )
    assert len(report.evidence_gaps) == round_number - 1


def test_invalid_second_gap_blocks_the_entire_follow_up_batch(scenario):
    scenario.follow_ups = [
        FOLLOW_UP,
        {**FOLLOW_UP, "question": "Which markets?", "affected_claim_ids": ["unknown"]},
    ]
    report = scenario.run()
    assert report.status == "failed"
    assert "follow_ups[1].affected_claim_ids" in report.errors[0].message
    assert not report.evidence_gaps
    assert not any(event.event_type == "evidence_requested" for event in report.events)
    assert scenario.store.search_filings_batch.call_count == 1


def test_historical_report_preserves_repeated_claim_ids(scenario):
    scenario.follow_ups = [FOLLOW_UP]
    saved = scenario.run().model_dump(mode="json")
    saved["evidence_gaps"][0]["affected_claim_ids"] *= 2
    assert InvestmentReport.model_validate(saved).model_dump(mode="json") == saved


def test_follow_up_cap_leaves_unresolved_gaps_and_disallows_a_third_round(scenario):
    scenario.follow_ups = [FOLLOW_UP]
    scenario.second_follow_ups = [
        {
            **FOLLOW_UP,
            "question": "Did the company later reverse the charge?",
            "query": "H20 inventory charge reversal",
        }
    ]
    scenario.resolve = False
    report = scenario.run()
    assert report.research_rounds == scenario.store.search_filings_batch.call_count == 2
    assert [gap.status for gap in report.evidence_gaps] == ["unresolved", "unresolved"]
    assert "2 evidence gaps remain unresolved" in report.judge_assessment


@pytest.mark.parametrize(
    "limits",
    [
        WorkflowLimits(max_research_rounds=1),
        WorkflowLimits(max_model_calls=7),
        WorkflowLimits(max_queries=2),
        WorkflowLimits(max_chunks=2),
    ],
)
def test_configured_limits_leave_unexecuted_follow_up_explicit(scenario, limits):
    scenario.follow_ups = [FOLLOW_UP]
    report = scenario.run(limits)
    assert report.research_rounds == 1
    assert len(report.model_calls) <= limits.max_model_calls
    assert len(report.sources) <= limits.max_chunks
    assert len(report.retrieval) <= limits.max_queries
    assert report.evidence_gaps[0].status == "unresolved"
    assert not any(event.event_type == "evidence_requested" for event in report.events)


def test_follow_up_with_only_previous_hits_skips_duplicate_reasoning(scenario):
    scenario.follow_ups = [FOLLOW_UP]
    scenario.new_evidence = False
    report = scenario.run()
    assert report.research_rounds == 2
    assert report.evidence_gaps[0].status == "unresolved"
    assert len(scenario.payloads["JudgeReview"]) == len(scenario.payloads["ResearchFindings"]) == 1
    assert len(report.model_calls) == 8


def test_duplicate_and_unanswerable_follow_up_queries_are_not_executed(scenario):
    scenario.follow_ups = [
        {**FOLLOW_UP, "query": TASKS[0]["query"]},
        {**FOLLOW_UP, "question": "What counterparties were affected?", "query": None},
    ]
    report = scenario.run()
    assert report.research_rounds == 1
    assert [gap.status for gap in report.evidence_gaps] == ["unresolved", "unresolved"]


def test_second_review_does_not_duplicate_prior_gap(scenario):
    scenario.follow_ups = [FOLLOW_UP]
    scenario.second_follow_ups = [FOLLOW_UP]
    scenario.resolve = False
    report = scenario.run()
    assert [gap.status for gap in report.evidence_gaps] == ["unresolved"]


def test_quote_verification_removes_a_terminal_period_without_rewriting_evidence(scenario):
    source = scenario.growth
    quote = EvidenceQuote(
        source_id=source.source_id, excerpt="Data Center revenue grew 55 percent."
    )
    sources = {source.source_id: source}
    assert match_quote(quote, sources).excerpt == "Data Center revenue grew 55 percent"
    inaccurate = quote.model_copy(update={"excerpt": "Data Center revenue grew 50 percent."})
    assert match_quote(inaccurate, sources) is None


def test_empty_evidence_only_runs_planner_and_retrieval(scenario):
    scenario.store.search_filings_batch.side_effect = None
    scenario.store.search_filings_batch.return_value = [[], []]
    report = scenario.run()
    assert report.status == "insufficient_evidence"
    assert scenario.payloads.keys() == {"ResearchPlan"}
    assert not report.bullish_arguments
    assert not report.sources
    assert [event.agent for event in report.events if event.event_type == "agent_started"] == [
        "planner",
        "research",
    ]


@pytest.mark.parametrize("schema", [ResearchPlan, ResearchFindings, Arguments, JudgeReview])
def test_agent_model_failure_never_presents_a_completed_report(scenario, schema):
    scenario.fail_schema = schema
    report = scenario.run()
    assert report.status == "failed"
    assert report.events[-1].event_type == "workflow_failed"
    assert not any(event.event_type == "workflow_completed" for event in report.events)
    assert report.errors
    assert any(not call.succeeded for call in report.model_calls)
    assert "private request data" not in report.model_dump_json()


def test_judge_omission_yields_uncertain_claim_and_failed_run(scenario):
    scenario.missing_review = True
    report = scenario.run()
    assert report.status == "failed"
    assert report.rejected_or_uncertain_claims[-1].decision.status == "uncertain"


def test_cli_streams_public_progress_and_writes_valid_report(scenario, monkeypatch, capsys):
    model = Mock(model_id="eu.amazon.nova-pro-v1:0", region_name="eu-central-1")
    load_model = Mock(return_value=model)
    load_store = Mock(return_value=scenario.store)
    monkeypatch.setattr(analysis, "load_bedrock_model", load_model)
    monkeypatch.setattr(analysis, "load_filing_store", load_store)
    monkeypatch.setattr(analysis, "build_agent_reasoner", lambda _: scenario.reasoner)
    monkeypatch.setattr(sys, "argv", ["agentops-analyze", "--ticker", "nvda"])
    assert cli.main() == 0
    result = capsys.readouterr()
    assert "[planner]" in result.err and "[judge]" in result.err
    assert InvestmentReport.model_validate_json(result.out).status == "completed"
    load_model.assert_called_once_with(max_tokens=1600, default_model_id=model.model_id)
    load_store.assert_called_once_with(embedding_attempts=1)


def test_http_invocation_returns_report_and_traces(scenario, monkeypatch):
    monkeypatch.delenv("AGENTOPS_COMMIT_SHA", raising=False)
    load = Mock(return_value=(None, scenario.graph()))
    monkeypatch.setattr(server, "load_analysis", load)
    with TestClient(server.app) as client:
        load.assert_called_once_with(WorkflowLimits())
        assert client.get("/ping").json() == {"status": "Healthy"}
        response = client.post(
            "/invocations", json={"ticker": "nvda", "question": "What drove growth?"}
        )
        second_response = client.post("/invocations", json={"ticker": "NVDA"})
    assert response.status_code == 200
    report = InvestmentReport.model_validate(response.json())
    assert report.ticker == "NVDA"
    assert report.question == "What drove growth?"
    assert report.status == "completed"
    assert "metadata" not in response.json()
    assert report.events and report.model_calls and report.retrieval
    assert second_response.status_code == 200
    second_report = InvestmentReport.model_validate(second_response.json())
    assert second_report.question == REQUEST.question
    assert second_report.run_id != report.run_id
    assert all(event.run_id == second_report.run_id for event in second_report.events)
    load.assert_called_once_with(WorkflowLimits())


def test_http_invocation_reports_the_built_commit(scenario, monkeypatch):
    commit = "a" * 40
    monkeypatch.setenv("AGENTOPS_COMMIT_SHA", commit)
    monkeypatch.setattr(server, "load_analysis", lambda _: (None, scenario.graph()))

    with TestClient(server.app) as client:
        response = client.post("/invocations", json={"ticker": "NVDA"})

    assert response.json()["metadata"] == {"commit_sha": commit}


@pytest.mark.parametrize(
    ("first_result", "deployment", "exit_code"),
    [
        ("completed", False, 0),
        ("failed", True, 1),
        ("unresolved_citation", True, 1),
        ("insufficient_evidence", False, 1),
        ("insufficient_evidence", True, 0),
    ],
)
def test_agentcore_smoke_runs_both_scenarios_and_stops_sessions(
    scenario, first_result, deployment, exit_code, monkeypatch, tmp_path, capsys
):
    report = scenario.run()
    focused = report.model_copy(update={"question": agentcore_smoke.SCENARIOS["export-controls"]})
    if first_result == "failed":
        report = report.model_copy(update={"status": "failed"})
    elif first_result == "unresolved_citation":
        report = report.model_copy(update={"sources": []})
    elif first_result == "insufficient_evidence":
        report = report.model_copy(
            update={
                "status": "insufficient_evidence",
                "key_findings": [],
                "material_risks": [],
                "bullish_arguments": [],
                "bearish_arguments": [],
            }
        )
    bodies = [BytesIO(result.model_dump_json().encode()) for result in (report, focused)]
    client = Mock()
    client.invoke_agent_runtime.side_effect = [
        {"statusCode": 200, "response": body} for body in bodies
    ]
    monkeypatch.setattr(agentcore_smoke.boto3, "client", lambda *args, **kwargs: client)
    argv = ["agentcore_smoke", "--runtime-arn", "runtime", "--output-dir", str(tmp_path)]
    if deployment:
        argv.append("--deployment")
    monkeypatch.setattr(sys, "argv", argv)

    assert agentcore_smoke.main() == exit_code
    invocations = [call.kwargs for call in client.invoke_agent_runtime.call_args_list]
    assert [json.loads(call["payload"]) for call in invocations] == [
        {"ticker": "NVDA"},
        {"ticker": "NVDA", "question": focused.question},
    ]
    session_ids = [call["runtimeSessionId"] for call in invocations]
    assert len(set(session_ids)) == 2
    assert [
        call.kwargs["runtimeSessionId"] for call in client.stop_runtime_session.call_args_list
    ] == (session_ids)
    assert all(body.closed for body in bodies)
    assert {path.name for path in tmp_path.iterdir()} == {"default.json", "export-controls.json"}
    result = capsys.readouterr()
    assert ("default:" in result.err) == (first_result in {"failed", "unresolved_citation"})
    if first_result == "insufficient_evidence":
        assert (
            "default: technical smoke passed, research evidence insufficient evidence" in result.out
        )


def test_agentcore_smoke_waits_for_the_approved_image_and_live_version(monkeypatch):
    image = (
        "123456789012.dkr.ecr.eu-central-1.amazonaws.com/agentops-lab-dev@" + "sha256:" + "a" * 64
    )
    client = Mock()
    runtime = {
        "status": "READY",
        "agentRuntimeVersion": "3",
        "agentRuntimeArtifact": {"containerConfiguration": {"containerUri": image}},
    }
    client.get_agent_runtime.return_value = runtime
    client.get_agent_runtime_endpoint.side_effect = [
        {"status": "READY", "liveVersion": "2"},
        {"status": "READY", "liveVersion": "3"},
    ]
    sleep = Mock()
    monkeypatch.setattr(agentcore_smoke, "sleep", sleep)

    agentcore_smoke.wait_for_image(client, "arn:example:runtime/dev-id", image)

    sleep.assert_called_once_with(5)
    client.get_agent_runtime_endpoint.assert_called_with(
        agentRuntimeId="dev-id", endpointName="DEFAULT"
    )


def test_http_missing_source_bucket_prevents_startup(monkeypatch):
    monkeypatch.delenv("SEC_SOURCE_BUCKET", raising=False)
    monkeypatch.setattr(analysis, "load_bedrock_model", Mock())
    with pytest.raises(ValidationError, match="source_bucket"), TestClient(server.app):
        pytest.fail("Server accepted traffic with a missing source bucket")


def test_http_rejects_unsupported_input_before_analysis(monkeypatch):
    graph = Mock()
    monkeypatch.setattr(server, "load_analysis", lambda _: (None, graph))
    with TestClient(server.app) as client:
        assert client.post("/invocations", json={"ticker": "MSFT"}).status_code == 400
        missing_ticker = client.post("/invocations", json={"question": "What drove growth?"})
        assert missing_ticker.status_code == 422
    graph.invoke.assert_not_called()


def test_http_failed_analysis_preserves_report(scenario, monkeypatch):
    scenario.missing_review = True
    monkeypatch.setattr(server, "load_analysis", lambda _: (None, scenario.graph()))
    with TestClient(server.app) as client:
        response = client.post("/invocations", json={"ticker": "NVDA"})
        assert client.get("/ping").json() == {"status": "Healthy"}
    assert response.status_code == 200
    assert InvestmentReport.model_validate(response.json()).status == "failed"


def test_http_unexpected_failure_returns_500_and_resets_health(monkeypatch):
    graph = Mock()
    graph.invoke.side_effect = RuntimeError("internal detail")
    monkeypatch.setattr(server, "load_analysis", lambda _: (None, graph))
    with TestClient(server.app) as client:
        response = client.post("/invocations", json={"ticker": "NVDA"})
        assert response.status_code == 500
        assert response.json() == {"detail": "Investment analysis failed."}
        assert client.get("/ping").json() == {"status": "Healthy"}


def test_http_ping_stays_available_during_analysis(scenario, monkeypatch):
    started = Event()
    finish = Event()
    report = scenario.run()

    def run_analysis(_request):
        started.set()
        assert finish.wait(timeout=5)
        return {"final_report": report}

    graph = Mock()
    graph.invoke.side_effect = run_analysis
    monkeypatch.setattr(server, "load_analysis", lambda _: (None, graph))
    with TestClient(server.app) as client, ThreadPoolExecutor(max_workers=1) as executor:
        invocation = executor.submit(client.post, "/invocations", json={"ticker": "NVDA"})
        try:
            assert started.wait(timeout=5)
            assert client.get("/ping").json() == {"status": "HealthyBusy"}
        finally:
            finish.set()
        assert invocation.result(timeout=5).status_code == 200
        assert client.get("/ping").json() == {"status": "Healthy"}
