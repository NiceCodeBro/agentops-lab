"""Validate the SEC benchmark, run selected comparisons, or render saved reviews."""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel

from agentops_lab.analysis import DEFAULT_MODEL
from agentops_lab.bedrock import build_agent_reasoner, load_bedrock_model
from agentops_lab.evaluation.benchmark import (
    VARIANTS,
    Dataset,
    RunSettings,
    budget_for,
    category_counts,
    run_benchmark,
    verify_corpus,
)
from agentops_lab.evaluation.benchmark_review import (
    BenchmarkRun,
    HumanReviews,
    build_review,
    grade,
    make_review_packet,
    merge_human_reviews,
    render_markdown,
    report_payload,
)
from agentops_lab.retrieval.filing_store import load_filing_store
from agentops_lab.retrieval.sec import (
    PILOT_FILING,
    FilingCorpus,
    create_chunks,
    extract_sections,
    verify_pilot_html,
)


def atomic_write(path: Path, data: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_report(output: Path, run: BenchmarkRun, dataset: Dataset) -> None:
    def encode(model: BaseModel) -> dict:
        return model.model_dump(mode="json")

    data = report_payload(run, dataset)
    atomic_write(
        output / "benchmark.json", (json.dumps(data, indent=2, default=encode) + "\n").encode()
    )
    atomic_write(output / "benchmark.md", render_markdown(run, data).encode())
    packet = make_review_packet(run, dataset)
    atomic_write(output / "review.json", (json.dumps(packet, indent=2) + "\n").encode())


def checkpoint(output: Path, run: BenchmarkRun) -> None:
    # Preserve completed pairs even when interrupted before the final reports.
    atomic_write(
        output / "benchmark.checkpoint.json", run.model_dump_json(indent=2).encode() + b"\n"
    )


def failed(run: BenchmarkRun) -> bool:
    return bool(
        run.setup_error
        or any(item.output.status == "failed" for item in run.executions)
        or any(item.error for item in run.graders.values())
        or len(run.executions) != len(run.case_ids) * len(run.variants)
        or (run.grader_model and len(run.graders) != len(run.review_inputs))
    )


def run_live(dataset: Dataset, run: BenchmarkRun, output: Path, questions) -> None:
    try:
        store = load_filing_store(
            embedding_attempts=1,
            accession_number=dataset.filing.accession,
            corpus_sha256=dataset.filing.corpus_sha256,
        )
        corpus = verify_corpus(dataset, store.read_corpus(dataset.filing.key))
        store.validate_index()
        model = load_bedrock_model(
            max_tokens=budget_for("multi-feedback").max_output_tokens,
            default_model_id=DEFAULT_MODEL,
        )
        grader = (
            load_bedrock_model(max_tokens=1600, model_id=run.grader_model)
            if run.grader_model
            else None
        )
    except ValueError as error:
        run.setup_error = str(error)
        return
    except Exception as error:
        run.setup_error = type(error).__name__
        return
    run.settings = RunSettings(
        model_id=model.model_id,
        region=model.region_name,
        embedding_dimensions=store.settings.dimensions,
        max_distance=store.settings.max_distance,
        index_name=store.settings.index_name,
    )
    reasoner = build_agent_reasoner(model)

    def record(result):
        run.executions.append(result)
        if result.output.status != "failed":
            review = build_review(run, dataset, result, corpus)
            run.review_inputs[review.review_id] = review
        checkpoint(output, run)
        print(f"{result.case_id} / {result.workflow} — {result.output.status}", file=sys.stderr)

    run_benchmark(dataset, questions, run.variants, store, reasoner, corpus, record=record)
    if grader:
        grader_reasoner = build_agent_reasoner(grader)
        for id in sorted(run.review_inputs):
            run.graders[id] = grade(run.review_inputs[id], grader_reasoner)
            checkpoint(output, run)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=Path("examples/evaluation.nvda-fy2026.json")
    )
    parser.add_argument("--case", action="append", help="Select a case ID. Repeat to select more.")
    parser.add_argument("--workflow", action="append", choices=VARIANTS)
    parser.add_argument("--filing-html", type=Path, help="Verify evidence against local SEC HTML.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--live", action="store_true", help="Run paid AWS retrieval and reasoning.")
    modes.add_argument(
        "--report", type=Path, help="Render a saved JSON report or checkpoint offline."
    )
    parser.add_argument("--grader-model", help="Optional paid independent Bedrock grader model ID.")
    parser.add_argument("--human-review", type=Path, help="Import verdicts from a blinded review.")
    parser.add_argument(
        "--output-dir", type=Path, help="Directory for benchmark.json, .md and review.json."
    )
    args = parser.parse_args()
    if args.grader_model is not None and (not args.live or not args.grader_model.strip()):
        parser.error("--grader-model requires --live and a nonempty model ID.")
    if args.human_review and not args.report:
        parser.error("--human-review requires --report.")
    if args.report and (args.case or args.workflow):
        parser.error("A saved run already defines its cases and workflows.")
    if (args.live or args.report) and not args.output_dir:
        parser.error("--live and --report require --output-dir.")

    try:
        content = args.dataset.read_bytes()
        dataset = Dataset.model_validate_json(content)
        dataset_hash = sha256(content).hexdigest()
        if args.filing_html:
            html = args.filing_html.read_bytes()
            verify_pilot_html(html)
            verify_corpus(
                dataset,
                FilingCorpus(
                    html_sha256=sha256(html).hexdigest(),
                    chunks=create_chunks(PILOT_FILING, extract_sections(html)),
                ),
            )
        unknown = set(args.case or []) - {case.id for case in dataset.cases}
        if unknown:
            parser.error(f"Unknown case IDs: {', '.join(sorted(unknown))}.")
        questions = [case for case in dataset.cases if not args.case or case.id in args.case]
        variants = [key for key in VARIANTS if not args.workflow or key in args.workflow]
        if not args.live and not args.report:
            print(
                f"{dataset.version}, {dataset.filing.accession}, "
                f"{len(questions) * len(variants)} planned pairs"
            )
            print("Question types:", json.dumps(category_counts(dataset), sort_keys=True))
            print("Cases:", ", ".join(case.id for case in questions))
            print("Workflows:", ", ".join(variants))
            return 0
        if args.report:
            saved = json.loads(args.report.read_bytes())
            run = BenchmarkRun.model_validate(saved.get("run", saved))
            if run.dataset_version != dataset.version or run.dataset_sha256 != dataset_hash:
                raise ValueError("Saved run requires the exact dataset version and SHA-256.")
            if args.human_review:
                submitted = json.loads(args.human_review.read_bytes())
                merge_human_reviews(
                    run,
                    HumanReviews.model_validate(
                        {
                            key: submitted[key]
                            for key in HumanReviews.model_fields
                            if key in submitted
                        }
                    ),
                    dataset,
                )
        else:
            run = BenchmarkRun(
                run_id=uuid4().hex,
                dataset_version=dataset.version,
                dataset_sha256=dataset_hash,
                case_ids=[case.id for case in questions],
                variants=variants,
                budgets={variant: budget_for(variant) for variant in variants},
                grader_model=args.grader_model,
            )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if args.live:
            checkpoint(args.output_dir, run)
            try:
                run_live(dataset, run, args.output_dir, questions)
            except KeyboardInterrupt:
                print("Benchmark interrupted. Rendering partial results.", file=sys.stderr)
                write_report(args.output_dir, run, dataset)
                return 130
        write_report(args.output_dir, run, dataset)
    except (OSError, ValueError) as error:
        print(f"Benchmark failed: {error}", file=sys.stderr)
        return 1
    return int(failed(run))


if __name__ == "__main__":
    raise SystemExit(main())
