"""Titan embedding and S3 Vectors search for SEC filing excerpts."""

import json
import math
import os
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from itertools import batched
from time import perf_counter

import boto3
from botocore.client import BaseClient
from botocore.config import Config
from botocore.exceptions import ClientError
from pydantic import BaseModel, Field

from agentops_lab.models.research import DocumentExcerpt, NonEmptyText
from agentops_lab.retrieval.sec import FilingCorpus

EMBEDDING_MODEL_ID = "amazon.titan-embed-text-v2:0"
SUPPORTED_DIMENSIONS = (256, 512, 1024)

type EmbeddingObserver = Callable[[int, int | None, bool], None]


class FilingStoreSettings(BaseModel):
    source_bucket: NonEmptyText
    vector_bucket: NonEmptyText
    index_name: NonEmptyText
    dimensions: int = 256
    max_distance: float | None = Field(default=None, ge=0, le=2)


@dataclass(frozen=True)
class FilingHit:
    excerpt: DocumentExcerpt
    distance: float


def embed_text(
    runtime: BaseClient, text: str, dimensions: int, *, observe: EmbeddingObserver | None = None
) -> list[float]:
    if dimensions not in SUPPORTED_DIMENSIONS:
        raise ValueError("Titan Text Embeddings V2 requires 256, 512, or 1024 dimensions.")
    if not text.strip():
        raise ValueError("Embedding input cannot be empty.")

    payload = {"inputText": text, "dimensions": dimensions, "normalize": True}
    started = perf_counter()
    try:
        response = runtime.invoke_model(
            modelId=EMBEDDING_MODEL_ID,
            contentType="application/json",
            accept="application/json",
            body=json.dumps(payload),
        )
        with closing(response["body"]) as body:
            data = json.load(body)
    except Exception:
        if observe is not None:
            observe(round((perf_counter() - started) * 1000), None, False)
        raise
    if observe is not None:
        observe(round((perf_counter() - started) * 1000), data.get("inputTextTokenCount"), True)
    vector = data["embedding"]
    if len(vector) != dimensions or not all(math.isfinite(value) for value in vector):
        raise ValueError(f"Titan did not return a finite {dimensions}-dimensional vector.")
    if not any(vector):
        raise ValueError("Titan returned a zero vector for a cosine index.")
    return vector


class FilingStore:
    def __init__(
        self,
        settings: FilingStoreSettings,
        *,
        runtime: BaseClient,
        vectors: BaseClient,
        source: BaseClient,
        accession_number: str | None = None,
        corpus_sha256: str | None = None,
    ) -> None:
        self.settings = settings
        self.runtime = runtime
        self.vectors = vectors
        self.source = source
        self.accession_number = accession_number
        self.corpus_sha256 = corpus_sha256

    def validate_index(self) -> None:
        dimensions = self.settings.dimensions
        if dimensions not in SUPPORTED_DIMENSIONS:
            raise ValueError("Titan Text Embeddings V2 requires 256, 512, or 1024 dimensions.")
        response = self.vectors.get_index(
            vectorBucketName=self.settings.vector_bucket, indexName=self.settings.index_name
        )
        index = response["index"]
        if (
            index["dimension"] != dimensions
            or index["distanceMetric"] != "cosine"
            or index["dataType"] != "float32"
        ):
            raise ValueError(
                f"Expected a float32 cosine S3 vector index with {dimensions} dimensions."
            )

    def read_corpus(self, key: str) -> FilingCorpus:
        response = self.source.get_object(Bucket=self.settings.source_bucket, Key=key)
        with closing(response["Body"]) as body:
            data = body.read()
        corpus = FilingCorpus.model_validate_json(data)
        if self.corpus_sha256 is not None and corpus.chunks_sha256() != self.corpus_sha256:
            raise ValueError("The filing corpus does not match the pinned SHA-256.")
        return corpus

    def ingest(self, corpus: FilingCorpus) -> int:
        self.validate_index()
        filings = [excerpt.filing for excerpt in corpus.chunks]
        first = filings[0]
        if first is None or any(
            filing is None
            or filing.accession_number != first.accession_number
            or filing.ticker != first.ticker
            for filing in filings
        ):
            raise ValueError("A corpus must contain excerpts from one identified SEC filing.")

        source_key = f"sec/{first.ticker}/{first.accession_number}.json"
        body = corpus.model_dump_json()
        try:
            self.source.put_object(
                Bucket=self.settings.source_bucket,
                Key=source_key,
                Body=body.encode(),
                ContentType="application/json",
                IfNoneMatch="*",
            )
        except ClientError as error:
            if error.response["Error"]["Code"] not in {"PreconditionFailed", "412"}:
                raise
            existing = self.read_corpus(source_key)
            if existing != corpus:
                raise ValueError(
                    "Existing source differs from this corpus. Use a new source location and index."
                ) from error

        for batch in batched(corpus.chunks, 100):
            vectors = []
            for excerpt in batch:
                filing = excerpt.filing
                assert filing is not None  # Ingestion verified that every excerpt has provenance.
                embedding_text = f"{excerpt.title}\n\n{excerpt.text}"
                embedding = embed_text(self.runtime, embedding_text, self.settings.dimensions)
                vectors.append(
                    {
                        "key": excerpt.source_id,
                        "data": {"float32": embedding},
                        "metadata": {
                            "ticker": first.ticker,
                            "source_key": source_key,
                            "accession_number": filing.accession_number,
                            "section": filing.section,
                            "filing_date": excerpt.document_date.isoformat(),
                        },
                    }
                )
            self.vectors.put_vectors(
                vectorBucketName=self.settings.vector_bucket,
                indexName=self.settings.index_name,
                vectors=vectors,
            )
        return len(corpus.chunks)

    def search_filings(self, query: str, ticker: str, top_k: int) -> list[FilingHit]:
        hits_by_query = self.search_filings_batch([query], ticker, top_k)
        return hits_by_query[0]

    def search_filings_batch(
        self,
        queries: list[str],
        ticker: str,
        top_k: int,
        *,
        on_embedding: EmbeddingObserver | None = None,
    ) -> list[list[FilingHit]]:
        """Run queries in order, sharing index validation and source reads for this batch."""
        ticker = ticker.strip().upper()
        if (
            not ticker
            or not 1 <= top_k <= 10
            or not queries
            or any(not query.strip() for query in queries)
        ):
            raise ValueError("Provide a query, a ticker, and a top_k between 1 and 10.")
        self.validate_index()

        corpora: dict[str, dict[str, DocumentExcerpt]] = {}
        hits_by_query = []
        for query in queries:
            hits = self._search_filings(query, ticker, top_k, corpora, on_embedding)
            hits_by_query.append(hits)
        return hits_by_query

    def _search_filings(
        self,
        query: str,
        ticker: str,
        top_k: int,
        corpora: dict[str, dict[str, DocumentExcerpt]],
        on_embedding: EmbeddingObserver | None,
    ) -> list[FilingHit]:
        embedding = embed_text(self.runtime, query, self.settings.dimensions, observe=on_embedding)
        metadata_filter = {"ticker": {"$eq": ticker}}
        if self.accession_number is not None:
            metadata_filter = {
                "$and": [metadata_filter, {"accession_number": {"$eq": self.accession_number}}]
            }
        response = self.vectors.query_vectors(
            vectorBucketName=self.settings.vector_bucket,
            indexName=self.settings.index_name,
            topK=top_k,
            queryVector={"float32": embedding},
            filter=metadata_filter,
            returnMetadata=True,
            returnDistance=True,
        )

        hits = []
        for vector in sorted(response["vectors"], key=lambda item: (item["distance"], item["key"])):
            distance = vector["distance"]
            metadata = vector["metadata"]
            if metadata["ticker"] != ticker or not 0 <= distance <= 2:
                continue
            if self.settings.max_distance is not None and distance > self.settings.max_distance:
                continue
            source_key = metadata["source_key"]
            if self.accession_number is not None and (
                metadata.get("accession_number") != self.accession_number
                or source_key != f"sec/{ticker}/{self.accession_number}.json"
            ):
                raise ValueError("Vector search returned a source outside the pinned filing.")
            if source_key not in corpora:
                corpus = self.read_corpus(source_key)
                corpora[source_key] = {excerpt.source_id: excerpt for excerpt in corpus.chunks}
            excerpt = corpora[source_key].get(vector["key"])
            if excerpt is None or excerpt.filing is None or excerpt.filing.ticker != ticker:
                raise ValueError(f"Vector {vector['key']} has no matching filing provenance in S3.")
            if (
                self.accession_number is not None
                and excerpt.filing.accession_number != self.accession_number
            ):
                raise ValueError("Vector search returned an excerpt outside the pinned filing.")
            hits.append(FilingHit(excerpt=excerpt, distance=distance))
        return hits


def load_filing_store(
    *,
    embedding_attempts: int = 3,
    accession_number: str | None = None,
    corpus_sha256: str | None = None,
) -> FilingStore:
    cutoff = os.getenv("SEC_MAX_DISTANCE", "").strip()
    settings = FilingStoreSettings(
        source_bucket=os.getenv("SEC_SOURCE_BUCKET", ""),
        vector_bucket=os.getenv("S3_VECTOR_BUCKET", ""),
        index_name=os.getenv("S3_VECTOR_INDEX", ""),
        dimensions=int(os.getenv("SEC_EMBEDDING_DIMENSIONS", "256")),
        max_distance=float(cutoff) if cutoff else None,
    )
    session = boto3.Session(region_name=os.getenv("AWS_REGION") or None)
    if not session.region_name:
        raise ValueError("Set AWS_REGION or configure a region in your AWS profile.")
    config = Config(
        connect_timeout=5, read_timeout=30, retries={"mode": "standard", "total_max_attempts": 3}
    )
    runtime_config = Config(retries={"mode": "standard", "total_max_attempts": embedding_attempts})
    runtime = session.client("bedrock-runtime", config=config.merge(runtime_config))
    vectors = session.client("s3vectors", config=config)
    source = session.client("s3", config=config)
    return FilingStore(
        settings,
        runtime=runtime,
        vectors=vectors,
        source=source,
        accession_number=accession_number,
        corpus_sha256=corpus_sha256,
    )
