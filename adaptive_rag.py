from dataclasses import dataclass
from typing import Any

from query_optimizer import optimize_query
from hybrid_search import tokenize


DIRECT_INTENTS = {
    "hi",
    "hello",
    "hey",
    "thanks",
    "thank you",
    "who are you",
    "what can you do",
}


@dataclass
class AdaptiveDecision:
    intent: str
    needs_retrieval: bool
    reason: str


@dataclass
class AdaptiveResult:
    decision: AdaptiveDecision
    planned_query: str
    sources: list[dict[str, Any]]
    context_relevant: bool
    attempts: int


def analyze_query(question: str) -> AdaptiveDecision:
    """Classify query intent and decide if document retrieval is required."""
    clean = " ".join(question.lower().strip().split())
    if not clean:
        return AdaptiveDecision("empty", False, "Empty question.")

    if clean in DIRECT_INTENTS or len(tokenize(clean)) <= 2 and clean in DIRECT_INTENTS:
        return AdaptiveDecision("direct", False, "Small-talk or app capability query.")

    document_markers = {
        "document",
        "pdf",
        "act",
        "regulation",
        "article",
        "page",
        "according",
        "uploaded",
        "context",
        "high-risk",
        "risk",
    }
    if document_markers & set(tokenize(clean)):
        return AdaptiveDecision("document_question", True, "Question likely needs uploaded knowledge.")

    return AdaptiveDecision("knowledge_question", True, "Use retrieval first to stay grounded in documents.")


def plan_query(question: str) -> str:
    """Rewrite/expand the query for retrieval while preserving user intent."""
    return optimize_query(question)


def is_context_relevant(question: str, chunks: list[dict[str, Any]]) -> bool:
    """Fast relevance check before sending context to the LLM."""
    if not chunks:
        return False

    query_terms = set(tokenize(question))
    if not query_terms:
        return False

    best_score = max(chunk.get("rerank_score", 0.0) or 0.0 for chunk in chunks)
    joined_terms = set()
    for chunk in chunks[:3]:
        joined_terms.update(tokenize(chunk["text"]))

    coverage = len(query_terms & joined_terms) / max(len(query_terms), 1)
    return best_score >= 0.25 or coverage >= 0.25


class AdaptiveRAGPipeline:
    """Adaptive RAG controller matching the architecture diagram.

    Flow:
    query -> intent classifier -> retrieval decision -> query planning ->
    retriever/vector DB -> context evaluation -> retry if weak -> generation.
    """

    def __init__(self, retrieval_pipeline) -> None:
        self.retrieval_pipeline = retrieval_pipeline

    def run(self, question: str, top_k: int = 4) -> AdaptiveResult:
        decision = analyze_query(question)
        if not decision.needs_retrieval:
            return AdaptiveResult(decision, question, [], False, 0)

        planned_query = plan_query(question)
        sources = self.retrieval_pipeline.retrieve(planned_query, top_k=top_k)
        context_relevant = is_context_relevant(planned_query, sources)
        attempts = 1

        if not context_relevant:
            refined_query = f"{planned_query} relevant evidence source document"
            retry_sources = self.retrieval_pipeline.retrieve(refined_query, top_k=max(top_k + 2, 6))
            retry_relevant = is_context_relevant(refined_query, retry_sources)
            if retry_relevant or len(retry_sources) > len(sources):
                planned_query = refined_query
                sources = retry_sources[:top_k]
                context_relevant = retry_relevant
            attempts = 2

        return AdaptiveResult(decision, planned_query, sources[:top_k], context_relevant, attempts)
