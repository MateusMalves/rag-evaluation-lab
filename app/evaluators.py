"""Substitutable answer evaluators.

The harness depends on these protocols, not on a concrete metric, so a real
generator can later be judged by a semantic evaluator (entailment model, LLM
judge) without changing evaluation code. The bundled implementations are
deterministic lexical rules and are labelled as diagnostics: they measure
word overlap, never semantic faithfulness.
"""

from __future__ import annotations

import re
from typing import Protocol

from app.text import split_sentences, tokenize

_CITATION_MARKER = re.compile(r"\[chunk:\d+\]")


class GroundednessEvaluator(Protocol):
    """Scores how well an answer is supported by its cited texts (0..1)."""

    name: str

    def evaluate(self, answer_text: str, cited_texts: list[str]) -> float: ...


class ClaimSupportEvaluator(Protocol):
    """Decides whether one claim is supported by the cited texts."""

    name: str

    def supports(self, claim: str, cited_texts: list[str]) -> bool: ...


def extract_claims(answer_text: str) -> list[str]:
    """Split an answer into claim sentences, citation markers removed."""
    cleaned = _CITATION_MARKER.sub("", answer_text)
    return [s for s in split_sentences(cleaned) if tokenize(s)]


class LexicalGroundednessEvaluator:
    """Diagnostic only: share of answer content tokens present in citations.

    With the extractive generator this is 1.0 by construction (sentences are
    copied from the cited chunks), so it cannot distinguish a good generator
    from a bad one. It also cannot see negation: 'backups are not encrypted'
    scores 1.0 against 'backups are encrypted'. Keep it as a regression
    diagnostic, never as independent evidence of semantic quality.
    """

    name = "lexical-groundedness-diagnostic"

    def evaluate(self, answer_text: str, cited_texts: list[str]) -> float:
        answer_tokens = set(tokenize(_CITATION_MARKER.sub("", answer_text)))
        if not answer_tokens:
            return 0.0
        cited_tokens: set[str] = set()
        for text in cited_texts:
            cited_tokens.update(tokenize(text))
        return round(len(answer_tokens & cited_tokens) / len(answer_tokens), 6)


class LexicalClaimSupportEvaluator:
    """Deterministic claim support: token overlap plus exact number match.

    A claim is supported when at least ``min_overlap`` of its content tokens
    appear in the cited texts AND every numeric token of the claim appears
    there verbatim. This catches 'relevant document, wrong excerpt' (the
    retention paragraph does not support a backup-frequency claim) and
    invented figures, but not negation or paraphrase; a semantic evaluator
    can replace it behind the same protocol. Note it scores 1.0 on the
    bundled benchmarks by construction, because the extractive generator
    selects sentences directly from the cited excerpts: that exercises
    the evaluation infrastructure, it does not demonstrate detecting
    claims invented by a real generator.
    """

    name = "lexical-claim-support"

    def __init__(self, *, min_overlap: float = 0.6):
        self.min_overlap = min_overlap

    def supports(self, claim: str, cited_texts: list[str]) -> bool:
        claim_tokens = set(tokenize(claim))
        if not claim_tokens or not cited_texts:
            return False
        cited_tokens: set[str] = set()
        for text in cited_texts:
            cited_tokens.update(tokenize(text))
        numbers = {t for t in claim_tokens if any(ch.isdigit() for ch in t)}
        if not numbers <= cited_tokens:
            return False
        overlap = len(claim_tokens & cited_tokens) / len(claim_tokens)
        return overlap >= self.min_overlap


def claim_support_rate(
    answer_text: str,
    cited_texts: list[str],
    evaluator: ClaimSupportEvaluator | None = None,
) -> float:
    """Share of answer claims supported by the cited excerpts."""
    evaluator = evaluator or LexicalClaimSupportEvaluator()
    claims = extract_claims(answer_text)
    if not claims:
        return 0.0
    supported = sum(1 for claim in claims if evaluator.supports(claim, cited_texts))
    return round(supported / len(claims), 6)
