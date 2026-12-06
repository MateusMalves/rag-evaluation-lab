from __future__ import annotations

import re

_WORD = re.compile(r"[a-z0-9]+")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")

STOPWORDS = frozenset(
    "a an the and or of to in is are was were be been for on with as by at from "
    "that this it its into not no yes do does did how what when where which who "
    "why can could should would will shall may might".split()
)


def _stem(token: str) -> str:
    """Very light suffix stripping so 'backed'/'backs' and 'backups' meet.

    Not a real stemmer (no Porter rules); just enough morphology for a
    deterministic lexical baseline, documented as a limitation.
    """
    for suffix in ("ing", "edly", "ed", "es", "s"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, stopwords removed, lightly stemmed."""
    return [_stem(t) for t in _WORD.findall(text.lower()) if t not in STOPWORDS]


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.split(text.strip()) if s.strip()]
