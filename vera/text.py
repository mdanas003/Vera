"""Small text utilities: tokenising, sentence splitting, shingles."""

from __future__ import annotations

import re

TOKEN_RE = re.compile(r"[a-z0-9]+(?:['-][a-z0-9]+)*")

STOPWORDS = frozenset("""
a an and are as at be been but by can did do does for from had has have he her his
how i if in into is it its itself me more most my no nor not of off on once only or
other our out over own same she should so some such than that the their them then
there these they this those through to too under until up very was we were what
when where which while who whom why will with you your
""".split())

# Split after . ! ? when followed by whitespace and an upper-case letter, digit or quote.
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
ABBREVIATIONS = ("e.g.", "i.e.", "et al.", "Fig.", "fig.", "Dr.", "Mr.", "Mrs.", "vs.", "U.S.", "approx.")


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    tokens = TOKEN_RE.findall(text.lower())
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


def split_sentences(text: str) -> list[str]:
    text = " ".join(text.split())
    if not text:
        return []
    protected = text
    for i, abbr in enumerate(ABBREVIATIONS):
        protected = protected.replace(abbr, f"\x00{i}\x00")
    parts = SENTENCE_RE.split(protected)
    out = []
    for part in parts:
        for i, abbr in enumerate(ABBREVIATIONS):
            part = part.replace(f"\x00{i}\x00", abbr)
        part = part.strip()
        if part:
            out.append(part)
    return out


def shingles(text: str, k: int = 5) -> set[str]:
    """Word k-shingles of the text (stopwords kept: they carry phrasing)."""
    words = tokenize(text, drop_stopwords=False)
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}
