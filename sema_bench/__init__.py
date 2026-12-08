"""Sema benchmark: Amharic speech recognition, measured.

The normalizer and scorer behind the benchmark, plus the commands that
rebuild its test sets and score a model's transcripts against them.
"""

from .metrics import CorpusScore, ErrorCounts, cer, score_corpus, wer
from .normalize import characters, normalize, tokenize

__all__ = [
    "CorpusScore",
    "ErrorCounts",
    "cer",
    "characters",
    "normalize",
    "score_corpus",
    "tokenize",
    "wer",
]

__version__ = "0.1.0"
