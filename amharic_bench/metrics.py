"""WER, CER and the error breakdown behind them.

Both numbers, every time. Amharic is agglutinative: one orthographic word
carries subject, object, tense, aspect and negation, so a single wrong morpheme
destroys a whole word in WER terms while CER shows the model was nearly right.
WER alone will make you pick the wrong model.

All scoring goes through :mod:`amharic_bench.normalize`. There is no path in this
module that compares raw strings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from .normalize import characters, tokenize


@dataclass(frozen=True)
class ErrorCounts:
    """Edit operations between a reference and a hypothesis."""

    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    hits: int = 0

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def ref_len(self) -> int:
        return self.substitutions + self.deletions + self.hits

    @property
    def rate(self) -> float:
        """Error rate. An empty reference scores 0.0 if the hypothesis is also
        empty, otherwise 1.0 per inserted token — never a division by zero."""
        if self.ref_len == 0:
            return 0.0 if self.insertions == 0 else 1.0
        return self.errors / self.ref_len

    def __add__(self, other: "ErrorCounts") -> "ErrorCounts":
        return ErrorCounts(
            self.substitutions + other.substitutions,
            self.deletions + other.deletions,
            self.insertions + other.insertions,
            self.hits + other.hits,
        )


def edit_counts(ref: Sequence[str], hyp: Sequence[str]) -> ErrorCounts:
    """Levenshtein alignment with an operation breakdown.

    Full DP table — utterances are short and the breakdown is worth more than
    the memory. Substitution, deletion and insertion all cost 1.
    """
    n, m = len(ref), len(hyp)
    if n == 0:
        return ErrorCounts(insertions=m)
    if m == 0:
        return ErrorCounts(deletions=n)

    # cost[i][j] = distance between ref[:i] and hyp[:j]
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        cost[i][0] = i
    for j in range(1, m + 1):
        cost[0][j] = j

    for i in range(1, n + 1):
        ref_i = ref[i - 1]
        row, prev = cost[i], cost[i - 1]
        for j in range(1, m + 1):
            if ref_i == hyp[j - 1]:
                row[j] = prev[j - 1]
            else:
                row[j] = 1 + min(prev[j - 1], prev[j], row[j - 1])

    # Backtrace. Ties resolve toward substitution/match, which keeps the
    # breakdown stable across runs.
    subs = dels = ins = hits = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1] and cost[i][j] == cost[i - 1][j - 1]:
            hits += 1
            i, j = i - 1, j - 1
        elif i > 0 and j > 0 and cost[i][j] == cost[i - 1][j - 1] + 1:
            subs += 1
            i, j = i - 1, j - 1
        elif i > 0 and cost[i][j] == cost[i - 1][j] + 1:
            dels += 1
            i -= 1
        else:
            ins += 1
            j -= 1

    return ErrorCounts(subs, dels, ins, hits)


def word_errors(reference: str, hypothesis: str, **norm) -> ErrorCounts:
    return edit_counts(tokenize(reference, **norm), tokenize(hypothesis, **norm))


def char_errors(reference: str, hypothesis: str, **norm) -> ErrorCounts:
    return edit_counts(characters(reference, **norm), characters(hypothesis, **norm))


def wer(reference: str, hypothesis: str, **norm) -> float:
    return word_errors(reference, hypothesis, **norm).rate


def cer(reference: str, hypothesis: str, **norm) -> float:
    return char_errors(reference, hypothesis, **norm).rate


@dataclass(frozen=True)
class CorpusScore:
    """Corpus-level WER/CER.

    Aggregated as total-edits over total-reference-length, NOT the mean of
    per-utterance rates. Averaging rates over-weights short utterances and is
    the standard way to publish a wrong number.
    """

    word: ErrorCounts
    char: ErrorCounts
    utterances: int

    @property
    def wer(self) -> float:
        return self.word.rate

    @property
    def cer(self) -> float:
        return self.char.rate


def score_corpus(pairs: Iterable[tuple[str, str]], **norm) -> CorpusScore:
    """Score (reference, hypothesis) pairs."""
    word = ErrorCounts()
    char = ErrorCounts()
    count = 0
    for reference, hypothesis in pairs:
        word += word_errors(reference, hypothesis, **norm)
        char += char_errors(reference, hypothesis, **norm)
        count += 1
    return CorpusScore(word=word, char=char, utterances=count)


# --- Confidence calibration -------------------------------------------------


@dataclass(frozen=True)
class CalibrationBucket:
    low: float
    high: float
    utterances: int
    mean_confidence: float
    wer: float

    @property
    def gap(self) -> float:
        """Confidence minus measured accuracy. Positive means overconfident —
        the model claims more certainty than it earns."""
        return self.mean_confidence - (1.0 - self.wer)


def calibration_table(
    items: Iterable[tuple[str, str, float]],
    bucket_count: int = 5,
    **norm,
) -> list[CalibrationBucket]:
    """Bucket (reference, hypothesis, confidence) triples by confidence and
    report the WER in each.

    A model that cannot say "I am not sure" is not finished, however good its
    WER. If accuracy does not rise with confidence, the confidence is decorative
    and no downstream system should act on it.
    """
    items = list(items)
    buckets: list[CalibrationBucket] = []
    width = 1.0 / bucket_count

    for b in range(bucket_count):
        low, high = b * width, (b + 1) * width
        in_bucket = [
            it for it in items
            if low <= it[2] < high or (b == bucket_count - 1 and it[2] >= high)
        ]
        if not in_bucket:
            continue
        counts = ErrorCounts()
        for reference, hypothesis, _ in in_bucket:
            counts += word_errors(reference, hypothesis, **norm)
        buckets.append(
            CalibrationBucket(
                low=low,
                high=high,
                utterances=len(in_bucket),
                mean_confidence=sum(it[2] for it in in_bucket) / len(in_bucket),
                wer=counts.rate,
            )
        )
    return buckets
