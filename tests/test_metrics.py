"""Scorer tests, including the two mistakes that quietly ruin ASR benchmarks:
scoring before normalizing, and averaging per-utterance rates."""

import pytest

from amharic_bench.metrics import (
    calibration_table,
    cer,
    char_errors,
    edit_counts,
    score_corpus,
    wer,
    word_errors,
)


class TestEditCounts:
    def test_identical(self):
        c = edit_counts(["a", "b", "c"], ["a", "b", "c"])
        assert (c.errors, c.hits, c.rate) == (0, 3, 0.0)

    def test_substitution(self):
        c = edit_counts(["a", "b"], ["a", "x"])
        assert (c.substitutions, c.deletions, c.insertions) == (1, 0, 0)

    def test_deletion(self):
        c = edit_counts(["a", "b"], ["a"])
        assert (c.substitutions, c.deletions, c.insertions) == (0, 1, 0)

    def test_insertion(self):
        c = edit_counts(["a"], ["a", "b"])
        assert (c.substitutions, c.deletions, c.insertions) == (0, 0, 1)

    def test_empty_reference_counts_insertions(self):
        c = edit_counts([], ["a", "b"])
        assert (c.insertions, c.ref_len, c.rate) == (2, 0, 1.0)

    def test_empty_both(self):
        assert edit_counts([], []).rate == 0.0

    def test_empty_hypothesis_is_all_deletions(self):
        c = edit_counts(["a", "b", "c"], [])
        assert (c.deletions, c.rate) == (3, 1.0)

    def test_ref_len_is_consistent(self):
        c = edit_counts(["a", "b", "c", "d"], ["a", "x", "d"])
        assert c.ref_len == 4

    def test_counts_add(self):
        total = edit_counts(["a"], ["x"]) + edit_counts(["b"], ["b"])
        assert (total.substitutions, total.hits, total.ref_len) == (1, 1, 2)


class TestNormalizationIsNotOptional:
    """The whole point of the repo's scoring rules."""

    def test_homophone_spelling_is_not_an_error(self):
        # ሰላም vs ሠላም — same word, different letter. WER must be 0.
        assert wer("ሠላም ነው", "ሰላም ነው") == 0.0

    def test_punctuation_is_not_an_error(self):
        assert wer("ሰላም ነው።", "ሰላም ነው") == 0.0

    def test_a_real_error_is_still_counted(self):
        assert wer("ሰላም ነው", "ሰላም አይደለም") == pytest.approx(0.5)

    def test_normalization_can_be_disabled_to_measure_its_effect(self):
        assert wer("ሠላም", "ሰላም", homophones=False) == 1.0


class TestWerVsCer:
    def test_one_morpheme_error_destroys_a_word_but_not_the_characters(self):
        # The agglutination argument from CLAUDE.md, as an executable example.
        reference = "አልሄድኩም"
        hypothesis = "አልሄድኩኝ"
        assert wer(reference, hypothesis) == 1.0
        assert cer(reference, hypothesis) < 0.2

    def test_cer_counts_spaces(self):
        assert char_errors("ab cd", "abcd").deletions == 1


class TestCorpusAggregation:
    def test_aggregates_edits_not_rates(self):
        # Utterance 1: 1 error over 1 word. Utterance 2: 1 error over 9 words.
        # Mean of rates = 0.555; correct corpus WER = 2/10 = 0.2.
        long_ref = " ".join(["ነው"] * 9)
        long_hyp = " ".join(["ነው"] * 8 + ["አይደለም"])
        score = score_corpus([("ሰላም", "ጤና"), (long_ref, long_hyp)])
        assert score.wer == pytest.approx(0.2)
        assert score.utterances == 2

    def test_empty_corpus(self):
        score = score_corpus([])
        assert (score.wer, score.cer, score.utterances) == (0.0, 0.0, 0)

    def test_reports_both_numbers(self):
        score = score_corpus([("አልሄድኩም", "አልሄድኩኝ")])
        assert score.wer == 1.0
        assert 0.0 < score.cer < score.wer


class TestCalibration:
    def test_accuracy_tracks_confidence_when_calibrated(self):
        items = [("ሰላም ነው", "ሰላም ነው", 0.95)] * 4 + [("ሰላም ነው", "ጤና ይስጥ", 0.15)] * 4
        buckets = calibration_table(items, bucket_count=5)
        assert len(buckets) == 2
        assert buckets[0].wer > buckets[-1].wer
        assert buckets[0].low == 0.0 and buckets[-1].high == 1.0

    def test_overconfidence_shows_as_positive_gap(self):
        items = [("ሰላም ነው", "ጤና ይስጥ", 0.95)] * 3
        bucket = calibration_table(items)[0]
        assert bucket.gap == pytest.approx(0.95)

    def test_confidence_of_exactly_one_lands_in_top_bucket(self):
        buckets = calibration_table([("ሰላም", "ሰላም", 1.0)])
        assert buckets[0].utterances == 1

    def test_empty_input(self):
        assert calibration_table([]) == []
