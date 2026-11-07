"""Normalizer tests. These lock down every scoring rule in the benchmark.

If one of these changes, every benchmark number ever recorded changes with it.
"""

import pytest

from amharic_bench.normalize import (
    characters,
    ethiopic_numeral_value,
    normalize,
    tokenize,
)


class TestHomophoneFamilies:
    """The four merges named in CLAUDE.md, checked across the whole family."""

    @pytest.mark.parametrize(
        "variant, canonical",
        [
            ("ሀ", "ሀ"), ("ሃ", "ሀ"), ("ኀ", "ሀ"), ("ኃ", "ሀ"), ("ሐ", "ሀ"), ("ሓ", "ሀ"),
        ],
    )
    def test_all_six_ha_forms_collapse(self, variant, canonical):
        assert normalize(variant) == canonical

    def test_sa_family(self):
        assert normalize("ሠላም") == normalize("ሰላም")
        assert normalize("ሡ") == normalize("ሱ")

    def test_alef_family(self):
        assert normalize("ዐመት") == normalize("አመት")
        assert normalize("ዓለም") == normalize("አለም") == normalize("ኣለም")

    def test_tsadi_family(self):
        assert normalize("ፀሐይ") == normalize("ጸሐይ") == normalize("ጸሀይ")

    def test_whole_family_merges_not_just_first_order(self):
        # ሑ ሒ ሔ ሕ ሖ must land on ሁ ሂ ሄ ህ ሆ too.
        assert normalize("ሑሒሔሕሖ") == "ሁሂሄህሆ"
        assert normalize("ኁኂኄኅኆ") == "ሁሂሄህሆ"

    def test_real_word_variants_score_equal(self):
        for spelling in ["ሀገር", "ሃገር"]:
            assert normalize(spelling) == normalize("ሀገር")
        for spelling in ["አገር", "ኣገር", "ዓገር"]:
            assert normalize(spelling) == normalize("አገር")


class TestDeliberateNonMerges:
    """Distinctions we refuse to erase. Erasing these would hide model errors."""

    def test_kha_family_is_not_merged_into_ka(self):
        assert normalize("ኸ") != normalize("ከ")

    def test_labialized_g_and_q_survive(self):
        assert normalize("ጓደኛ") != normalize("ጋደኛ")
        assert normalize("ቋንቋ") == "ቋንቋ"

    def test_ha_family_and_alef_family_stay_distinct(self):
        # /h/ vs /ʔ/ is a real contrast: ሆነ ("became") is not አነ.
        # Cost: ሀገር ~ አገር counts as an error. Documented in normalize.py.
        assert normalize("ሆነ") != normalize("ኦነ")
        assert normalize("ሀገር") != normalize("አገር")

    def test_number_words_are_not_converted_to_digits(self):
        assert normalize("ሰላሳ") == "ሰላሳ"


class TestArchaicLabialized:
    def test_archaic_labialized_merge_to_kwa(self):
        assert normalize("ዀ") == normalize("ኈ") == normalize("ኰ")
        assert normalize("ዃ") == normalize("ኋ") == normalize("ኳ")


class TestPunctuation:
    def test_ethiopic_punctuation_becomes_a_boundary(self):
        assert tokenize("ሰላም። እንደምን ነህ፧") == ["ሰላም", "እንደምን", "ነህ"]

    def test_word_separator_splits(self):
        assert tokenize("ሰላም፡ነህ") == ["ሰላም", "ነህ"]

    def test_punctuation_never_silently_joins_words(self):
        assert tokenize("ሰላም።ነህ") == ["ሰላም", "ነህ"]

    def test_apostrophes_are_dropped_not_split(self):
        assert tokenize("don't") == ["dont"]

    def test_quotes_and_dashes(self):
        assert tokenize("«ሰላም» — ነህ") == ["ሰላም", "ነህ"]


class TestEthiopicNumerals:
    @pytest.mark.parametrize(
        "run, value",
        [
            ("፩", 1),
            ("፱", 9),
            ("፲", 10),
            ("፳", 20),
            ("፻", 100),
            ("፻፳፩", 121),
            ("፳፻", 2000),
            ("፼", 10000),
            ("፪፼፫፻", 20300),
        ],
    )
    def test_numeral_values(self, run, value):
        assert ethiopic_numeral_value(run) == value

    def test_numerals_become_ascii_digits_in_text(self):
        assert normalize("፳፩ ሰዎች") == "21 ሰዎች"


class TestLatinAndWhitespace:
    def test_latin_is_lowercased_for_code_switching(self):
        assert normalize("WiFi") == "wifi"

    def test_whitespace_is_collapsed_and_stripped(self):
        assert normalize("  ሰላም\t\n ነህ  ") == "ሰላም ነህ"

    def test_invisible_characters_are_removed(self):
        assert normalize("ሰላም\u200bነህ") == "ሰላምነህ"

    def test_nfc_normalization(self):
        assert normalize("a\u0301") == normalize("\u00e1")


class TestEdgeCases:
    def test_empty_and_whitespace_only(self):
        assert normalize("") == ""
        assert normalize("   ") == ""
        assert tokenize("") == []
        assert tokenize("።።።") == []

    def test_idempotent(self):
        for text in ["ሠላም፣ እንደምን ነህ?", "፳፩ WiFi ጓደኛ", "ዓለም ሓዲስ"]:
            once = normalize(text)
            assert normalize(once) == once

    def test_characters_keeps_spaces(self):
        assert characters("ሰላም ነህ") == ["ሰ", "ላ", "ም", " ", "ነ", "ህ"]


class TestTiersCanBeDisabled:
    """Every rule must be measurable in isolation."""

    def test_homophones_off(self):
        assert normalize("ሠላም", homophones=False) == "ሠላም"

    def test_punctuation_off_keeps_marks(self):
        assert normalize("ሰላም።", punctuation=False) == "ሰላም።"

    def test_numerals_off(self):
        assert normalize("፳፩", numerals=False) == "፳፩"

    def test_order_collapse_off_keeps_fourth_order(self):
        # ሓ still merges to the ሀ family, but stays 4th order.
        assert normalize("ሓ", order_collapse=False) == "ሃ"



class TestSpokenNumbers:
    """A number said aloud scores the same written as digits or as words.

    Brana writes "25"; a transcriber writes "ሃያ አምስት". Both heard the
    speaker right. Scored as words, every digit counted as an error - which
    put Brana 3.6 points behind a paid API on the recorded set that it was
    ahead of once the numbers were read the same way.
    """

    @pytest.mark.parametrize("words, digits", [
        ("ሃያ አምስት ብር ነው", "25 ብር ነው"),
        ("ሀያ አምስት", "25"),                          # either spelling of ha
        ("አስር", "10"),
        ("አስራ ሁለት", "12"),                          # teens: አስራ + unit
        ("ሁለት መቶ ሃምሳ", "250"),
        ("ዘጠኝ መቶ ሰማንያ ሰባት", "987"),
        ("አንድ ሺህ ዘጠኝ መቶ ሰማንያ ሰባት", "1987"),
        ("ሺ ዘጠኝ መቶ ሰማንያ ሰባት", "1987"),             # "a thousand", no "one"
        ("ሦስት ሚሊዮን", "3000000"),
    ])
    def test_number_words_read_as_their_value(self, words, digits):
        assert tokenize(words) == tokenize(digits)
        assert characters(words) == characters(digits)

    def test_a_number_said_digit_by_digit_stays_digits(self):
        # A phone number: each word is its own number, not 0912...
        said = "ስልክ ቁጥሬ ዜሮ ዘጠኝ አንድ ሁለት ሶስት አራት አምስት ስድስት ሰባት ነው"
        assert tokenize(said) == tokenize("ስልክ ቁጥሬ 0 9 1 2 3 4 5 6 7 ነው")

    def test_digits_and_words_mix(self):
        # The engine wrote one digit inside spoken words.
        assert tokenize("9 መቶ ሰማንያ ሰባት") == tokenize("ዘጠኝ መቶ ሰማንያ ሰባት")

    def test_a_wrong_number_is_still_wrong(self):
        assert tokenize("ሃያ አምስት") != tokenize("35")

    def test_words_that_only_start_like_numbers_are_left_alone(self):
        # ሰባ is seventy; ሰባት seven; አንድነት "unity" is not a number.
        assert tokenize("አንድነት ሰባራ") == ["አንድነት", "ሰባራ"]

    def test_a_prefixed_number_is_left_as_written(self):
        # በሺህ ("in the thousand") carries a preposition; reading it would
        # need morphology, and both sides are left alike.
        assert tokenize("በሺህ") == ["በሺህ"]

    def test_text_people_read_keeps_its_words(self):
        # Only scoring reads numbers. A note that says አንድ ቀን keeps it.
        assert normalize("አንድ ቀን ሃያ ሰው") == "አንድ ቀን ሀያ ሰው"
        assert normalize("ሃያ አምስት", spoken_numbers=True) == "25"
