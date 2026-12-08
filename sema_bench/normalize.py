"""Amharic (Ethiopic) text normalization.

Every number in this benchmark is scored through this module. Nothing else
cleans up text ad hoc.

Why this exists: Ethiopic has several characters that write the same Amharic
sound. Writers use them interchangeably, so a model that emits ``ሰላም`` against a
reference of ``ሠላም`` is *correct*. Scoring raw text measures orthographic
convention, not model error.

The rules are grouped into tiers so every one of them can be switched off and
its effect on a benchmark measured. Defaults are the scoring configuration.

Deliberately NOT normalized (each one hides a real distinction):
  * ኸ-family vs ከ-family  — distinct in standard Amharic orthography.
  * ሀ-family vs አ-family  — /h/ vs /ʔ/ is a real contrast (ሆነ is not አነ).
    This leaves ሀገር ~ አገር scored as an error. It is a *lexical* variant, not an
    orthographic one, and word-level variants belong in a separate table if
    the benchmark ever shows they matter.
  * ቈ (qʷ) and ጐ (gʷ)     — no archaic duplicate; ጓደኛ is not ጋደኛ.

Numbers: Ethiopic *numerals* (፴) always become ASCII digits. Number *words*
(ሰላሳ) become digits only when scoring - ``spoken_numbers``, on in
`tokenize` and `characters` - so "ሃያ አምስት" and "25" score as the same
thing heard right. Off in `normalize` itself, which also cleans text people
read: a note that says አንድ ቀን keeps its words.
"""

from __future__ import annotations

import re
import unicodedata

# --- Ethiopic syllable families -------------------------------------------
# Each family occupies 8 consecutive codepoints: ä u i a e ə o and a ʷa slot.
# Merging a family is therefore offset arithmetic, not a hand-written table.

_FAMILY_LEN = 8

# src_base -> dst_base. Same sound, different letter; writers pick either.
_FAMILY_MERGES = {
    0x1210: 0x1200,  # ሐ (ḥ)  -> ሀ (h)
    0x1280: 0x1200,  # ኀ (ḫ)  -> ሀ (h)
    0x1220: 0x1230,  # ሠ (ś)  -> ሰ (s)
    0x12D0: 0x12A0,  # ዐ (ʿ)  -> አ (ʾ)
    0x1340: 0x1338,  # ፀ (ṣ́)  -> ጸ (ṣ)   NOTE: ፀ is U+1340; U+1330 is ጰ (pʼ), a different consonant
}

# Labialized series are sparse: offsets 0, 2, 3, 4, 5 (no u-order, no o-order).
_LABIALIZED_OFFSETS = (0, 2, 3, 4, 5)

# Archaic labialized forms that have merged with kʷ in modern Amharic.
_LABIALIZED_MERGES = {
    0x1288: 0x12B0,  # ኈ (ḫʷ) -> ኰ (kʷ)
    0x12C0: 0x12B0,  # ዀ (ḫʷ) -> ኰ (kʷ)
}

# The glottal/pharyngeal families lost the ä/a vowel contrast in Amharic, so
# ሀ~ሃ and አ~ኣ are free variants. Collapse 4th order onto 1st.
_ORDER_COLLAPSE = {
    0x1203: 0x1200,  # ሃ -> ሀ
    0x12A3: 0x12A0,  # ኣ -> አ
}


def _build_homophone_table() -> dict[int, str]:
    table: dict[int, str] = {}
    for src, dst in _FAMILY_MERGES.items():
        for i in range(_FAMILY_LEN):
            table[src + i] = chr(dst + i)
    return table


def _build_labialized_table() -> dict[int, str]:
    table: dict[int, str] = {}
    for src, dst in _LABIALIZED_MERGES.items():
        for i in _LABIALIZED_OFFSETS:
            table[src + i] = chr(dst + i)
    return table


def _build_order_table() -> dict[int, str]:
    return {src: chr(dst) for src, dst in _ORDER_COLLAPSE.items()}


HOMOPHONE_TABLE = _build_homophone_table()
LABIALIZED_TABLE = _build_labialized_table()
ORDER_TABLE = _build_order_table()

# --- Punctuation -----------------------------------------------------------

ETHIOPIC_PUNCT = "\u1360\u1361\u1362\u1363\u1364\u1365\u1366\u1367\u1368"
# ፠ ፡ ። ፣ ፤ ፥ ፦ ፧ ፨
ASCII_PUNCT = r""".,!?;:"()[]{}<>/\|=+*&^%$#@~`—–-…«»“”‘’"""
_DROPPED = "'\u2019"  # apostrophes vanish rather than split Latin words

_PUNCT_TO_SPACE = {ord(c): " " for c in ETHIOPIC_PUNCT + ASCII_PUNCT}
_PUNCT_TO_SPACE.update({ord(c): None for c in _DROPPED})

_INVISIBLE = {ord(c): None for c in "\u200b\u200c\u200d\u200e\u200f\ufeff\u00ad"}

# --- Ethiopic numerals -----------------------------------------------------

_NUMERAL_VALUES = {}
for _i, _cp in enumerate(range(0x1369, 0x1372)):  # ፩..፱
    _NUMERAL_VALUES[chr(_cp)] = _i + 1
for _i, _cp in enumerate(range(0x1372, 0x137B)):  # ፲..፺
    _NUMERAL_VALUES[chr(_cp)] = (_i + 1) * 10
_NUMERAL_VALUES["\u137B"] = 100    # ፻
_NUMERAL_VALUES["\u137C"] = 10000  # ፼

_NUMERAL_RUN = re.compile("[" + "".join(_NUMERAL_VALUES) + "]+")


def ethiopic_numeral_value(run: str) -> int:
    """Value of a run of Ethiopic numerals. ``፻፳፩`` -> 121, ``፪፼፫፻`` -> 20300."""
    total = 0
    group = 0  # hundreds and above, below the next ፼
    sect = 0   # units and tens
    for ch in run:
        v = _NUMERAL_VALUES[ch]
        if v < 100:
            sect += v
        elif v == 100:
            group += (sect or 1) * 100
            sect = 0
        else:  # ፼
            base = total + group + sect
            total = (base or 1) * 10000
            group = sect = 0
    return total + group + sect


def _convert_numerals(text: str) -> str:
    return _NUMERAL_RUN.sub(lambda m: str(ethiopic_numeral_value(m.group())), text)


# --- Spoken numbers --------------------------------------------------------
#
# Number words to digits, for scoring. Keyed after the homophone and order
# merges, so ሃያ/ሀያ and ሦስት/ሶስት are one entry each - see _canonical.

_UNIT_WORDS = {"ዜሮ": 0, "አንድ": 1, "ሁለት": 2, "ሶስት": 3, "ሦስት": 3, "አራት": 4,
               "አምስት": 5, "ስድስት": 6, "ሰባት": 7, "ስምንት": 8, "ዘጠኝ": 9}
_TEN_WORDS = {"አስር": 10, "አሥር": 10, "ሃያ": 20, "ሰላሳ": 30, "ሠላሳ": 30,
              "አርባ": 40, "ሃምሳ": 50, "አምሳ": 50, "ስልሳ": 60, "ስድሳ": 60,
              "ሰባ": 70, "ሰማንያ": 80, "ሰማኒያ": 80, "ዘጠና": 90}
_TEEN_WORD = "አስራ"                    # አስራ ሁለት - twelve
_SCALE_WORDS = {"መቶ": 100, "ሺ": 1000, "ሺህ": 1000,
                "ሚሊዮን": 10**6, "ሚልዮን": 10**6, "ቢሊዮን": 10**9}


def _canonical(word: str) -> str:
    """A word as normalize() leaves it, without calling normalize()."""
    return word.translate(HOMOPHONE_TABLE).translate(LABIALIZED_TABLE).translate(ORDER_TABLE)


_UNITS = {_canonical(w): v for w, v in _UNIT_WORDS.items()}
_TENS = {_canonical(w): v for w, v in _TEN_WORDS.items()}
_TEEN = _canonical(_TEEN_WORD)
_SCALES = {_canonical(w): v for w, v in _SCALE_WORDS.items()}


def _speak_numbers(text: str) -> str:
    """Runs of number words - and digits among them - as one number each.

    Read the way Amharic builds numbers: ሃያ አምስት is 25, ዘጠኝ መቶ ሰማንያ ሰባት
    987, ሺ alone a thousand. A unit straight after a unit starts a new
    number, so a phone number said digit by digit stays digit by digit, as
    it would be written. A word with a prefix or suffix (በሺህ, አምስቱ) is
    left alone: reading it needs morphology, and both sides are left alike.
    """
    out: list[str] = []
    total = current = 0
    started = False
    last = None          # kind of the last number word: unit, ten, teen, scale

    def flush():
        nonlocal total, current, started, last
        if started:
            out.append(str(total + current))
        total = current = 0
        started = False
        last = None

    for token in text.split(" "):
        if token.isdigit() and token.isascii():
            value = int(token)
            kind = "unit" if value < 10 else "number"
        elif token in _UNITS:
            value, kind = _UNITS[token], "unit"
        elif token in _TENS:
            value, kind = _TENS[token], "ten"
        elif token == _TEEN:
            value, kind = 10, "teen"
        elif token in _SCALES:
            value, kind = _SCALES[token], "scale"
        else:
            flush()
            out.append(token)
            continue

        if kind == "unit" and value == 0:
            flush()
            out.append("0")
            continue
        if kind in ("unit", "number"):
            if last in ("unit", "number") or (last == "ten" and kind == "number"):
                flush()
            current += value
        elif kind in ("ten", "teen"):
            if last in ("unit", "ten", "teen", "number") or current % 100:
                flush()
            current += value
        else:  # a scale: መቶ multiplies what came before it, ሺ and up close a group
            if value == 100:
                current = (current or 1) * 100
            else:
                total += (current or 1) * value
                current = 0
        started = True
        last = kind
    flush()
    return " ".join(out)


# --- Public API ------------------------------------------------------------

_WHITESPACE = re.compile(r"\s+")


def normalize(
    text: str,
    *,
    homophones: bool = True,
    labialized: bool = True,
    order_collapse: bool = True,
    punctuation: bool = True,
    numerals: bool = True,
    lowercase_latin: bool = True,
    spoken_numbers: bool = False,
) -> str:
    """Canonicalize Amharic text for scoring.

    Every flag but one defaults to the scoring configuration; flip one off
    to measure what that rule is worth on a benchmark. ``spoken_numbers`` is
    off here because this also cleans text people read - `tokenize` and
    `characters`, which scoring uses, turn it on.
    """
    if not text:
        return ""

    text = unicodedata.normalize("NFC", text)
    text = text.translate(_INVISIBLE)

    if numerals:
        text = _convert_numerals(text)
    if homophones:
        text = text.translate(HOMOPHONE_TABLE)
    if labialized:
        text = text.translate(LABIALIZED_TABLE)
    if order_collapse:
        # Runs after the family merges so ሓ -> ሃ -> ሀ resolves in one pass.
        text = text.translate(ORDER_TABLE)
    if punctuation:
        text = text.translate(_PUNCT_TO_SPACE)
    if lowercase_latin:
        text = text.lower()

    text = _WHITESPACE.sub(" ", text).strip()
    if spoken_numbers and text:
        text = _speak_numbers(text)
    return text


def tokenize(text: str, **kwargs) -> list[str]:
    """Normalized whitespace tokens — the unit WER is measured in. Numbers
    said in words read as digits (``spoken_numbers``)."""
    kwargs.setdefault("spoken_numbers", True)
    normalized = normalize(text, **kwargs)
    return normalized.split() if normalized else []


def characters(text: str, **kwargs) -> list[str]:
    """Normalized characters — the unit CER is measured in. Spaces included:
    word-boundary errors are real errors. Numbers as in `tokenize`."""
    kwargs.setdefault("spoken_numbers", True)
    return list(normalize(text, **kwargs))
