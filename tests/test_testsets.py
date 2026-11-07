"""The test-set lists and the results table are well formed.

Rebuilding a test set needs the network (`amharic-bench fetch`); these
checks do not. They catch a broken list before anyone downloads gigabytes
to find out.
"""

import csv
import json
import re
from pathlib import Path

import pytest

from amharic_bench.fetch import TEST_SETS, entries

ROOT = Path(__file__).resolve().parent.parent
SIZES = {"fleurs-120": 120, "leyu-test2": 169, "waxal-test-500": 500}


@pytest.mark.parametrize("name", sorted(TEST_SETS))
class TestLists:
    def test_size(self, name):
        assert len(entries(name)) == SIZES[name]

    def test_ids_are_unique(self, name):
        ids = [e["id"] for e in entries(name)]
        assert len(set(ids)) == len(ids)

    def test_every_clip_is_pinned_to_a_commit_and_a_row(self, name):
        for e in entries(name):
            assert re.fullmatch(r"[0-9a-f]{40}", e["revision"]), e["id"]
            assert e["file"].endswith(".parquet") and e["row"] >= 0, e["id"]
            assert re.fullmatch(r"[0-9a-f]{64}", e["text_sha256"]), e["id"]

    def test_no_transcripts_are_stored(self, name):
        # The repo says where each clip is; the text comes from its source.
        for e in entries(name):
            assert "text" not in e


def test_leyu_covers_five_dialects_and_twenty_speakers():
    items = entries("leyu-test2")
    assert {e["dialect"] for e in items} == {"addis-ababa", "gojjam", "gonder", "shewa", "wello"}
    assert len({e["speaker"] for e in items}) == 20


@pytest.fixture(scope="module")
def rows():
    with (ROOT / "results" / "results.csv").open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


class TestResults:
    def test_every_row_names_a_known_test_set(self, rows):
        assert rows and all(r["test_set"] in TEST_SETS for r in rows)

    def test_both_rates_and_speed_every_time(self, rows):
        for r in rows:
            assert float(r["wer"]) >= 0 and float(r["cer"]) >= 0 and float(r["rtf"]) > 0, r

    def test_published_hypotheses_exist_and_cover_the_set(self, rows):
        for r in rows:
            if not r["hypotheses"]:
                continue
            path = ROOT / r["hypotheses"]
            lines = path.read_text(encoding="utf-8").splitlines()
            ids = {json.loads(line)["id"] for line in lines}
            assert ids == {e["id"] for e in entries(r["test_set"])}, path
