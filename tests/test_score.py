"""The score command: reading transcripts, and never flattering a model."""

import json

import pytest

from amharic_bench.score import main, read_hypotheses, score_files


@pytest.fixture
def refs(tmp_path):
    path = tmp_path / "manifest.jsonl"
    rows = [{"id": "a", "text": "ሰላም ነው።"}, {"id": "b", "text": "ሃያ አምስት ብር"}]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def write(path, text):
    path.write_text(text, encoding="utf-8")
    return path


class TestFormats:
    def test_jsonl(self, tmp_path):
        p = write(tmp_path / "h.jsonl", '{"id": "a", "text": "ሠላም ነው"}\n')
        assert read_hypotheses(p) == {"a": "ሠላም ነው"}

    def test_csv_with_a_hypothesis_column(self, tmp_path):
        p = write(tmp_path / "h.csv", "id,reference,hypothesis\na,x,ሠላም ነው\n")
        assert read_hypotheses(p) == {"a": "ሠላም ነው"}

    def test_csv_with_a_text_column(self, tmp_path):
        p = write(tmp_path / "h.csv", "id,text\na,ሠላም ነው\n")
        assert read_hypotheses(p) == {"a": "ሠላም ነው"}

    def test_tsv(self, tmp_path):
        p = write(tmp_path / "h.tsv", "a\tሠላም ነው\nb\t\n")
        assert read_hypotheses(p) == {"a": "ሠላም ነው", "b": ""}

    def test_a_byte_order_mark_is_ignored(self, tmp_path):
        p = tmp_path / "h.csv"
        p.write_text("id,hypothesis\na,ሰላም\n", encoding="utf-8-sig")
        assert read_hypotheses(p) == {"a": "ሰላም"}

    def test_duplicate_ids_are_refused(self, tmp_path):
        p = write(tmp_path / "h.tsv", "a\tx\na\ty\n")
        with pytest.raises(ValueError):
            read_hypotheses(p)


class TestScoring:
    def test_a_perfect_transcript_written_differently(self, refs, tmp_path):
        # Homophones, punctuation and a number written as digits are all right.
        hyps = write(tmp_path / "h.tsv", "a\tሠላም ነው\nb\t25 ብር\n")
        result = score_files(refs, hyps)
        assert (result["wer"], result["cer"], result["missing"]) == (0.0, 0.0, [])

    def test_a_missing_transcript_scores_as_empty(self, refs, tmp_path):
        hyps = write(tmp_path / "h.tsv", "a\tሰላም ነው\n")
        result = score_files(refs, hyps)
        assert result["missing"] == ["b"]
        assert result["words"]["deletions"] == 2       # "25 ብር", both words lost
        assert result["wer"] == pytest.approx(2 / 4)

    def test_extra_transcripts_are_ignored_and_reported(self, refs, tmp_path):
        hyps = write(tmp_path / "h.tsv", "a\tሰላም ነው\nb\t25 ብር\nzzz\tanything\n")
        result = score_files(refs, hyps)
        assert result["ignored"] == ["zzz"] and result["wer"] == 0.0

    def test_the_command_prints_both_rates(self, refs, tmp_path, capsys):
        hyps = write(tmp_path / "h.tsv", "a\tሰላም ነው\nb\t25 ብር\n")
        assert main([str(refs), str(hyps)]) == 0
        out = capsys.readouterr().out
        assert "WER 0.0%" in out and "CER 0.0%" in out

    def test_per_utterance_csv(self, refs, tmp_path):
        hyps = write(tmp_path / "h.tsv", "a\tሰላም ነው\nb\t25 ብር\n")
        out = tmp_path / "per.csv"
        main([str(refs), str(hyps), "--csv", str(out)])
        lines = out.read_text(encoding="utf-8-sig").splitlines()
        assert lines[0] == "id,reference,hypothesis,wer,cer" and len(lines) == 3
