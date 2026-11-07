"""Score a model's transcripts against a test set.

    amharic-bench score data/leyu-test2/manifest.jsonl my-model.jsonl

The references are a manifest written by `amharic-bench fetch`: JSONL, one
utterance per line, with at least "id" and "text". The transcripts can be:

  * JSONL, one per line: {"id": "...", "text": "..."}
  * CSV with a header that has "id" and "hypothesis" (or "text") columns
  * TSV, no header: id <TAB> text

A test-set utterance with no transcript counts as an empty transcript: every
word of it is an error. Skipping it would flatter the model.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from .metrics import char_errors, score_corpus, word_errors


def read_references(path: Path) -> dict[str, str]:
    refs: dict[str, str] = {}
    with path.open(encoding="utf-8-sig") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row["id"] in refs:
                raise ValueError(f"{path}:{n}: duplicate id {row['id']!r}")
            refs[row["id"]] = row["text"]
    return refs


def read_hypotheses(path: Path) -> dict[str, str]:
    suffix = path.suffix.lower()
    hyps: dict[str, str] = {}
    with path.open(encoding="utf-8-sig", newline="") as fh:
        if suffix == ".csv":
            reader = csv.DictReader(fh)
            column = "hypothesis" if "hypothesis" in (reader.fieldnames or []) else "text"
            rows = ((r["id"], r[column]) for r in reader)
        elif suffix in (".tsv", ".txt"):
            rows = (line.rstrip("\r\n").split("\t", 1) for line in fh if line.strip())
            rows = ((r[0], r[1] if len(r) > 1 else "") for r in rows)
        else:
            rows = ((r["id"], r["text"]) for r in map(json.loads, filter(str.strip, fh)))
        for uid, text in rows:
            if uid in hyps:
                raise ValueError(f"{path}: duplicate id {uid!r}")
            hyps[uid] = text or ""
    return hyps


def score_files(references: Path, hypotheses: Path) -> dict:
    refs = read_references(references)
    hyps = read_hypotheses(hypotheses)
    missing = [uid for uid in refs if uid not in hyps]
    extra = [uid for uid in hyps if uid not in refs]
    pairs = [(refs[uid], hyps.get(uid, "")) for uid in refs]
    total = score_corpus(pairs)
    return {
        "references": str(references),
        "hypotheses": str(hypotheses),
        "utterances": total.utterances,
        "wer": total.wer,
        "cer": total.cer,
        "words": {"substitutions": total.word.substitutions, "deletions": total.word.deletions,
                  "insertions": total.word.insertions, "reference": total.word.ref_len},
        "characters": {"substitutions": total.char.substitutions, "deletions": total.char.deletions,
                       "insertions": total.char.insertions, "reference": total.char.ref_len},
        "missing": missing,
        "ignored": extra,
    }


def per_utterance(references: Path, hypotheses: Path, out: Path) -> None:
    refs = read_references(references)
    hyps = read_hypotheses(hypotheses)
    with out.open("w", encoding="utf-8-sig", newline="") as fh:   # utf-8-sig: Excel reads Ethiopic
        writer = csv.writer(fh)
        writer.writerow(["id", "reference", "hypothesis", "wer", "cer"])
        for uid, ref in refs.items():
            hyp = hyps.get(uid, "")
            writer.writerow([uid, ref, hyp, f"{word_errors(ref, hyp).rate:.4f}",
                             f"{char_errors(ref, hyp).rate:.4f}"])


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="amharic-bench score", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("references", type=Path, help="a test set's manifest.jsonl")
    parser.add_argument("hypotheses", type=Path, help="your model's transcripts")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    parser.add_argument("--csv", type=Path, help="also write per-utterance scores here")
    args = parser.parse_args(argv)

    result = score_files(args.references, args.hypotheses)
    if args.csv:
        per_utterance(args.references, args.hypotheses, args.csv)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"{result['utterances']} utterances   "
              f"WER {result['wer']:.1%}   CER {result['cer']:.1%}")
        if result["missing"]:
            print(f"  {len(result['missing'])} had no transcript and scored as empty, "
                  f"e.g. {result['missing'][0]}")
        if result["ignored"]:
            print(f"  {len(result['ignored'])} transcripts matched no test-set id and were "
                  f"ignored, e.g. {result['ignored'][0]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
