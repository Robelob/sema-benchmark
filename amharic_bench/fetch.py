"""Rebuild a test set from its public source on Hugging Face.

    amharic-bench fetch leyu-test2 --out data

This repo holds no audio and no transcripts, only where each clip lives: the
dataset, the exact revision, the parquet file and the row. `fetch` downloads
those rows, writes the audio as it was published, and writes a manifest with
the reference transcripts. Every transcript is checked against a SHA-256
recorded when the benchmark was run, so a test set either comes out exactly
as it was scored or the command fails.

Only the row groups that hold test clips are read, not whole datasets. Audio
is written in its published format and sample rate (Leyu 8 kHz, FLEURS
16 kHz, WAXAL 48 kHz MP3); resample to what your model expects.

Needs the `fetch` extra: pip install "amharic-asr-benchmark[fetch]".
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from importlib import resources
from pathlib import Path, PurePosixPath


@dataclass(frozen=True)
class TestSet:
    name: str
    text_column: str
    strip: bool          # the reference was the source text with whitespace stripped
    style: str
    licence: str
    about: str


TEST_SETS = {
    t.name: t for t in (
        TestSet("fleurs-120", "transcription", False, "read",
                "CC-BY-4.0 (google/fleurs)",
                "The first 120 utterances of FLEURS Amharic test: read sentences, 16 kHz."),
        TestSet("leyu-test2", "text", True, "conversational",
                "CC-BY-4.0 for four dialects; Gojjam's card states no licence (see README)",
                "169 clips, 1.9 h, of 20 people answering everyday questions in five "
                "regional accents, phone audio at 8 kHz. Held out from training by "
                "speaker and by script."),
        TestSet("waxal-test-500", "transcription", True, "read",
                "CC-BY-SA-4.0 (Amharic in google/WaxalNLP, from Digital Umuganda)",
                "The first 500 clips of WAXAL's published Amharic test split."),
    )
}


def entries(name: str) -> list[dict]:
    text = resources.files("amharic_bench").joinpath("testsets", f"{name}.jsonl").read_text("utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _open(repo: str, revision: str, file: str, mirrors: dict[str, Path]):
    if repo in mirrors:
        return open(mirrors[repo] / file, "rb")
    from huggingface_hub import HfFileSystem

    return HfFileSystem().open(f"datasets/{repo}@{revision}/{file}", "rb", block_size=8 << 20)


def fetch(name: str, out: Path, mirrors: dict[str, Path] | None = None) -> Path:
    """Write out/<name>/clips/* and out/<name>/manifest.jsonl. Returns the manifest."""
    import pyarrow.parquet as pq

    spec = TEST_SETS[name]
    items = entries(name)
    mirrors = mirrors or {}
    target = out / name
    (target / "clips").mkdir(parents=True, exist_ok=True)

    by_file = defaultdict(list)
    for item in items:
        by_file[(item["repo"], item["revision"], item["file"])].append(item)

    found: dict[str, dict] = {}
    for n, ((repo, revision, file), wanted) in enumerate(sorted(by_file.items()), 1):
        print(f"  [{n}/{len(by_file)}] {repo} {file} ({len(wanted)} clips)", flush=True)
        with _open(repo, revision, file, mirrors) as fh:
            pf = pq.ParquetFile(fh)
            starts, at = [], 0
            for g in range(pf.metadata.num_row_groups):
                starts.append(at)
                at += pf.metadata.row_group(g).num_rows
            groups = defaultdict(list)
            for item in wanted:
                g = max(i for i, s in enumerate(starts) if s <= item["row"])
                groups[g].append(item)
            for g, members in sorted(groups.items()):
                table = pf.read_row_group(g, columns=[spec.text_column, "audio"])
                texts = table.column(spec.text_column)
                audio = table.column("audio")
                for item in members:
                    k = item["row"] - starts[g]
                    text = texts[k].as_py() or ""
                    if spec.strip:
                        text = text.strip()
                    clip = audio[k].as_py()
                    suffix = PurePosixPath(clip.get("path") or "x.wav").suffix or ".wav"
                    path = f"clips/{item['id']}{suffix}"
                    (target / path).write_bytes(clip["bytes"])
                    found[item["id"]] = {"text": text, "audio": path}

    wrong = [i["id"] for i in items if _sha(found[i["id"]]["text"]) != i["text_sha256"]]
    if wrong:
        raise SystemExit(f"{len(wrong)} of {len(items)} transcripts differ from the ones scored, "
                         f"e.g. {wrong[0]}. The source has changed; this test set cannot be "
                         f"rebuilt exactly.")

    manifest = target / "manifest.jsonl"
    with manifest.open("w", encoding="utf-8", newline="\n") as fh:
        for item in items:
            meta = {k: v for k, v in item.items()
                    if k not in ("id", "repo", "revision", "file", "row", "text_sha256")}
            row = {"id": item["id"], "audio": found[item["id"]]["audio"],
                   "text": found[item["id"]]["text"], "style": spec.style, **meta,
                   "source": f"{item['repo']}@{item['revision'][:7]}"}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="amharic-bench fetch", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("test_set", choices=[*TEST_SETS, "all"])
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--mirror", action="append", default=[], metavar="REPO=DIR",
                        help="read REPO's files from a local copy instead of downloading")
    args = parser.parse_args(argv)

    mirrors = {}
    for m in args.mirror:
        repo, _, folder = m.partition("=")
        mirrors[repo] = Path(folder)
    names = list(TEST_SETS) if args.test_set == "all" else [args.test_set]
    for name in names:
        print(f"{name}: {TEST_SETS[name].about}")
        manifest = fetch(name, args.out, mirrors)
        print(f"  wrote {manifest}, every transcript verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
