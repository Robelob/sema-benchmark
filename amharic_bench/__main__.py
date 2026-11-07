"""amharic-bench: rebuild the test sets and score transcripts against them.

    amharic-bench fetch leyu-test2 --out data
    amharic-bench score data/leyu-test2/manifest.jsonl my-model.jsonl
    amharic-bench normalize "ሠላም ነው።"
"""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    # Windows consoles cannot print Ethiopic in their default code page.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except AttributeError:
            pass
    command, rest = (argv[0], argv[1:]) if argv else ("", [])
    if command == "fetch":
        from .fetch import main as run
    elif command == "score":
        from .score import main as run
    elif command == "normalize":
        from .normalize import normalize, tokenize

        text = " ".join(rest)
        print(normalize(text))
        print(" ".join(tokenize(text)), "   (as scored)")
        return 0
    else:
        print(__doc__.strip())
        return 0 if command in ("", "-h", "--help") else 2
    return run(rest)


if __name__ == "__main__":
    sys.exit(main())
