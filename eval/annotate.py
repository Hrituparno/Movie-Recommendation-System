"""Turn a Markdown report (stdin) into a GitHub Actions annotation, so results
are readable on the public run page without signing in.

    python -m eval.run_eval ... | python -m eval.annotate "Offline eval"
"""

from __future__ import annotations

import sys


def escape(text: str) -> str:
    return text.replace("%", "%25").replace("\r", "").replace("\n", "%0A")


def main() -> None:
    title = sys.argv[1] if len(sys.argv) > 1 else "Report"
    level = sys.argv[2] if len(sys.argv) > 2 else "notice"
    body = sys.stdin.read().strip()
    # keep the tables and code blocks, drop blank-line noise; annotations cap ~64 KB
    lines = [ln for ln in body.splitlines() if ln.strip()][:80]
    print(f"::{level} title={title}::{escape(chr(10).join(lines))}")


if __name__ == "__main__":
    main()
