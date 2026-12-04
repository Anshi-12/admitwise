"""Pre-run the demo questions so the recorded demo is instant.

    python -m rag.warm_cache                 # questions from app/demo_questions.txt
"""
from __future__ import annotations

import sys

from . import config, get_assistant

DEMO_FILE = config.REPO_ROOT / "app" / "demo_questions.txt"


def main() -> int:
    if not DEMO_FILE.exists():
        print(f"Missing {DEMO_FILE}")
        return 1
    a = get_assistant(use_cache=False)
    for line in DEMO_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        country, _, q = line.partition("|") if "|" in line else ("", "", line)
        country = country.strip() or None
        cached = a.cache.get(a.cache.key("ask", q.strip(), country, None))
        if cached and not cached.get("abstained"):
            print(f"- {q.strip()}  ->  already cached, skipping")
            continue
        ans = a.ask(q.strip(), country=country)
        print(f"- {q.strip()}  ->  {'ABSTAIN' if ans.abstained else f'{len(ans.citations)} citations'}")
    print(f"Cache saved to {config.ANSWER_CACHE_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
