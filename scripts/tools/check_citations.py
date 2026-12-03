"""Check that the works cited by mteb exist and are cited correctly.

Every task, benchmark and model may cite using a BibTeX. A
citation that does not resolve to the work it claims - to prevent
fabricated citations from AI usage, draft, or similarly incorrect citations
this CI test checks that the cited work exists and is cited correctly.
See original issue: https://github.com/embeddings-benchmark/mteb/issues/5471.

The entries are checked with [refaudit](https://pypi.org/project/refaudit/),
which looks each one up by DOI, arXiv id or title in Crossref, DataCite, arXiv,
DBLP and OpenAlex.

Run it with `make citation-check`, or directly:

    python -m scripts.tools.check_citations [--recheck-days 3650] [--only-new]

Results are cached in `citation_cache.json`, which is checked into the repository:
an entry checked less than `--recheck-days` days ago is not looked up again, so a
run normally only checks the citations that were added since. The script updates
that file, so commit it together with your citation.

Pull requests run with `--only-new`: they look up only the citations missing from
the cache, i.e. the ones they add or change, and never re-check the others. Title
lookups are flaky, so re-checking every citation on a PR fails it on citations it
never touched. Expired entries are re-checked on main, which saves the refreshed
cache.

Citations that cannot be verified but are correct - a workshop paper with no DOI,
a dataset card, a thesis - are listed in `citation_allowlist.json` with the reason
they are accepted. The list is meant to shrink: when you fix a citation, remove
its key.

An entry that nothing could confirm either way is reported as UNVERIFIED and fails
the run: an entry no source can stand behind is the kind this check exists to catch.
Usually it has no DOI or arXiv id, so it can only be looked up by title; giving it
one is the fix.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

from refaudit import Cache, Checker, Verdict, default_resolvers, parse_string
from tqdm.auto import tqdm

import mteb

if TYPE_CHECKING:
    from refaudit import Entry

CACHE_PATH = Path(__file__).parent / "citation_cache.json"
ALLOWLIST_PATH = Path(__file__).parent / "citation_allowlist.json"

CONTACT_EMAIL = os.environ.get("MTEB_CONTACT_EMAIL", "kenneth.enevoldsen@cas.au.dk")
"""Crossref, DataCite and OpenAlex give identified callers a more reliable request pool."""

FLUSH_EVERY = 25
"""A full run takes a while; keep what it has found so far so it can be resumed."""


def citations() -> dict[str, tuple[Entry, set[str]]]:
    """Every distinct BibTeX entry in the library, with the names citing it.

    A task, benchmark or model may cite several works in one string; each entry in
    it is checked on its own.
    """
    cited_works: list[tuple[str, str | None]] = [
        (
            task.metadata.name,
            task.metadata.bibtex_citation
            if isinstance(task.metadata.bibtex_citation, str)
            else None,
        )
        for task in mteb.get_tasks(
            exclude_superseded=False, exclude_aggregate=False, exclude_beta=False
        )
    ]
    cited_works += [
        (benchmark.name, benchmark.citation) for benchmark in mteb.get_benchmarks()
    ]
    cited_works += [(model.name, model.citation) for model in mteb.get_model_metas()]

    entries: dict[str, tuple[Entry, set[str]]] = {}
    for name, bibtex in cited_works:
        for entry in parse_string(bibtex or ""):
            _, cited_by = entries.setdefault(entry.key, (entry, set()))
            cited_by.add(name)
    return entries


def flush(cache: Cache) -> None:
    """Write the cache, laid out the way the `pretty-format-json` pre-commit hook does.

    refaudit writes the whole cache on a single line, so every update showed up in
    the diff as one changed line that could not be reviewed.
    """
    cache.flush()
    if not CACHE_PATH.exists():
        return
    data = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    data["entries"] = dict(sorted(data["entries"].items()))
    tmp = CACHE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=4) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(CACHE_PATH)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recheck-days",
        type=float,
        default=30.0,
        help="look a citation up again once its cached result is this old (default: 30)",
    )
    parser.add_argument(
        "--only-new",
        action="store_true",
        help="only look up citations that are not in the cache yet, and trust the "
        "cached result for the rest however old it is; used on pull requests so they "
        "only check the citations they add or change",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="citations to check at a time (default: 4)",
    )
    args = parser.parse_args()

    entries = citations()
    allowlist = json.loads(ALLOWLIST_PATH.read_text(encoding="utf-8"))
    to_check = [entry for key, (entry, _) in entries.items() if key not in allowlist]

    # refaudit never expires a cached result when the ttl is 0
    cache = Cache(CACHE_PATH, ttl_days=0 if args.only_new else args.recheck_days)
    checker = Checker(default_resolvers(CONTACT_EMAIL), cache=cache)
    print(
        f"checking {len(to_check)} citations "
        f"({len(entries) - len(to_check)} allowlisted), this can take a while",
        flush=True,
    )

    results = []
    for result in tqdm(
        checker.check_all(to_check, workers=args.workers),
        total=len(to_check),
        desc="Checking citations",
    ):
        results.append(result)
        if len(results) % FLUSH_EVERY == 0:
            flush(cache)
    flush(cache)

    print(
        "\n"
        + ", ".join(
            f"{verdict.value}: {n}"
            for verdict, n in Counter(r.verdict for r in results).most_common()
        )
    )

    # SKIPPED is refaudit abstaining on an entry with nothing to look up
    findings = sorted(
        (
            r
            for r in results
            if r.verdict.is_finding
            or r.verdict in {Verdict.SKIPPED, Verdict.UNVERIFIED}
        ),
        key=lambda r: (r.verdict.value, r.key),
    )
    for result in findings:
        cited_by = ", ".join(sorted(entries[result.key][1])[:3])
        print(
            f"\n{result.key} [{result.verdict.value}] cited by {cited_by}"
            f"\n  cited: {result.entry_title}"
            f"\n  found: {result.found_title or '-'} ({result.source})"
            f"\n  {result.note}"
        )

    if not findings:
        print("\nevery citation checks out")
        return 0

    unverified = sum(1 for r in findings if r.verdict is Verdict.UNVERIFIED)
    print(f"\n{len(findings)} citations did not check out.")
    if unverified:
        print(
            f"{unverified} of them are UNVERIFIED: nothing could confirm them either way. "
            "Giving the entry a doi or an arXiv eprint is usually enough, since that is "
            "looked up directly instead of by title."
        )
    print(
        "Please check them against the original publication - a dataset usually states "
        "how it wants to be cited on its landing page or in its README. If a work is "
        "cited correctly but is simply not indexed by any of the sources, add its key to "
        f"{ALLOWLIST_PATH.name} with the reason."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
