"""Updates the available benchmarks markdown file."""

import re
from pathlib import Path
from typing import TYPE_CHECKING, cast

from prettify_list import pretty_long_list
from slugify import slugify_anchor

import mteb
from mteb.abstasks.task_metadata import _TASKTYPE2SIMPLIFIEDTASKTYPE  # noqa: PLC2701

if TYPE_CHECKING:
    from mteb.get_tasks import MTEBTasks


benchmark_entry = """
###  `{benchmark_name}` {{ .model-copy }}

{description}

??? info "Tasks"

{task_table}
"""
learn_more = "[Learn more →]({reference})"
leaderboard_link = (
    "[{benchmark_name} leaderboard →](https://leaderboard.mteb.org/benchmark/{slug})"
)

citation_admonition = """

??? quote "Citation"

{citation_chunk}

"""

citation_chunk = """
```bibtex
{bibtex_citation}
```
"""


def create_table(benchmark: mteb.Benchmark) -> str:
    """Create a markdown table of tasks in the benchmark."""
    tasks = benchmark.tasks
    tasks = cast("MTEBTasks", tasks)
    df = tasks.to_dataframe(["name", "type", "modalities", "languages"])

    # add links to task names:
    # format: http://127.0.0.1:8000/overview/available_tasks/retrieval/#treccovid
    df["name"] = df.apply(
        lambda row: (
            f"[{row['name']}](./available_tasks/{_TASKTYPE2SIMPLIFIEDTASKTYPE.get(row['type'], row['type'].lower())}.md"
            f"#{slugify_anchor(row['name'])})"
        ),
        axis=1,
    )
    df["modalities"] = df["modalities"].apply(lambda x: pretty_long_list(x))  # noqa: PLW0108
    df["languages"] = df["languages"].apply(lambda x: pretty_long_list(x))  # noqa: PLW0108

    tasks_md = df.to_markdown(index=False)

    return tasks_md


def leaderboard_slug(name: str) -> str:
    """Same rule as `slug()` in the leaderboard-frontend repository (src/lib/format.ts)."""
    return re.sub(r"[^A-Za-z0-9._~-]+", "-", name).strip("-")


def format_benchmark_entry(benchmark: mteb.Benchmark) -> str:
    description = benchmark.description or "No description available."
    if benchmark.reference:
        # add learn more link to description
        description += (
            "\n\n" + learn_more.format(reference=benchmark.reference) + "\n\n"
        )

    description += "\n\n" + leaderboard_link.format(
        benchmark_name=benchmark.name, slug=leaderboard_slug(benchmark.name)
    )

    tasks_md = create_table(benchmark)
    task_md_indented = "\n".join([f"    {line}" for line in tasks_md.split("\n")])

    entry = benchmark_entry.format(
        benchmark_name=benchmark.name,
        description=description,
        task_table=task_md_indented,
    )
    if benchmark.citation:
        citation = citation_chunk.format(bibtex_citation=benchmark.citation)
        citation = "\n".join([f"    {line}" for line in citation.split("\n")])
        entry += citation_admonition.format(citation_chunk=citation)

    return entry


header = """---
icon: lucide/square-stack
---
<!-- Workaround until https://github.com/zensical/backlog/issues/120 is implemented. -->
<style>
.md-content__button {
    display: none;
}
</style>

# Available Benchmarks

<!-- This document is auto-generated. Changes will be overwritten. Please change the generating script. -->

"""


def main(path: Path) -> None:
    benchmarks = mteb.get_benchmarks()

    benchmark_entries = ""
    for benchmark in sorted(benchmarks, key=lambda b: b.name):
        benchmark_entries += format_benchmark_entry(benchmark) + "\n"

    content = header
    new_content = content + benchmark_entries.strip()
    with path.open("w", encoding="utf-8") as f:
        f.write(new_content)


if __name__ == "__main__":
    root = Path(__file__).parent
    main(root / "available_benchmarks.md")
