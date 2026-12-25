"""Regression tests for knowledge base chunkers."""

import pytest

from astrbot.core.knowledge_base.chunking.fixed_size import FixedSizeChunker
from astrbot.core.knowledge_base.chunking.markdown import MarkdownChunker
from astrbot.core.knowledge_base.chunking.recursive import RecursiveCharacterChunker


@pytest.mark.asyncio
async def test_fixed_size_chunker_stops_after_covering_the_input() -> None:
    chunker = FixedSizeChunker(chunk_size=5, chunk_overlap=3)

    assert await chunker.chunk("abcde") == ["abcde"]
    assert await chunker.chunk("abcdefgh") == ["abcde", "cdefg", "efgh"]


@pytest.mark.asyncio
async def test_markdown_chunker_heading_merge_depth_and_overlap():
    # Nested heading-only sections do not duplicate ancestors (#11798)
    assert await MarkdownChunker(chunk_size=1024).chunk(
        "# 配装推荐\n\n## 武器\n\n### 主武器\n\n正文\n"
    ) == ["# 配装推荐\n\n## 武器\n\n### 主武器\n正文"]
    assert await MarkdownChunker(chunk_size=1024).chunk(
        "# A\n\nintro\n\n## A\n\n### C\n\ntext\n"
    ) == ["# A\nintro", "A\n\n## A\n\n### C\ntext"]

    # Headings deeper than max_heading_depth stay in parent body (#10938)
    assert await MarkdownChunker(chunk_size=1024, max_heading_depth=2).chunk(
        "# Top\n\n## Sub\n\n### Deep\n\ndetails\n"
    ) == ["# Top\n\n## Sub\n### Deep\n\ndetails"]

    # Long ancestor heading scales overlap instead of raising ValueError (#9998)
    chunks = await MarkdownChunker(chunk_size=256, chunk_overlap=100).chunk(
        f"# {'A' * 200}\n\n## Child\n" + "B" * 600
    )
    assert chunks


@pytest.mark.asyncio
async def test_markdown_chunker_keeps_fence_with_info_string_inside_code() -> None:
    example = "# Example\n```markdown\n```python\n# code comment\nprint(1)\n```"
    following = "# Next section\nMore text"

    chunks = await MarkdownChunker().chunk(f"{example}\n\n{following}")

    assert chunks == [example, following]


@pytest.mark.asyncio
async def test_markdown_table_chunks_repeat_header_without_partial_rows() -> None:
    header = "| 名称 | 类型 |\n| :--- | ---: |"
    rows = [f"| 武器{i} | 双手剑 |" for i in range(10)]
    table = "\n".join([header, *rows])
    text = f"# 装备\n介绍\n\n## 武器\n说明\n\n{table}\n\n补充说明"
    chunks = await MarkdownChunker(chunk_size=65, chunk_overlap=20).chunk(text)

    assert chunks[:2] == ["# 装备\n介绍", "装备\n\n## 武器\n说明"]
    assert chunks[-1] == "... 装备\n\n补充说明"
    assert all(len(chunk) <= 65 for chunk in chunks)
    prefix = f"... 装备\n\n{header}\n"
    recovered = []
    for chunk in chunks[2:-1]:
        assert chunk.startswith(prefix)
        recovered.extend(chunk.removeprefix(prefix).splitlines())
    assert recovered == rows


@pytest.mark.asyncio
async def test_markdown_table_without_heading_keeps_oversized_row() -> None:
    header = "名称 | 内容\n--- | ---"
    rows = ["甲 | 简介", "乙 | " + "长" * 100, "丙 | 结尾"]
    chunks = await MarkdownChunker().chunk(
        "\n".join([header, *rows]), chunk_size=40, chunk_overlap=10
    )
    assert chunks == [f"{header}\n{row}" for row in rows]


@pytest.mark.asyncio
async def test_markdown_ignores_table_syntax_in_fences_and_plain_text() -> None:
    text = (
        "~~~md\n| a | b |\n| --- | --- |\n" + "| x | y |\n" * 8 + "~~~\n\na | b\n---\n"
    )
    options = {"chunk_size": 40, "chunk_overlap": 10}
    assert await MarkdownChunker().chunk(text, **options) == (
        await RecursiveCharacterChunker().chunk(text, **options)
    )


@pytest.mark.asyncio
async def test_recursive_chunker_overlap_stays_within_chunk_size():
    text = "\n\n".join(f"p{i}-" + "a" * 35 for i in range(6))
    chunks = await RecursiveCharacterChunker(chunk_size=50, chunk_overlap=20).chunk(
        text
    )

    assert len(chunks) > 1
    assert all(len(c) <= 50 for c in chunks)
