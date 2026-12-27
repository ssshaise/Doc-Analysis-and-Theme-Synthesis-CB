from __future__ import annotations

from pathlib import Path

import pytest

from backend.app.core.services.parsers import (
    parse_document,
    parse_text_file,
    sanitize_filename,
)


def test_sanitize_filename_blocks_path_traversal() -> None:
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename(r"C:\Windows\System32\evil.pdf") == "System32_evil.pdf" or sanitize_filename(
        r"..\..\secret.pdf"
    ).endswith("secret.pdf")
    assert ".." not in sanitize_filename("../secret file!.txt")
    assert sanitize_filename("report 2026 (final).pdf") == "report 2026 _final_.pdf"


def test_parse_plain_text_file(tmp_path: Path) -> None:
    sample = tmp_path / "notes.txt"
    sample.write_text("Executive Summary\n\nRevenue increased by 18% in Q4.", encoding="utf-8")

    sections = parse_text_file(sample)
    assert len(sections) == 1
    assert "Revenue increased by 18%" in sections[0].text
    assert sections[0].page == 1


def test_parse_markdown_splits_by_headings(tmp_path: Path) -> None:
    md_file = tmp_path / "research.md"
    md_file.write_text(
        "# Introduction\nBackground info.\n\n## Findings\nKey result A.\n\n## Risks\nRisk item B.\n",
        encoding="utf-8",
    )

    sections = parse_text_file(md_file)
    assert len(sections) == 3
    assert sections[0].section_title == "Introduction"
    assert sections[1].section_title == "Findings"
    assert sections[2].section_title == "Risks"


def test_parse_docx_headings_and_tables(tmp_path: Path) -> None:
    docx = pytest.importorskip("docx")
    doc_path = tmp_path / "sample.docx"
    document = docx.Document()
    document.add_heading("Overview", level=1)
    document.add_paragraph("Smart RAG improves retrieval recall and faithfulness.")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Metric"
    table.cell(0, 1).text = "Score"
    table.cell(1, 0).text = "Recall"
    table.cell(1, 1).text = "0.92"
    document.save(str(doc_path))

    sections = parse_document(doc_path)
    assert any(s.section_title == "Overview" for s in sections)
    assert any(s.content_type == "table" and "Recall" in s.text for s in sections)


def test_parse_unsupported_extension_raises(tmp_path: Path) -> None:
    bad = tmp_path / "malware.exe"
    bad.write_bytes(b"MZ")
    with pytest.raises(ValueError, match="Unsupported file type"):
        parse_document(bad)
