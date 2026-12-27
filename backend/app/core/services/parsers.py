from __future__ import annotations

import logging
import os
import re
import shutil
from pathlib import Path
from typing import Optional

from ..models.domain import ParsedSection

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".txt",
    ".md",
    ".markdown",
    ".docx",
    ".png",
    ".jpg",
    ".jpeg",
    ".tiff",
    ".tif",
    ".bmp",
    ".webp",
}

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"}


def sanitize_filename(filename: str) -> str:
    """Strip directory components and unsafe characters to prevent path traversal."""
    base = Path(filename or "document").name
    cleaned = re.sub(r"[^A-Za-z0-9._\- ]+", "_", base).strip()
    return cleaned or "document"


def resolve_tesseract_cmd(configured_path: Optional[str] = None) -> Optional[str]:
    """Cross-platform Tesseract lookup. Returns executable path or None."""
    if configured_path and os.path.isfile(configured_path):
        return configured_path
    found = shutil.which("tesseract")
    if found:
        return found
    windows_default = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.name == "nt" and os.path.isfile(windows_default):
        return windows_default
    return None


def is_ocr_available(configured_path: Optional[str] = None) -> bool:
    return resolve_tesseract_cmd(configured_path) is not None


def _table_to_markdown(table: list[list[Optional[str]]]) -> str:
    """Convert an extracted table matrix into readable Markdown rows."""
    cleaned_rows: list[list[str]] = []
    for row in table:
        if not row:
            continue
        cells = [(cell or "").replace("\n", " ").strip() for cell in row]
        if any(cells):
            cleaned_rows.append(cells)
    if not cleaned_rows:
        return ""
    header = cleaned_rows[0]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in cleaned_rows[1:]:
        padded = row + [""] * max(0, len(header) - len(row))
        lines.append("| " + " | ".join(padded[: len(header)]) + " |")
    return "\n".join(lines)


def _detect_heading(text: str) -> str:
    """Best-effort heading detection for the first short standalone line of a section."""
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        md_match = re.match(r"^#{1,6}\s+(.+)$", stripped)
        if md_match:
            return md_match.group(1).strip()[:120]
        if 3 <= len(stripped) <= 90 and not stripped.endswith((".", "!", "?", ";", ",")):
            words = stripped.split()
            if len(words) <= 12 and (
                stripped.isupper()
                or stripped.istitle()
                or re.match(r"^\d+(\.\d+)*\s+[A-Z]", stripped)
            ):
                return stripped
        break
    return ""


def parse_pdf(file_path: Path) -> list[ParsedSection]:
    """Extract text and tables from a PDF using pdfplumber, falling back to pypdf."""
    sections: list[ParsedSection] = []
    try:
        import pdfplumber

        with pdfplumber.open(str(file_path)) as pdf:
            for page_idx, page in enumerate(pdf.pages, start=1):
                page_text = (page.extract_text() or "").strip()
                if page_text:
                    sections.append(
                        ParsedSection(
                            text=page_text,
                            page=page_idx,
                            section_title=_detect_heading(page_text),
                            content_type="text",
                        )
                    )
                for table in page.extract_tables() or []:
                    md_table = _table_to_markdown(table)
                    if md_table:
                        sections.append(
                            ParsedSection(
                                text=md_table,
                                page=page_idx,
                                section_title=f"Table (Page {page_idx})",
                                content_type="table",
                            )
                        )
        if sections:
            return sections
    except Exception as exc:
        logger.warning("pdfplumber failed for %s (%s); falling back to pypdf.", file_path.name, exc)

    from pypdf import PdfReader

    reader = PdfReader(str(file_path))
    for page_idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            sections.append(
                ParsedSection(
                    text=text,
                    page=page_idx,
                    section_title=_detect_heading(text),
                    content_type="text",
                )
            )
    return sections


def parse_text_file(file_path: Path) -> list[ParsedSection]:
    """Extract structured sections from .txt or .md files with heading awareness."""
    raw = file_path.read_bytes()
    text = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        text = raw.decode("utf-8", errors="replace")

    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []

    is_markdown = file_path.suffix.lower() in {".md", ".markdown"}
    if not is_markdown:
        return [
            ParsedSection(
                text=text,
                page=1,
                section_title=_detect_heading(text),
                content_type="text",
            )
        ]

    # Split Markdown documents by top-level/second-level headings to preserve section context.
    parts = re.split(r"(?m)(?=^#{1,3}\s+)", text)
    sections: list[ParsedSection] = []
    for idx, part in enumerate(parts, start=1):
        cleaned = part.strip()
        if not cleaned:
            continue
        sections.append(
            ParsedSection(
                text=cleaned,
                page=idx,
                section_title=_detect_heading(cleaned),
                content_type="text",
            )
        )
    return sections


def parse_docx(file_path: Path) -> list[ParsedSection]:
    """Extract paragraphs and tables from .docx files preserving heading context."""
    from docx import Document as DocxDocument

    doc = DocxDocument(str(file_path))
    sections: list[ParsedSection] = []
    current_heading = ""
    buffer: list[str] = []
    section_idx = 1

    def _flush() -> None:
        nonlocal section_idx, buffer
        body = "\n".join(buffer).strip()
        if body:
            sections.append(
                ParsedSection(
                    text=body,
                    page=section_idx,
                    section_title=current_heading,
                    content_type="text",
                )
            )
            section_idx += 1
        buffer = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style_name = (para.style.name if para.style else "") or ""
        if style_name.lower().startswith("heading"):
            _flush()
            current_heading = text[:120]
        else:
            buffer.append(text)
    _flush()

    for table_idx, table in enumerate(doc.tables, start=1):
        rows = [[cell.text for cell in row.cells] for row in table.rows]
        md_table = _table_to_markdown(rows)
        if md_table:
            sections.append(
                ParsedSection(
                    text=md_table,
                    page=max(1, section_idx - 1),
                    section_title=f"Table {table_idx}",
                    content_type="table",
                )
            )
    return sections


def parse_image(file_path: Path, tesseract_cmd: Optional[str] = None) -> list[ParsedSection]:
    """Extract text from an image via Tesseract OCR with cross-platform binary resolution."""
    resolved = resolve_tesseract_cmd(tesseract_cmd)
    if not resolved:
        raise RuntimeError(
            "Tesseract OCR binary was not found on this system. Install Tesseract or set TESSERACT_CMD."
        )
    import pytesseract
    from PIL import Image

    pytesseract.pytesseract.tesseract_cmd = resolved
    with Image.open(file_path) as image:
        text = pytesseract.image_to_string(image).strip()
    if not text:
        return []
    return [
        ParsedSection(
            text=text,
            page=1,
            section_title=_detect_heading(text),
            content_type="ocr",
        )
    ]


def parse_document(file_path: Path, tesseract_cmd: Optional[str] = None) -> list[ParsedSection]:
    """Dispatch document parsing by file extension."""
    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    if ext == ".pdf":
        return parse_pdf(file_path)
    if ext in {".txt", ".md", ".markdown"}:
        return parse_text_file(file_path)
    if ext == ".docx":
        return parse_docx(file_path)
    if ext in IMAGE_EXTENSIONS:
        return parse_image(file_path, tesseract_cmd=tesseract_cmd)
    raise ValueError(f"Unsupported file type '{ext}'.")
