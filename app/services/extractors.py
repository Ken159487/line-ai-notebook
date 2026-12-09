from __future__ import annotations

import csv
import io
import json
import mimetypes
from collections.abc import Callable
from pathlib import Path

import fitz
from docx import Document
from openpyxl import load_workbook
from pptx import Presentation

MAX_EXTRACTED_CHARS = 80_000


def detect_mime_type(path: Path, reported: str | None = None) -> str:
    if reported and reported != "application/octet-stream":
        return reported
    guessed, _ = mimetypes.guess_type(path.name)
    return guessed or "application/octet-stream"


def extract_text(path: Path, mime_type: str) -> str:
    suffix = path.suffix.lower()
    extractor: Callable[[Path], str] | None = None
    if suffix in {".txt", ".md", ".log", ".json", ".xml", ".html", ".htm"}:
        extractor = _extract_plain
    elif suffix in {".csv", ".tsv"}:
        extractor = _extract_csv
    elif suffix == ".pdf" or mime_type == "application/pdf":
        extractor = _extract_pdf
    elif suffix == ".docx":
        extractor = _extract_docx
    elif suffix in {".xlsx", ".xlsm"}:
        extractor = _extract_xlsx
    elif suffix == ".pptx":
        extractor = _extract_pptx
    if extractor is None:
        return ""
    return _truncate(extractor(path))


def _decode_bytes(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp950", "big5"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _extract_plain(path: Path) -> str:
    text = _decode_bytes(path.read_bytes())
    if path.suffix.lower() == ".json":
        try:
            return json.dumps(json.loads(text), ensure_ascii=False, indent=2)
        except json.JSONDecodeError:
            pass
    return text


def _extract_csv(path: Path) -> str:
    text = _decode_bytes(path.read_bytes())
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    output = io.StringIO()
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    for index, row in enumerate(reader):
        output.write(" | ".join(cell.strip() for cell in row))
        output.write("\n")
        if index >= 5000:
            output.write("（後續列已省略）")
            break
    return output.getvalue()


def _extract_pdf(path: Path) -> str:
    parts: list[str] = []
    with fitz.open(path) as document:
        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text").strip()
            if text:
                parts.append(f"--- 第 {page_number} 頁 ---\n{text}")
            if sum(len(part) for part in parts) >= MAX_EXTRACTED_CHARS:
                break
    return "\n\n".join(parts)


def pdf_page_count(path: Path) -> int:
    with fitz.open(path) as document:
        return document.page_count


def render_pdf_pages(path: Path, folder: Path, max_pages: int, zoom: float = 2.0) -> list[Path]:
    """r154: the first pages of a PDF as PNG images, for a scanned PDF that
    has no text to extract (on 11/21 two were saved with only their file
    name: neither model takes a PDF itself)."""

    pages: list[Path] = []
    with fitz.open(path) as document:
        for index, page in enumerate(document):
            if index >= max_pages:
                break
            target = folder / f"page-{index + 1}.png"
            page.get_pixmap(matrix=fitz.Matrix(zoom, zoom)).save(target)
            pages.append(target)
    return pages


def _extract_docx(path: Path) -> str:
    document = Document(path)
    parts = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
    for table in document.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n".join(parts)


def _extract_xlsx(path: Path) -> str:
    workbook = load_workbook(path, read_only=True, data_only=True)
    parts: list[str] = []
    cell_count = 0
    try:
        for sheet in workbook.worksheets[:20]:
            parts.append(f"--- 工作表：{sheet.title} ---")
            for row in sheet.iter_rows(values_only=True):
                values = ["" if value is None else str(value) for value in row]
                if any(values):
                    parts.append(" | ".join(values))
                cell_count += len(values)
                if cell_count >= 20_000:
                    parts.append("（後續儲存格已省略）")
                    return "\n".join(parts)
    finally:
        workbook.close()
    return "\n".join(parts)


def _extract_pptx(path: Path) -> str:
    presentation = Presentation(path)
    parts: list[str] = []
    for index, slide in enumerate(presentation.slides, start=1):
        slide_text: list[str] = []
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text.strip():
                slide_text.append(shape.text.strip())
        if slide_text:
            parts.append(f"--- 投影片 {index} ---\n" + "\n".join(slide_text))
    return "\n\n".join(parts)


def _truncate(text: str) -> str:
    text = text.strip()
    if len(text) <= MAX_EXTRACTED_CHARS:
        return text
    return text[:MAX_EXTRACTED_CHARS] + "\n（擷取內容已截短）"
