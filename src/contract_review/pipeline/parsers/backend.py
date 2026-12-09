"""backend.py - the only module that talks to the unstructured library.

    file ──partition_file()──► list[RawElement] ──► postprocess.py (next step)

Why a separate module: unstructured's element classes and metadata change between releases.
Everything after this module works on RawElement, a small frozen record of only the fields
we use - so a new unstructured version means changing one function (_to_raw), not the
whole pipeline, and postprocess.py can be tested without unstructured installed.

Settings chosen on purpose (see PartitionConfig):
  - hi_res for PDFs and images: tables come back as HTML grids, scans are OCR'd.
  - skip_infer_table_types=[]: unstructured's default SKIPS table structure for PDFs and
    images, even in hi_res - contract tables would arrive as flat text.
  - hi_res must not silently become fast: we check the model package is installed first
    (on Windows it only installs on Python 3.12).
  - Telemetry off: unstructured otherwise reports usage statistics to its vendor.
"""
from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass, field
from pathlib import Path

# Must be set before unstructured is imported: the first ping fires at import time.
os.environ.setdefault("DO_NOT_TRACK", "true")
os.environ.setdefault("SCARF_NO_ANALYTICS", "true")
os.environ.setdefault("UNSTRUCTURED_DISABLE_NOTICE", "1")

PDF_AND_IMAGES = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".heic", ".webp"}
# Binary formats: content must match the extension (see _check_content_matches_extension).
BINARY_FORMATS = {".pdf", ".docx", ".doc", ".xlsx", ".xls", ".pptx", ".ppt", ".msg", ".odt",
                  ".epub", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".heic", ".webp"}

# How each binary format starts (its "magic bytes"). Checked by reading the file itself, so the
# result does not depend on libmagic, which is often missing on Windows.
_ZIP, _OLE = (b"PK\x03\x04",), (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1",)
SIGNATURES: dict[str, tuple[bytes, ...]] = {
    ".pdf": (b"%PDF",), ".docx": _ZIP, ".xlsx": _ZIP, ".pptx": _ZIP, ".odt": _ZIP,
    ".epub": _ZIP, ".doc": _OLE, ".xls": _OLE, ".ppt": _OLE, ".msg": _OLE,
    ".png": (b"\x89PNG\r\n\x1a\n",), ".jpg": (b"\xff\xd8\xff",), ".jpeg": (b"\xff\xd8\xff",),
    ".tif": (b"II*\x00", b"MM\x00*"), ".tiff": (b"II*\x00", b"MM\x00*"), ".bmp": (b"BM",),
}


def _starts_like(path: Path, suffix: str) -> bool:
    with path.open("rb") as f:
        head = f.read(16)
    if suffix == ".webp":
        return head[:4] == b"RIFF" and head[8:12] == b"WEBP"
    if suffix == ".heic":
        return head[4:8] == b"ftyp"
    return head.startswith(SIGNATURES[suffix])


@dataclass(frozen=True)
class PartitionConfig:
    strategy: str = "hi_res"                     # PDFs/images; office formats ignore it
    languages: tuple[str, ...] = ("eng",)        # Tesseract language codes
    hi_res_model_name: str | None = None         # None = unstructured's default layout model
    include_slide_notes: bool = True             # PowerPoint speaker notes (off by default!)
    process_attachments: bool = True             # e-mail attachments parsed too
    find_subtable: bool = True                   # Excel: several tables on one sheet
    text_layer_tables: bool = True               # PDF: table cells from the text layer


@dataclass(frozen=True)
class RawElement:
    """The parts of an unstructured element that the rest of the pipeline uses."""
    category: str                     # Title, NarrativeText, ListItem, Table, Image, Header ...
    text: str
    page: int | None = None
    depth: int | None = None          # heading depth unstructured guessed (0 = top)
    table_html: str | None = None     # Table elements: the grid as HTML (rowspan/colspan)
    table_rows: list | None = None    # PDF tables: the cells read from the text layer
    bbox: tuple[float, float, float, float] | None = None   # x0, top, x1, bottom
    page_height: float | None = None  # same units as bbox (to find header/footer bands)
    sheet: str | None = None          # Excel sheet name
    image_path: str | None = None     # saved crop (knowledge base only)
    source_file: str | None = None    # file the element came from (attachment name for mail)
    attached_to: str | None = None    # set for e-mail attachments: the e-mail's file name
    subject: str | None = None        # e-mail only
    sender: list[str] = field(default_factory=list)
    recipients: list[str] = field(default_factory=list)
    confidence: float | None = None   # layout model's confidence for this element (hi_res)


class PartitionError(RuntimeError):
    """A file could not be partitioned. The message says why and what to do."""


def partition_file(path: str | Path, config: PartitionConfig | None = None, *,
                   image_dir: str | Path | None = None) -> list[RawElement]:
    """Run unstructured on one file.

    image_dir: where hi_res saves crops of pictures and tables. Pass it for the knowledge
    base; leave it None for drafts, so nothing is written to disk.
    """
    path = Path(path)
    cfg = config or PartitionConfig()
    if not path.is_file():
        raise PartitionError(f"file not found: {path}")
    _check_hi_res_available(path, cfg)
    _check_content_matches_extension(path)

    from unstructured.partition.auto import partition  # imported late: telemetry env first

    kwargs: dict = {
        "filename": str(path),
        "strategy": cfg.strategy,
        "languages": list(cfg.languages),
        "skip_infer_table_types": [],                   # tables as grids for EVERY type
        "include_slide_notes": cfg.include_slide_notes,
        "process_attachments": cfg.process_attachments,
        "find_subtable": cfg.find_subtable,
    }
    if cfg.hi_res_model_name:
        kwargs["hi_res_model_name"] = cfg.hi_res_model_name
    if image_dir is not None and path.suffix.lower() in PDF_AND_IMAGES:
        Path(image_dir).mkdir(parents=True, exist_ok=True)
        kwargs["extract_image_block_types"] = ["Image", "Table"]
        kwargs["extract_image_block_output_dir"] = str(image_dir)

    try:
        elements = partition(**kwargs)
    except Exception as exc:                            # turn library errors into advice
        raise PartitionError(_explain(exc, path)) from exc
    raw = [_to_raw(e) for e in elements]
    if cfg.text_layer_tables and path.suffix.lower() == ".pdf":
        from .pdf_tables import attach_text_layer_tables
        raw = attach_text_layer_tables(path, raw)         # exact cells where the PDF has them
    return raw


# ---------- Checks and error messages ----------

def hi_res_available() -> bool:
    return importlib.util.find_spec("unstructured_inference") is not None


def _check_hi_res_available(path: Path, cfg: PartitionConfig) -> None:
    """unstructured quietly falls back to 'fast' when the model package is missing - for us
    that means tables lost. Fail loudly instead."""
    if cfg.strategy == "hi_res" and path.suffix.lower() in PDF_AND_IMAGES \
            and not hi_res_available():
        raise PartitionError(
            f"{path.name}: hi_res needs the 'unstructured-inference' package, which is not "
            "installed. Install unstructured[all-docs]; on Windows this works only with "
            "Python 3.12.")


def _check_content_matches_extension(path: Path) -> None:
    """unstructured picks the parser from the file CONTENT. A damaged or half-downloaded
    .docx is then silently read as plain text and its bytes indexed as content. For binary
    formats, the content must be what the extension says."""
    suffix = path.suffix.lower()
    if suffix not in BINARY_FORMATS:
        return                                       # .md, .csv, .txt ... may read as text
    if not _starts_like(path, suffix):
        raise PartitionError(
            f"{path.name}: the content is not a {suffix[1:].upper()} file (it does not start "
            "like one) - the file is damaged, incomplete or misnamed")
    from unstructured.file_utils.filetype import detect_filetype
    from unstructured.file_utils.model import FileType

    expected = FileType.from_extension(suffix)
    try:
        detected = detect_filetype(file_path=str(path))
    except Exception as exc:
        raise PartitionError(f"{path.name}: file type could not be read ({exc})") from exc
    if expected is not None and detected != expected:
        raise PartitionError(
            f"{path.name}: the content is {detected.name}, not {expected.name} - the file is "
            "damaged, incomplete or misnamed")


def _explain(exc: Exception, path: Path) -> str:
    text = f"{type(exc).__name__}: {exc}"
    lower = text.lower()
    if "huggingface" in lower or "proxyerror" in lower or "connecterror" in lower:
        hint = ("the layout model could not be downloaded - the first hi_res run needs "
                "internet access to huggingface.co, later runs are offline")
    elif "tesseract" in lower:
        hint = "Tesseract is not installed or not on PATH (check: tesseract --version)"
    elif "pdfinfo" in lower or "poppler" in lower:
        hint = "Poppler is not installed or not on PATH (check: pdftoppm -v)"
    elif "libreoffice" in lower or "soffice" in lower:
        hint = "this format is converted with LibreOffice, which is not installed"
    elif "password" in lower or "encrypt" in lower:
        hint = "the file is password-protected"
    else:
        hint = "the file may be damaged or in an unsupported format"
    return f"{path.name}: {hint} ({text[:300]})"


# ---------- unstructured element -> RawElement ----------

def _to_raw(el) -> RawElement:
    md = el.metadata
    bbox = page_height = None
    coords = getattr(md, "coordinates", None)
    if coords is not None and coords.points:
        xs = [p[0] for p in coords.points]
        ys = [p[1] for p in coords.points]
        bbox = (min(xs), min(ys), max(xs), max(ys))
        page_height = getattr(coords.system, "height", None)
    return RawElement(
        category=el.category,
        text=el.text or "",
        page=md.page_number,
        depth=md.category_depth,
        table_html=md.text_as_html,
        bbox=bbox,
        page_height=page_height,
        sheet=md.page_name,
        image_path=md.image_path,
        source_file=md.filename,
        attached_to=md.attached_to_filename,
        subject=md.subject,
        sender=list(md.sent_from or []),
        recipients=list(md.sent_to or []),
        confidence=md.detection_class_prob,
    )
