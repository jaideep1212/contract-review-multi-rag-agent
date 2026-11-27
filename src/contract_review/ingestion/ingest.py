"""ingest.py - fill the vector store from the knowledge-base folders.

    python -m contract_review.ingestion.ingest                 # KB_ROOT from .env
    python -m contract_review.ingestion.ingest C:\\Vestas\\business_case_files
    python -m contract_review.ingestion.ingest --dry-run       # only show what would happen
    python -m contract_review.ingestion.ingest --force         # re-ingest every file

For every file under the root:  parse -> chunk -> embed -> vector_store (pieces 1-4).

  section      the top folder decides: legal/, manufacturing/, service/, sustainability/
               (any capitalisation). Other folders: no section from the folder, headings decide.
  what it is   manifest.yaml in the file's folder (optional, see Manifest below). Files it does
               not mention get its defaults, else technical_doc - and are listed in the report.
  incremental  a ledger remembers each file's fingerprint: unchanged files are skipped, changed
               files replaced, deleted files removed from the store - store = folders.
  failures     one bad file is reported and skipped; the run continues.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from contract_review.common.models import DocType, Section, SourceInfo, make_doc_id

__all__ = ["IngestConfig", "IngestReport", "Manifest", "ingest", "main"]

MANIFEST_NAME = "manifest.yaml"
SKIP_NAMES = {MANIFEST_NAME, "thumbs.db", "desktop.ini", ".ds_store"}
ENV_NAMES = {"root": "KB_ROOT", "asset_dir": "KB_ASSET_DIR", "ledger": "KB_LEDGER"}
DEFAULT_DOC_TYPE = DocType.TECHNICAL_DOC


# ---------- Settings ----------

@dataclass(frozen=True)
class IngestConfig:
    root: Path | None = None                              # the knowledge-base folder
    asset_dir: Path = Path(".cache/assets")               # picture/table crops, for display
    ledger: Path = Path(".cache/ingest_ledger.json")      # file fingerprints of the last run

    @classmethod
    def from_env(cls, env_file: str | Path = ".env") -> IngestConfig:
        """KB_ROOT, KB_ASSET_DIR, KB_LEDGER from .env; unset names keep their defaults."""
        from dotenv import load_dotenv
        load_dotenv(env_file, override=False)
        values = {name: Path(os.environ[var].strip()) for name, var in ENV_NAMES.items()
                  if (os.environ.get(var) or "").strip()}
        return cls(**values)


# ---------- Manifest ----------

class FileEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    doc_type: DocType | None = None
    contract_id: str | None = None
    version: int | None = None

    @field_validator("doc_type")
    @classmethod
    def _no_drafts(cls, v: DocType | None) -> DocType | None:
        if v == DocType.CONTRACT_DRAFT:
            raise ValueError("drafts are never stored in the knowledge base - review them "
                             "instead (previous drafts: use previous_version)")
        return v


class Manifest(BaseModel):
    """manifest.yaml - what the files in one folder are.

        section: service                  # optional: overrides the section from the folder
        defaults:                         # optional: for files not listed below
          doc_type: technical_doc
        files:                            # file names or patterns ("review_*.eml")
          northshore_2021.pdf: {doc_type: signed_contract, contract_id: C-2021-014}
          northshore_v2.pdf:   {doc_type: previous_version, contract_id: C-2021-014, version: 2}
    """
    model_config = ConfigDict(extra="forbid", frozen=True)

    section: Section | None = None
    defaults: FileEntry = FileEntry()
    files: dict[str, FileEntry] = {}

    @classmethod
    def load(cls, folder: Path) -> Manifest:
        path = folder / MANIFEST_NAME
        if not path.is_file():
            return cls()
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            return cls.model_validate(data)
        except (yaml.YAMLError, ValidationError) as exc:
            raise ManifestError(f"{path}: {exc}") from exc

    def entry_for(self, name: str) -> tuple[FileEntry, bool]:
        """Settings for a file: exact name first, then the first matching pattern, then the
        defaults. The bool says whether the manifest mentioned the file."""
        if name in self.files:
            return self._with_defaults(self.files[name]), True
        for pattern, entry in self.files.items():
            if fnmatch.fnmatch(name.lower(), pattern.lower()):
                return self._with_defaults(entry), True
        return self.defaults, False

    def _with_defaults(self, entry: FileEntry) -> FileEntry:
        merged = self.defaults.model_dump(exclude_none=True) | entry.model_dump(exclude_none=True)
        return FileEntry(**merged)


class ManifestError(ValueError):
    pass


def section_from_folder(relative: Path) -> Section | None:
    """legal/..., Manufacturing/..., SERVICE/... -> that section; anything else -> None."""
    if len(relative.parts) < 2:
        return None
    try:
        return Section(relative.parts[0].strip().lower())
    except ValueError:
        return None


# ---------- Report ----------

@dataclass
class IngestReport:
    ingested: list[tuple[str, int]] = field(default_factory=list)      # (file, chunks)
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)                   # deleted from disk
    failed: list[tuple[str, str]] = field(default_factory=list)        # (file, reason)
    default_type: list[str] = field(default_factory=list)              # not in any manifest
    no_section: list[str] = field(default_factory=list)                # folder gave none
    warnings: list[tuple[str, str]] = field(default_factory=list)      # (file, parse warning)
    dry_run: bool = False

    @property
    def ok(self) -> bool:
        return not self.failed

    def summary(self) -> str:
        verb = "would ingest" if self.dry_run else "ingested"
        lines = [f"{verb}: {len(self.ingested)} file(s), "
                 f"{sum(n for _, n in self.ingested)} chunk(s)",
                 f"unchanged (skipped): {len(self.unchanged)}",
                 f"removed (deleted from disk): {len(self.removed)}",
                 f"failed: {len(self.failed)}"]
        for f, reason in self.failed:
            lines.append(f"  FAILED  {f}: {reason}")
        if self.default_type:
            lines.append(f"not in a manifest ({DEFAULT_DOC_TYPE.value} or folder default): "
                         f"{len(self.default_type)}")
            lines += [f"  {f}" for f in self.default_type]
        if self.no_section:
            lines.append(f"folder gives no section (headings decide): {len(self.no_section)}")
            lines += [f"  {f}" for f in self.no_section]
        for f, w in self.warnings:
            lines.append(f"  warning  {f}: {w}")
        return "\n".join(lines)


# ---------- Ingestion ----------

def ingest(root: str | Path, *, store, embedder, config: IngestConfig | None = None,
           parse_config=None, chunk_config=None, force: bool = False,
           dry_run: bool = False) -> IngestReport:
    """Bring the vector store in line with the files under `root`."""
    from contract_review.pipeline.chunk import chunk, new_run_id
    from contract_review.pipeline.parse import ParseConfig, ParseError

    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"knowledge-base folder not found: {root}")
    cfg = config or IngestConfig()
    parse_config = parse_config or ParseConfig()
    if parse_config.asset_dir is None:
        from dataclasses import replace
        parse_config = replace(parse_config, asset_dir=cfg.asset_dir)
    ledger = _Ledger(cfg.ledger, root)
    report = IngestReport(dry_run=dry_run)
    run_id = new_run_id()
    manifests: dict[Path, Manifest] = {}
    seen: set[str] = set()

    for path in _files(root):
        rel = path.relative_to(root)
        source_file = rel.as_posix()
        seen.add(source_file)
        try:
            folder = path.parent
            if folder not in manifests:
                manifests[folder] = Manifest.load(folder)
            manifest = manifests[folder]
        except ManifestError as exc:
            report.failed.append((source_file, f"bad manifest: {exc}"))
            continue

        entry, mentioned = manifest.entry_for(path.name)
        if not mentioned and manifest.defaults.doc_type is None:
            report.default_type.append(source_file)
        section = manifest.section or section_from_folder(rel)
        if section is None:
            report.no_section.append(source_file)

        fingerprint = _fingerprint(path)
        if not force and ledger.get(source_file) == fingerprint \
                and (dry_run or store.count(make_doc_id(source_file)) > 0):
            report.unchanged.append(source_file)
            continue
        if dry_run:
            report.ingested.append((source_file, 0))
            continue

        try:
            source = SourceInfo(doc_type=entry.doc_type or DEFAULT_DOC_TYPE,
                                contract_id=entry.contract_id, version=entry.version,
                                section_hint=section)
            doc = _parse(path, source, root=root, config=parse_config)
        except (ParseError, ValidationError, ValueError) as exc:
            report.failed.append((source_file, _short(exc)))
            continue
        chunks = chunk(doc, run_id=run_id, config=chunk_config)
        stored = store.replace_documents(embedder.embed_chunks(chunks, persist=True))
        if not chunks:
            store.delete_document(doc.doc_id)               # file is now empty
        ledger.set(source_file, fingerprint)
        report.ingested.append((source_file, stored))
        report.warnings += [(source_file, w) for w in doc.warnings]

    for source_file in sorted(ledger.files() - seen):       # deleted from disk
        if not dry_run:
            store.delete_document(make_doc_id(source_file))
            ledger.remove(source_file)
        report.removed.append(source_file)

    if not dry_run:
        ledger.save()
    return report


def _parse(path, source, *, root, config):
    from contract_review.pipeline.parse import parse
    return parse(path, source, root=root, config=config)


def _files(root: Path):
    """Every document under root, sorted, without manifests, hidden and temporary files."""
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        name = path.name.lower()
        if name in SKIP_NAMES or name.startswith(("~$", ".")) or name.endswith(".tmp") \
                or any(p.startswith(".") for p in rel_parts[:-1]):
            continue
        yield path


def _fingerprint(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _short(exc: Exception) -> str:
    return " ".join(str(exc).split())[:300]


class _Ledger:
    """source_file -> fingerprint of the version last ingested, per knowledge-base root."""

    def __init__(self, path: Path, root: Path) -> None:
        self.path = Path(path)
        self.key = str(root.resolve())
        data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.is_file() else {}
        self._all: dict = data
        self._files: dict[str, str] = dict(data.get(self.key, {}))

    def get(self, source_file: str) -> str | None:
        return self._files.get(source_file)

    def set(self, source_file: str, fingerprint: str) -> None:
        self._files[source_file] = fingerprint

    def remove(self, source_file: str) -> None:
        self._files.pop(source_file, None)

    def files(self) -> set[str]:
        return set(self._files)

    def save(self) -> None:
        self._all[self.key] = self._files
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._all, indent=1, sort_keys=True), encoding="utf-8")


# ---------- Command line ----------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m contract_review.ingestion.ingest",
                                     description="Fill the vector store from the "
                                                 "knowledge-base folders.")
    parser.add_argument("root", nargs="?", help="knowledge-base folder (default: KB_ROOT)")
    parser.add_argument("--force", action="store_true", help="re-ingest unchanged files too")
    parser.add_argument("--dry-run", action="store_true", help="only show what would happen")
    parser.add_argument("--env-file", default=".env", help="settings file (default: .env)")
    args = parser.parse_args(argv)

    from contract_review.pipeline.chunk import ChunkConfig
    from contract_review.pipeline.embed import EmbedConfig, Embedder
    from contract_review.pipeline.vector_store import VectorStore, VectorStoreConfig

    cfg = IngestConfig.from_env(args.env_file)
    root = Path(args.root) if args.root else cfg.root
    if root is None:
        parser.error("give the knowledge-base folder, or set KB_ROOT in .env")

    embedder = Embedder(EmbedConfig.from_env(args.env_file))
    with VectorStore.for_embedder(VectorStoreConfig.from_env(args.env_file), embedder) as store:
        report = ingest(root, store=store, embedder=embedder, config=cfg,
                        chunk_config=ChunkConfig.from_env(args.env_file),
                        force=args.force, dry_run=args.dry_run)
        print(report.summary())
        print(f"vector store now holds {store.count()} chunk(s)")
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
