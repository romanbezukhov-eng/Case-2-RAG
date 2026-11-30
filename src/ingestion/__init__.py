"""Подсистема загрузки, парсинга, чанкинга и хранения корпуса (Участник 1)."""

from src.ingestion.chunker import chunk_document
from src.ingestion.database import (
    FAISS_INDEX_FILENAME,
    FAISS_MAP_FILENAME,
    NORMATIVE_DB_FILENAME,
    create_normative_database,
    load_documents_from_db,
    load_meta_from_db,
    publish_build_atomically,
    resolve_active_build_dir,
    save_build_to_database,
    verify_database,
)
from src.ingestion.parsers import (
    DocumentParseError,
    LocationTracker,
    ParsedDocument,
    ParsedPage,
    ScannedPDFError,
    UnsupportedFormatError,
    parse_document,
    parse_docx,
    parse_pdf,
    parse_txt,
)

__all__ = [
    "DocumentParseError",
    "FAISS_INDEX_FILENAME",
    "FAISS_MAP_FILENAME",
    "LocationTracker",
    "NORMATIVE_DB_FILENAME",
    "ParsedDocument",
    "ParsedPage",
    "ScannedPDFError",
    "UnsupportedFormatError",
    "chunk_document",
    "create_normative_database",
    "load_documents_from_db",
    "load_meta_from_db",
    "parse_document",
    "parse_docx",
    "parse_pdf",
    "parse_txt",
    "publish_build_atomically",
    "resolve_active_build_dir",
    "save_build_to_database",
    "verify_database",
]
