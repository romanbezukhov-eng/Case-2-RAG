"""Модульные тесты SQLite + FTS5, journal_mode=DELETE и маппинга faiss_id (FR-2, NFR-6)."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from src.contracts import ChunkRecord, DocumentRecord
from src.ingestion.database import (
    FAISS_MAP_FILENAME,
    load_documents_from_db,
    load_meta_from_db,
    save_build_to_database,
    verify_database,
)


class TestDatabase(unittest.TestCase):
    def test_save_verify_and_fts5_search(self) -> None:
        doc = DocumentRecord(
            doc_id="cbr_220i_ed2025",
            title="Инструкция Банка России № 220-И",
            topic="liquidity_risk",
            source="Банк России",
            file_path="cbr_220i_ed2025.pdf",
            pub_date="2025-07-17",
            edition="ред. от 26.05.2025",
            status="active",
            effective_from="2025-08-18",
            effective_to=None,
        )
        chunks = [
            ChunkRecord(
                chunk_id="cbr_220i_ed2025_p1_c1",
                doc_id=doc.doc_id,
                edition=doc.edition,
                location="стр. 1, Глава 1, п. 1.1",
                page_num=1,
                text="Норматив мгновенной ликвидности Н2 регулирует риск потери ликвидности банком.",
                char_start=0,
                char_end=79,
            ),
            ChunkRecord(
                chunk_id="cbr_220i_ed2025_p2_c1",
                doc_id=doc.doc_id,
                edition=doc.edition,
                location="стр. 2, Глава 1, п. 1.2",
                page_num=2,
                text="Норматив текущей ликвидности Н3 рассчитывается в пределах тридцати дней.",
                char_start=0,
                char_end=72,
            ),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            build_dir = Path(tmp) / "build_1"
            db_path, faiss_map = save_build_to_database(
                build_dir=build_dir,
                documents=[doc],
                chunks=chunks,
                meta_items={"corpus_version": "1.0.0", "embedder_type": "e5"},
            )

            stats = verify_database(db_path, expected_chunks=2)
            self.assertEqual(stats["journal_mode"], "delete")
            self.assertEqual(stats["documents_count"], 1)
            self.assertEqual(stats["chunks_count"], 2)
            self.assertEqual(stats["fts_count"], 2)

            # Проверка маппинга faiss_id -> chunk_id
            self.assertEqual(faiss_map, {"0": chunks[0].chunk_id, "1": chunks[1].chunk_id})
            loaded_map = json.loads((build_dir / FAISS_MAP_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(loaded_map, faiss_map)

            # Проверка чтения метаданных и документов для UI
            loaded_docs = load_documents_from_db(db_path)
            self.assertEqual(len(loaded_docs), 1)
            self.assertEqual(loaded_docs[0].doc_id, doc.doc_id)

            loaded_meta = load_meta_from_db(db_path)
            self.assertEqual(loaded_meta["corpus_version"], "1.0.0")

            # Проверка FTS5 bm25() с unicode61
            conn = sqlite3.connect(str(db_path))
            try:
                rows = conn.execute(
                    """
                    SELECT chunk_id, doc_id, bm25(chunks_fts) AS score
                    FROM chunks_fts
                    WHERE chunks_fts MATCH 'мгновенной OR Н2'
                    ORDER BY score ASC
                    """
                ).fetchall()
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0][0], "cbr_220i_ed2025_p1_c1")
                self.assertLess(rows[0][2], 0.0)  # bm25() в SQLite отрицательный
            finally:
                conn.close()


if __name__ == "__main__":
    unittest.main()
