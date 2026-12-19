"""Embedded SQLite codebook persistence for Acoustic-RAG state vectors."""

from __future__ import annotations

import sqlite3
from typing import Optional

import numpy as np


class CodebookStore:
    """High-performance embedded SQLite database for Acoustic RAG codebook vectors."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._init_db()

    def _init_db(self) -> None:
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("PRAGMA journal_mode = WAL;")
        cur.execute("PRAGMA synchronous = OFF;")
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS settled_codebook (
                row_id INTEGER PRIMARY KEY AUTOINCREMENT,
                category_id INTEGER NOT NULL,
                state_idx INTEGER NOT NULL,
                band_payload BLOB NOT NULL,
                total_samples INTEGER DEFAULT 1,
                UNIQUE(category_id, state_idx)
            );
            """
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_cat_state "
            "ON settled_codebook(category_id, state_idx);"
        )
        conn.commit()
        conn.close()

    def insert_category_matrix(self, category_id: int, matrix_1500: np.ndarray) -> None:
        """Store a 1,500-state matrix into SQLite with a batch transaction."""
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("BEGIN TRANSACTION;")
        for s in range(matrix_1500.shape[0]):
            payload = matrix_1500[s].tobytes()
            cur.execute(
                """
                INSERT OR REPLACE INTO settled_codebook (category_id, state_idx, band_payload)
                VALUES (?, ?, ?)
                """,
                (category_id, s, payload),
            )
        conn.commit()
        conn.close()

    def get_state_vector(self, category_id: int, state_idx: int) -> np.ndarray:
        """Fetch single 2,000-element INT16 vector for a given state index."""
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute(
            "SELECT band_payload FROM settled_codebook WHERE category_id = ? AND state_idx = ?;",
            (category_id, state_idx % 1500),
        )
        row = cur.fetchone()
        conn.close()

        if row and row[0]:
            return np.frombuffer(row[0], dtype=np.int16)
        return np.zeros(2000, dtype=np.int16)
