from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Iterable, Dict, Any
import json

from .message_history import ChatMessage, Role


@dataclass
class ChatSummary:
    id: int
    title: str
    created_at: str
    updated_at: str


class ChatStorage:
    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS chats (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    metadata_json TEXT,
                    FOREIGN KEY(chat_id) REFERENCES chats(id) ON DELETE CASCADE
                )
                """
            )
            try:
                cur.execute("ALTER TABLE messages ADD COLUMN metadata_json TEXT")
            except sqlite3.OperationalError:
                pass
            conn.commit()

    @staticmethod
    def _now_iso() -> str:
        return datetime.utcnow().isoformat(timespec="seconds") + "Z"

    def create_chat(self, title: str = "New chat") -> int:
        now = self._now_iso()
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(
                "INSERT INTO chats (title, created_at, updated_at) VALUES (?, ?, ?)",
                (title, now, now),
            )
            chat_id = cur.lastrowid
            conn.commit()
        return int(chat_id)

    def list_chats(self, limit: Optional[int] = None) -> List[ChatSummary]:
        sql = "SELECT id, title, created_at, updated_at FROM chats ORDER BY updated_at DESC"
        if limit is not None and limit > 0:
            sql += f" LIMIT {int(limit)}"

        with self._connect() as conn:
            cur = conn.cursor()
            rows = cur.execute(sql).fetchall()

        return [
            ChatSummary(
                id=row["id"],
                title=row["title"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    def rename_chat(self, chat_id: int, new_title: str) -> None:
        now = self._now_iso()
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(
                "UPDATE chats SET title = ?, updated_at = ? WHERE id = ?",
                (new_title, now, chat_id),
            )
            conn.commit()

    def delete_chat(self, chat_id: int) -> None:
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
            conn.commit()

    def load_history(self, chat_id: int) -> List[ChatMessage]:
        with self._connect() as conn:
            cur = conn.cursor()
            rows = cur.execute(
                """
                SELECT role, content, metadata_json
                FROM messages
                WHERE chat_id = ?
                ORDER BY id ASC
                """,
                (chat_id,),
            ).fetchall()

        out: List[ChatMessage] = []
        for row in rows:
            meta_raw = row["metadata_json"]
            metadata: Optional[Dict[str, Any]] = None
            if meta_raw:
                try:
                    metadata = json.loads(meta_raw)
                except Exception:
                    metadata = {"_parse_error": True, "raw": meta_raw}
            out.append(
                ChatMessage(
                    role=row["role"],
                    content=row["content"],
                    metadata=metadata,
                )
            )
        return out

    def append_message(
        self,
        chat_id: int,
        role: Role,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        now = self._now_iso()
        meta_json = json.dumps(metadata, ensure_ascii=False) if metadata is not None else None
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO messages (chat_id, role, content, created_at, metadata_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (chat_id, role, content, now, meta_json),
            )
            cur.execute(
                "UPDATE chats SET updated_at = ? WHERE id = ?",
                (now, chat_id),
            )
            conn.commit()

    def append_messages(self, chat_id: int, messages: Iterable[ChatMessage]) -> None:
        now = self._now_iso()
        with self._connect() as conn:
            cur = conn.cursor()
            for msg in messages:
                meta_json = (
                    json.dumps(msg.metadata, ensure_ascii=False)
                    if msg.metadata is not None
                    else None
                )
                cur.execute(
                    """
                    INSERT INTO messages (chat_id, role, content, created_at, metadata_json)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (chat_id, msg.role, msg.content, now, meta_json),
                )
            cur.execute(
                "UPDATE chats SET updated_at = ? WHERE id = ?",
                (now, chat_id),
            )
            conn.commit()

    def export_chat(self, chat_id: int) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            cur = conn.cursor()
            rows = cur.execute(
                """
                SELECT role, content, created_at, metadata_json
                FROM messages
                WHERE chat_id = ?
                ORDER BY id ASC
                """,
                (chat_id,),
            ).fetchall()

        out: List[Dict[str, Any]] = []
        for row in rows:
            meta_raw = row["metadata_json"]
            metadata: Optional[Dict[str, Any]] = None
            if meta_raw:
                try:
                    metadata = json.loads(meta_raw)
                except Exception:
                    metadata = {"_parse_error": True, "raw": meta_raw}

            out.append(
                {
                    "role": row["role"],
                    "content": row["content"],
                    "created_at": row["created_at"],
                    "metadata": metadata,
                }
            )
        return out

    def get_message_metrics(
        self, chat_id: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            cur = conn.cursor()
            if chat_id is None:
                rows = cur.execute(
                    """
                    SELECT chat_id, role, created_at, metadata_json
                    FROM messages
                    WHERE metadata_json IS NOT NULL
                    ORDER BY chat_id ASC, id ASC
                    """
                ).fetchall()
            else:
                rows = cur.execute(
                    """
                    SELECT chat_id, role, created_at, metadata_json
                    FROM messages
                    WHERE chat_id = ? AND metadata_json IS NOT NULL
                    ORDER BY id ASC
                    """,
                    (chat_id,),
                ).fetchall()

        result: List[Dict[str, Any]] = []
        for row in rows:
            meta_raw = row["metadata_json"]
            metadata: Optional[Dict[str, Any]] = None
            if meta_raw:
                try:
                    metadata = json.loads(meta_raw)
                except Exception:
                    metadata = {"_parse_error": True, "raw": meta_raw}

            result.append(
                {
                    "chat_id": row["chat_id"],
                    "role": row["role"],
                    "created_at": row["created_at"],
                    "metadata": metadata,
                }
            )
        return result
