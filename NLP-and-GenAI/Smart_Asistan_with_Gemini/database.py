import sqlite3
import os
from typing import List, Tuple, Optional

DB_DIR = "data"
DB_PATH = os.path.join(DB_DIR, "assistant.db")


def initalize_db() -> None:
    os.makedirs(DB_DIR, exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS notes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            content TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS calendar (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event TEXT NOT NULL,
            event_date TEXT NOT NULL, -- YYYY-MM-DD
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    conn.close()


def add_note(content: str) -> None:
    content = (content or "").strip()
    if not content:
        raise ValueError("Not içeriği boş olamaz.")

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("INSERT INTO notes (content) VALUES (?)", (content,))
    conn.commit()
    conn.close()


def add_event(event: str, event_date: str) -> None:
    event = (event or "").strip()
    event_date = (event_date or "").strip()
    if not event:
        raise ValueError("Etkinlik açıklaması boş olamaz.")
    if not event_date:
        raise ValueError("Etkinlik tarihi boş olamaz.")

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO calendar (event, event_date) VALUES (?, ?)",
        (event, event_date),
    )
    conn.commit()
    conn.close()


def get_notes(limit: int = 50) -> List[Tuple[int, str, str]]:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id, content, created_at FROM notes ORDER BY created_at DESC LIMIT ?",
        (limit,),
    )
    rows = cursor.fetchall()
    conn.close()
    return rows


def delete_note(note_id: int) -> bool:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM notes WHERE id = ?", (note_id,))
    changed = cursor.rowcount > 0
    conn.commit()
    conn.close()
    return changed


def get_events(limit: int = 100) -> List[Tuple[int, str, str]]:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id, event, event_date FROM calendar ORDER BY event_date ASC LIMIT ?",
        (limit,),
    )
    rows = cursor.fetchall()
    conn.close()
    return rows


def delete_event(event_id: int) -> bool:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM calendar WHERE id = ?", (event_id,))
    changed = cursor.rowcount > 0
    conn.commit()
    conn.close()
    return changed


if __name__ == "__main__":
    initalize_db()
    add_note("eve dönerken su almayı unutma")
    add_event("toplantı var", "2027-12-15")
    print("Notes:", get_notes())
    print("Events:", get_events())